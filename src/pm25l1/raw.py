"""Verification and extraction of the raw UCI archives.

The archives are downloaded once from the UCI repository (URLs in configs/data.yaml)
and kept unmodified in data/raw/. Every step checks SHA-256 digests against the
configuration, so a changed or corrupted file stops the pipeline instead of silently
producing different data.
"""
from __future__ import annotations

import hashlib
import io
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from .config import INTERIM, RAW


class IntegrityError(RuntimeError):
    pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check(name: str, got: str, expected: str) -> None:
    if got != expected:
        raise IntegrityError(f"SHA-256 mismatch for {name}: got {got}, expected {expected}")


def verify_archive(src: dict, raw_dir: Path = RAW) -> Path:
    path = raw_dir / src["file"]
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download it from {src['url']} and save it unchanged in {raw_dir}."
        )
    size = path.stat().st_size
    if size != src["bytes"]:
        raise IntegrityError(f"{path.name}: {size} bytes, expected {src['bytes']}")
    _check(path.name, sha256_file(path), src["sha256"])
    return path


def extract_bj12(src: dict, raw_dir: Path = RAW, out_dir: Path = INTERIM) -> dict[str, Path]:
    """Outer zip -> inner zip -> 12 station CSVs. Returns {member name: path}."""
    outer = zipfile.ZipFile(verify_archive(src, raw_dir))
    names = set(outer.namelist())
    expected = {src["inner_zip"]["name"], *src["ignored_members"]}
    if names != expected:
        raise IntegrityError(f"Unexpected members in {src['file']}: {sorted(names ^ expected)}")
    inner_bytes = outer.read(src["inner_zip"]["name"])
    _check(src["inner_zip"]["name"], sha256_bytes(inner_bytes), src["inner_zip"]["sha256"])
    inner = zipfile.ZipFile(io.BytesIO(inner_bytes))
    target = out_dir / "bj12"
    target.mkdir(parents=True, exist_ok=True)
    found: dict[str, Path] = {}
    for info in inner.infolist():
        base = info.filename.rsplit("/", 1)[-1]
        if info.is_dir() or not base:
            continue
        if base not in src["members"]:
            raise IntegrityError(f"Unexpected file in inner archive: {info.filename}")
        data = inner.read(info)
        _check(base, sha256_bytes(data), src["members"][base])
        (target / base).write_bytes(data)
        found[base] = target / base
    missing = set(src["members"]) - set(found)
    if missing:
        raise IntegrityError(f"Missing station files: {sorted(missing)}")
    return found


def _extract_rar(rar_path: Path, dest: Path) -> None:
    """Extract a RAR (v4) archive with libarchive, using whichever binding is present.

    Order: python-libarchive-c (Linux/macOS with libarchive installed), then the
    bsdtar program (on Windows 10/11 this is the built-in C:\\Windows\\System32\\tar.exe).
    GNU tar cannot read RAR and is rejected explicitly.
    """
    dest.mkdir(parents=True, exist_ok=True)
    try:
        import libarchive  # type: ignore

        cwd = os.getcwd()
        try:
            os.chdir(dest)
            libarchive.extract_file(str(rar_path))
        finally:
            os.chdir(cwd)
        return
    except ImportError:
        pass
    candidates = []
    if os.name == "nt":
        candidates.append(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "tar.exe")
    for name in ("bsdtar", "tar"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    for exe in candidates:
        if not exe.exists():
            continue
        version = subprocess.run([str(exe), "--version"], capture_output=True, text=True).stdout
        if "bsdtar" not in version and "libarchive" not in version:
            continue
        r = subprocess.run([str(exe), "-xf", str(rar_path), "-C", str(dest)], capture_output=True, text=True)
        if r.returncode == 0 and any(dest.rglob("*.csv")):
            return
    seven = [Path(p) for p in (shutil.which("7z"), r"C:\Program Files\7-Zip\7z.exe",
                               r"C:\Program Files (x86)\7-Zip\7z.exe") if p]
    for exe in seven:
        if exe.exists():
            subprocess.run([str(exe), "x", "-y", f"-o{dest}", str(rar_path)], check=True,
                           capture_output=True)
            return
    raise RuntimeError(
        "No RAR-capable extractor found. Options: (a) install 7-Zip; (b) on Linux install "
        "libarchive and `pip install libarchive-c`; (c) extract FiveCitiePMData.rar by hand "
        f"into {MANUAL_FIVE} (the files are still checked against their SHA-256 digests)."
    )


MANUAL_FIVE = INTERIM / "five_manual"


def extract_five(src: dict, raw_dir: Path = RAW, out_dir: Path = INTERIM) -> dict[str, Path]:
    outer = zipfile.ZipFile(verify_archive(src, raw_dir))
    if outer.namelist() != [src["rar"]["name"]]:
        raise IntegrityError(f"Unexpected members in {src['file']}: {outer.namelist()}")
    rar_bytes = outer.read(src["rar"]["name"])
    _check(src["rar"]["name"], sha256_bytes(rar_bytes), src["rar"]["sha256"])
    target = out_dir / "five"
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        rar_path = Path(tmp) / src["rar"]["name"]
        rar_path.write_bytes(rar_bytes)
        manual = {p.name: p for p in MANUAL_FIVE.glob("*.csv")} if MANUAL_FIVE.exists() else {}
        if set(manual) == set(src["members"]):
            files = manual  # extracted by hand; verified below like any other route
        else:
            _extract_rar(rar_path, Path(tmp) / "x")
            files = {p.name: p for p in (Path(tmp) / "x").rglob("*") if p.is_file()}
        if set(files) != set(src["members"]):
            raise IntegrityError(f"Unexpected RAR content: {sorted(set(files) ^ set(src['members']))}")
        found: dict[str, Path] = {}
        for name, p in files.items():
            data = p.read_bytes()
            _check(name, sha256_bytes(data), src["members"][name])
            (target / name).write_bytes(data)
            found[name] = target / name
    return found
