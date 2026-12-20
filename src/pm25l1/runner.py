"""Stage 3 runner and prediction store (decision D46).

A job is one (dataset, cities, sites, split, horizon, model, variant, seed, options). Jobs
are expanded from the named plans of configs/runs.yaml and run in groups that share one
design. Every job writes one parquet file of validation and test predictions, aligned row
by row with the rows file of its design, and appends one line to results/<run>/manifest.jsonl
after the file is complete. A restarted run skips finished jobs whose file still has the
recorded SHA-256; a recorded file that is missing or changed stops the run.

The runner never computes an error measure (D46). Real splits and UCI 394 designs are
refused unless the pre-registration tag is on an ancestor of HEAD and the tracked files are
clean (`check_guard`); there is no override.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import CONFIG, REPO
from .design import RUNS_CONFIG, build_design, load_models_config, load_panel

RESULTS = REPO / "results"
MODELS_CONFIG = REPO / "configs" / "models.yaml"
BASE_SEED = 42
SEED_DEPENDENT = ("xgboost", "lightgbm", "arlrx")
NEURAL = ("lstm", "cnn_lstm")
DETERMINISTIC = ("persistence", "seasonal_naive_24", "linear_regression", "ridge", "elastic_net",
                 "arima", "prophet")
ALL_MODELS = DETERMINISTIC + SEED_DEPENDENT + NEURAL + ("kang",)
OPTION_KEYS = ("max_epochs", "patience", "drop_doy")
DESIGN_OPTIONS = {"drop_doy": ("target_doy_sin", "target_doy_cos")}   # D44 sensitivity: columns removed
ROW_COLUMNS = ("site", "site_code", "origin", "target_ts", "part", "y", "y_origin")


class GuardError(RuntimeError):
    """A guarded design was requested before the pre-registration tag (D46)."""


class IntegrityError(RuntimeError):
    """A stored file does not match its manifest line or its rows digest."""


# ---------------------------------------------------------------------------- jobs
@dataclass(frozen=True)
class Job:
    dataset: str
    split: str
    horizon: int
    model: str
    seed: int | None = None
    stage1: str | None = None
    augmented: bool = False
    cities: tuple | None = None
    sites: tuple | None = None
    options: tuple = ()                 # sorted (key, value) pairs, e.g. (("max_epochs", 3),)
    members: tuple | None = None        # Kang members
    member_seeds: tuple | None = None   # Kang: seed of each member (pairs of the plan); else `seed`

    @property
    def scope(self) -> str:
        s = self.dataset
        if self.cities:
            s += "-" + "-".join(self.cities)
        if self.sites:
            s += "-sites-" + "-".join(self.sites)
        return s

    @property
    def design_options(self) -> tuple:
        return tuple(k for k, v in self.options if k in DESIGN_OPTIONS and v)

    @property
    def design_key(self) -> str:
        k = f"{self.scope}__{self.split}__h{self.horizon}"
        for o in self.design_options:
            k += f"__{o}"
        return k

    @property
    def variant(self) -> str:
        if self.model == "arlrx":
            return f"{self.stage1}{'_aug' if self.augmented else ''}"
        if self.model == "kang":
            if self.member_seeds:
                return "+".join(f"{m}{s}" for m, s in zip(self.members, self.member_seeds))
            return "+".join(self.members or ())
        return ""

    @property
    def id(self) -> str:
        parts = [self.design_key, self.model]
        if self.variant:
            parts.append(self.variant)
        parts += [f"{k}{v}" for k, v in self.options]
        if self.seed is not None:
            parts.append(f"s{self.seed}")
        return "__".join(parts)

    def member_job(self, model: str) -> "Job":
        """Kang member: same design and seed; a neural member carries the Kang job's epoch
        options (set when a plan is restricted for a code check)."""
        seed = self.member_seeds[self.members.index(model)] if self.member_seeds else self.seed
        return Job(self.dataset, self.split, self.horizon, model, seed,
                   cities=self.cities, sites=self.sites,
                   options=tuple((k, v) for k, v in self.options if k != "drop_doy") if model in NEURAL else ())


def load_runs_config(path: Path | str = RUNS_CONFIG) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def expand_plan(plan: dict, runs_cfg: dict, *, sites: tuple | None = None,
                horizons: tuple | None = None, max_epochs: int | None = None) -> list[Job]:
    """Jobs of one plan. `sites`, `horizons` and `max_epochs` restrict a plan for code
    checks (smoke runs); they change the job ids, so a smoke run never mixes with a full run."""
    out = []
    seeds_cfg = runs_cfg.get("seeds") or {}
    cities = tuple(plan["cities"]) if plan.get("cities") else None
    for spec in plan["jobs"]:
        model = spec["model"]
        if model not in ALL_MODELS:
            raise ValueError(f"unknown model {model!r}")
        hs = tuple(spec.get("horizons", plan["horizons"]))
        if horizons is not None:
            hs = tuple(h for h in hs if h in horizons)
        if model in SEED_DEPENDENT or model == "kang":
            seeds = spec.get("seeds", seeds_cfg.get("trees", [BASE_SEED]))
        elif model in NEURAL:
            seeds = spec.get("seeds", seeds_cfg.get("neural", [BASE_SEED]))
        else:
            seeds = [None]
        opts = {k: spec[k] for k in OPTION_KEYS if k in spec}
        if opts.get("drop_doy") and model in NEURAL + ("kang",):
            raise ValueError("drop_doy is defined for tabular models and AR-LRX only (D44)")
        if max_epochs is not None and (model in NEURAL or model == "kang"):
            opts["max_epochs"] = min(int(opts.get("max_epochs", max_epochs)), int(max_epochs))
        options = tuple(sorted((k, int(v)) for k, v in opts.items()))
        pairs = [None]
        if model == "kang" and spec.get("pairs"):
            pairs = [tuple(int(x) for x in p) for p in spec["pairs"]]
            seeds = [None]
        splits = plan.get("splits") or [plan["split"]]
        for sp in splits:
            for h in hs:
                for s in seeds:
                    for pr in pairs:
                        out.append(Job(plan["dataset"], sp, int(h), model,
                                       None if s is None else int(s),
                                       stage1=spec.get("stage1"), augmented=bool(spec.get("augmented", False)),
                                       cities=cities, sites=tuple(sites) if sites else None, options=options,
                                       members=tuple(spec["members"]) if spec.get("members") else None,
                                       member_seeds=pr))
    # one design per group; Kang after its members
    order = {m: i for i, m in enumerate(ALL_MODELS)}
    out.sort(key=lambda j: (j.design_key, order[j.model]))
    ids = [j.id for j in out]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate job ids in plan")
    return out


# ---------------------------------------------------------------------------- guard
def _git(repo: Path, *args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)


def git_state(repo: Path = REPO) -> dict:
    r = _git(repo, "rev-parse", "HEAD")
    if r.returncode != 0:
        return {"commit": None, "dirty": None}
    st = _git(repo, "status", "--porcelain", "--untracked-files=no")
    return {"commit": r.stdout.strip(), "dirty": bool(st.stdout.strip())}


def check_guard(dataset: str, split: str, runs_cfg: dict, repo: Path = REPO) -> dict:
    """D46: real splits and UCI 394 designs need the pre-registration tag on an ancestor of
    HEAD and no uncommitted change to tracked files."""
    g = runs_cfg["guard"]
    if split not in g["real_splits"] and dataset not in g["guarded_datasets"]:
        return {"guarded": False}
    tag = g["prereg_tag"]
    what = f"{dataset}/{split}"
    r = _git(repo, "rev-parse", "--verify", "--quiet", f"refs/tags/{tag}^{{commit}}")
    if r.returncode != 0 or not r.stdout.strip():
        raise GuardError(f"{what} is guarded (D46): tag {tag!r} does not exist yet")
    tag_c = r.stdout.strip()
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    if _git(repo, "merge-base", "--is-ancestor", tag_c, head).returncode != 0:
        raise GuardError(f"{what} is guarded (D46): tag {tag!r} is not an ancestor of HEAD")
    st = _git(repo, "status", "--porcelain", "--untracked-files=no")
    if st.returncode != 0 or st.stdout.strip():
        raise GuardError(f"{what} is guarded (D46): tracked files have uncommitted changes")
    return {"guarded": True, "tag": tag, "tag_commit": tag_c, "head": head, "head_is_tag": head == tag_c}


# ---------------------------------------------------------------------------- hashing
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hours(s: pd.Series) -> np.ndarray:
    return ((pd.to_datetime(s) - pd.Timestamp("1970-01-01")) // pd.Timedelta("1h")).to_numpy(np.int64)


def rows_digest(rows: pd.DataFrame) -> str:
    """Content digest of a rows table, independent of the file format (as D1)."""
    h = hashlib.sha256()
    arrays = (("site_code", rows["site_code"].to_numpy(np.int64)),
              ("origin", _hours(rows["origin"])), ("target_ts", _hours(rows["target_ts"])),
              ("part", rows["part"].to_numpy(np.int8)), ("y", rows["y"].to_numpy(np.float64)),
              ("y_origin", rows["y_origin"].to_numpy(np.float64)))
    for name, a in arrays:
        h.update(name.encode())
        h.update(str(len(a)).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    h.update("|".join(map(str, rows["site"])).encode())
    return h.hexdigest()


def rows_table(design) -> pd.DataFrame:
    """Scored validation and test rows of a design (D18), in design order."""
    fr = design.frame
    m = fr["block"].isin(["validation", "test"]).to_numpy()
    r = fr.loc[m, ["site", "site_code", "origin", "target_ts", "block", "y", "pm25_lag0"]]
    out = pd.DataFrame({"site": r["site"].astype(str).to_numpy(),
                        "site_code": r["site_code"].to_numpy(np.int64),
                        "origin": r["origin"].to_numpy(), "target_ts": r["target_ts"].to_numpy(),
                        "part": (r["block"] == "test").to_numpy().astype(np.int8),
                        "y": r["y"].to_numpy(float), "y_origin": r["pm25_lag0"].to_numpy(float)})
    if not (np.diff(out["part"].to_numpy()) >= 0).all():
        raise AssertionError("design rows are not ordered validation then test")
    return out


def _write_atomic(path: Path, write) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------- manifest
class Manifest:
    def __init__(self, path: Path):
        self.path = path

    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        with open(self.path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out

    def latest(self) -> dict[str, dict]:
        """Last 'ok' line of every job id."""
        return {e["job_id"]: e for e in self.entries() if e.get("status") == "ok"}

    def append(self, entry: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(entry, default=_json_default) + "\n")
            fh.flush()
            os.fsync(fh.fileno())


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    return str(o)


def environment() -> dict:
    import importlib
    env = {"python": platform.python_version(), "platform": platform.platform(),
           "cpu_count": os.cpu_count()}
    for mod in ("numpy", "pandas", "sklearn", "xgboost", "lightgbm", "statsmodels", "torch",
                "prophet", "pyarrow"):
        try:
            env[mod] = importlib.import_module(mod).__version__
        except Exception:                                    # pragma: no cover
            env[mod] = None
    try:
        import pm25l1
        env["msvcp140"] = pm25l1.cpp_runtime()
    except Exception:                                        # pragma: no cover
        env["msvcp140"] = None
    return env


def config_digests() -> dict:
    return {p.name: sha256_file(p) for p in (CONFIG, MODELS_CONFIG, RUNS_CONFIG) if p.exists()}


def peak_rss_mb() -> float | None:
    """Peak resident memory of this process so far (MB): PeakWorkingSetSize on Windows
    (psapi, no extra library), ru_maxrss elsewhere."""
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                            ("PeakPagefileUsage", ctypes.c_size_t)]

            c = PMC()
            c.cb = ctypes.sizeof(PMC)
            k32 = ctypes.WinDLL("kernel32")
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi = ctypes.WinDLL("psapi")
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
                return round(c.PeakWorkingSetSize / 2**20, 1)
        except Exception:
            return None
        return None
    try:
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    except Exception:
        return None


# ---------------------------------------------------------------------------- models
@contextmanager
def tree_seed(seed: int | None):
    """As sag.runner.set_seed (D37): tree learners read protocol.SEED at call time."""
    if seed is None:
        yield
        return
    from .ext import P
    P.SEED = int(seed)
    P.set_global_seed(int(seed))
    try:
        yield
    finally:
        P.SEED = BASE_SEED
        P.set_global_seed(BASE_SEED)


def _split(res) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(res.val_pred, float), np.asarray(res.test_pred, float)


def execute(job: Job, design, panel: pd.DataFrame, mcfg: dict, store: "Store") -> dict:
    """Run one job. Returns {"columns": {name: (val, test)}, "params": {...}, "sidecar": {...}}."""
    from .models import tabular as T
    m = job.model
    cols, params, side = {}, {}, None
    opts = dict(job.options)
    if m == "persistence":
        r = T.persistence(design); cols["pred"] = _split(r)
    elif m == "seasonal_naive_24":
        r = T.seasonal_naive_24(design, panel); cols["pred"] = _split(r)
        params = {"fallback_rows": r.extra.get("fallback_rows")}
    elif m == "linear_regression":
        r = T.linear_regression(design); cols["pred"] = _split(r); params = r.params
    elif m == "ridge":
        r = T.ridge(design, mcfg); cols["pred"] = _split(r); params = r.params
    elif m == "elastic_net":
        r = T.elastic_net(design, mcfg); cols["pred"] = _split(r); params = r.params
    elif m in ("xgboost", "lightgbm"):
        with tree_seed(job.seed):
            r = T.xgboost(design) if m == "xgboost" else T.lightgbm(design)
        cols["pred"] = _split(r); params = r.params
    elif m == "arima":
        from .models.arima_model import run_arima
        r = run_arima(design, panel, mcfg); cols["pred"] = _split(r)
        params = {"order": r.params["order"]}
        side = {"fitted_params": r.extra["fitted_params"]}
    elif m == "prophet":
        from .models.prophet_model import run_prophet
        r = run_prophet(design, mcfg); cols["pred"] = _split(r); params = r.params
    elif m in NEURAL:
        from .models.neural import run_neural
        mc = copy.deepcopy(mcfg)
        mc["models"][m].update(opts)
        r = run_neural(design, panel, mc, m, seeds=[job.seed])
        ps = r.extra["per_seed"][job.seed]
        cols["pred"] = _split(r)
        params = {"schedule": ps.get("schedule", "epoch"), "batches_per_check": ps.get("batches_per_check"),
                  "best_epoch": int(ps["best_epoch"]), "epochs_run": int(len(ps["val_curve"])),
                  "max_epochs": int(mc["models"][m]["max_epochs"]),
                  "patience": int(mc["models"][m].get("patience", mc["models"]["lstm"]["patience"]))}
    elif m == "arlrx":
        from .models.arlrx_l1 import RULES, run_arlrx_l1
        with tree_seed(job.seed):
            out = run_arlrx_l1(design, job.stage1, augmented=job.augmented, check=False)
        meta = out.pop("_meta")
        tag = meta["tag"]
        cols["s1"] = (np.asarray(meta["s1_val"], float), np.asarray(meta["s1_test"], float))
        cols["correction"] = (np.asarray(meta["correction_val"], float),
                              np.asarray(meta["correction_test"], float))
        for rule in RULES:
            cols[rule] = _split(out[f"{tag}_{rule}"])
        params = {"g_best": int(meta["g_best"]), "params": meta["params"], "w_panel": meta["w_panel"],
                  "site_w": {rule: out[f"{tag}_{rule}"].extra["site_w"] for rule in RULES}}
        side = {"gates": meta["gates"]}
    elif m == "kang":
        from .models import Result
        from .models.combination import run_kang
        members = []
        for mm in job.members:
            mj = job.member_job(mm)
            v, t = store.read_column(mj, "pred")
            members.append(Result(mm, v, t))
        res = run_kang(design, members[0], members[1], mcfg)
        for k, r in res.items():
            cols[k] = _split(r)
        params = {k: r.params for k, r in res.items()}
        params["member_jobs"] = [job.member_job(mm).id for mm in job.members]
    else:                                                    # pragma: no cover
        raise ValueError(m)
    return {"columns": cols, "params": params, "sidecar": side}


# ---------------------------------------------------------------------------- store
class Store:
    def __init__(self, run_dir: Path):
        self.dir = Path(run_dir)
        self.manifest = Manifest(self.dir / "manifest.jsonl")

    def rows_path(self, design_key: str) -> Path:
        return self.dir / "rows" / f"{design_key}.parquet"

    def pred_path(self, job: Job) -> Path:
        return self.dir / "pred" / job.design_key / f"{job.id}.parquet"

    def sidecar_path(self, job: Job) -> Path:
        return self.dir / "pred" / job.design_key / f"{job.id}.sidecar.json"

    def rel(self, p: Path) -> str:
        return p.relative_to(self.dir).as_posix()

    def ensure_rows(self, design_key: str, rows: pd.DataFrame) -> dict:
        d = rows_digest(rows)
        p = self.rows_path(design_key)
        if p.exists():
            old = pd.read_parquet(p)
            if rows_digest(old) != d:
                raise IntegrityError(f"rows of {design_key} differ from the stored rows file")
        else:
            _write_atomic(p, lambda t: rows.to_parquet(t, index=False))
        return {"rows_file": self.rel(p), "rows_digest": d, "rows_sha256": sha256_file(p),
                "n_val": int((rows["part"] == 0).sum()), "n_test": int((rows["part"] == 1).sum())}

    def read_column(self, job: Job, col: str) -> tuple[np.ndarray, np.ndarray]:
        e = self.manifest.latest().get(job.id)
        if e is None:
            raise IntegrityError(f"{job.id} is not in the store (needed as a member)")
        p = self.dir / e["file"]
        if sha256_file(p) != e["sha256"]:
            raise IntegrityError(f"{job.id}: file changed since it was recorded")
        df = pd.read_parquet(p)
        part = df["part"].to_numpy()
        return df.loc[part == 0, col].to_numpy(float), df.loc[part == 1, col].to_numpy(float)

    def status(self, jobs: list[Job]) -> dict:
        """'done', 'pending' or 'broken' (recorded file missing or changed) for every job."""
        latest = self.manifest.latest()
        out = {}
        for j in jobs:
            e = latest.get(j.id)
            if e is None:
                out[j.id] = "pending"
                continue
            p = self.dir / e["file"]
            ok = p.exists() and sha256_file(p) == e["sha256"]
            if ok and e.get("sidecar"):
                sp = self.dir / e["sidecar"]
                ok = sp.exists() and sha256_file(sp) == e["sidecar_sha256"]
            out[j.id] = "done" if ok else "broken"
        return out


def _panel_for(job: Job, cache: dict) -> pd.DataFrame:
    key = (job.dataset, job.cities, job.sites)
    if key not in cache:
        p = load_panel(job.dataset, job.cities)
        if job.sites:
            p = p[p["site"].isin(job.sites)].reset_index(drop=True)
            if p["site"].nunique() != len(job.sites):
                raise ValueError(f"unknown site among {job.sites}")
        cache[key] = p
    return cache[key]


def run_jobs(jobs: list[Job], run_dir: Path, runs_cfg: dict, *, plan_name: str = "",
             redo_broken: bool = False, repo: Path = REPO, log=print) -> dict:
    """Run every pending job. Returns counts. Raises IntegrityError on a broken record unless
    `redo_broken`, in which case the job is run again and a new manifest line supersedes the
    old one."""
    store = Store(run_dir)
    st = store.status(jobs)
    broken = [j for j, s in st.items() if s == "broken"]
    if broken and not redo_broken:
        raise IntegrityError(f"{len(broken)} recorded job(s) have a missing or changed file, e.g. "
                             f"{broken[0]}; run `verify`, then rerun with --redo-broken")
    pending = [j for j in jobs if st[j.id] != "done"]
    guards = {}
    for j in jobs:                                       # guard every design before any fit
        k = (j.dataset, j.split)
        if k not in guards:
            guards[k] = check_guard(j.dataset, j.split, runs_cfg, repo)
    log(f"{len(jobs)} jobs: {len(jobs) - len(pending)} done, {len(pending)} to run")
    if not pending:
        return {"total": len(jobs), "ran": 0}
    env, cfg_d, git = environment(), config_digests(), git_state(repo)
    mcfg = load_models_config()
    panels: dict = {}
    by_design: dict[str, list[Job]] = {}
    for j in pending:
        by_design.setdefault(j.design_key, []).append(j)
    ran = 0
    for key, group in by_design.items():
        j0 = group[0]
        t0 = time.perf_counter()
        panel = _panel_for(j0, panels)
        mc = mcfg
        if j0.design_options:
            mc = copy.deepcopy(mcfg)
            mc["features"]["exclude"] = [c for o in j0.design_options for c in DESIGN_OPTIONS[o]]
        design = build_design(j0.dataset, j0.horizon, j0.split, panel=panel, mcfg=mc,
                              cities=j0.cities)
        rows = rows_table(design)
        rinfo = store.ensure_rows(key, rows)
        log(f"[{key}] design {round(time.perf_counter() - t0, 1)} s; "
            f"{rinfo['n_val']} validation and {rinfo['n_test']} test rows")
        for j in group:
            log(f"  {j.id} ...")
            started = time.strftime("%Y-%m-%dT%H:%M:%S")
            w0, c0 = time.perf_counter(), time.process_time()
            res = execute(j, design, panel, mc, store)
            wall, cpu = time.perf_counter() - w0, time.process_time() - c0
            n = rinfo["n_val"] + rinfo["n_test"]
            df = {"part": rows["part"].to_numpy(np.int8)}
            for c, (v, t) in res["columns"].items():
                arr = np.concatenate([v, t])
                if len(v) != rinfo["n_val"] or len(t) != rinfo["n_test"] or len(arr) != n:
                    raise AssertionError(f"{j.id}: column {c} does not match the rows")
                if not np.all(np.isfinite(arr)):
                    raise AssertionError(f"{j.id}: non-finite values in {c}")
                df[c] = arr
            pp = store.pred_path(j)
            _write_atomic(pp, lambda t: pd.DataFrame(df).to_parquet(t, index=False))
            entry = {"status": "ok", "job_id": j.id, "plan": plan_name, **{
                k: v for k, v in asdict(j).items()}, "variant": j.variant, "design_key": key,
                "file": store.rel(pp), "sha256": sha256_file(pp), "bytes": pp.stat().st_size,
                "columns": list(res["columns"]), **rinfo, "params": res["params"],
                "wall_s": round(wall, 2), "cpu_s": round(cpu, 2), "peak_rss_mb": peak_rss_mb(),
                "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "guard": guards[(j.dataset, j.split)], "git": git, "configs": cfg_d, "environment": env}
            if res["sidecar"] is not None:
                sp = store.sidecar_path(j)
                _write_atomic(sp, lambda t: Path(t).write_text(
                    json.dumps(res["sidecar"], indent=1, default=_json_default), encoding="utf-8"))
                entry["sidecar"] = store.rel(sp)
                entry["sidecar_sha256"] = sha256_file(sp)
            store.manifest.append(entry)
            ran += 1
            log(f"  {j.id}: {round(wall, 1)} s")
    return {"total": len(jobs), "ran": ran}


def verify(run_dir: Path) -> dict:
    """Re-hash every recorded file and recompute every rows digest (D46)."""
    store = Store(run_dir)
    latest = store.manifest.latest()
    problems, rows_ok = [], {}
    for jid, e in latest.items():
        p = store.dir / e["file"]
        if not p.exists():
            problems.append(f"{jid}: file missing")
            continue
        if sha256_file(p) != e["sha256"]:
            problems.append(f"{jid}: SHA-256 differs")
            continue
        if e.get("sidecar"):
            sp = store.dir / e["sidecar"]
            if not sp.exists() or sha256_file(sp) != e["sidecar_sha256"]:
                problems.append(f"{jid}: sidecar missing or changed")
        rf = e["rows_file"]
        if rf not in rows_ok:
            rp = store.dir / rf
            rows_ok[rf] = rows_digest(pd.read_parquet(rp)) if rp.exists() else None
        if rows_ok[rf] != e["rows_digest"]:
            problems.append(f"{jid}: rows digest differs")
            continue
        n = len(pd.read_parquet(p, columns=["part"]))
        if n != e["n_val"] + e["n_test"]:
            problems.append(f"{jid}: {n} rows, expected {e['n_val'] + e['n_test']}")
    return {"jobs": len(latest), "rows_files": len(rows_ok), "problems": problems, "ok": not problems}
