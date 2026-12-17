"""Stage 1 entry point: verify raw archives, build panels, run the audit.

    python tools/build_data.py            # build + audit
    python tools/build_data.py --check    # rebuild and compare with the committed manifest

Run from the repository root with the project's virtual environment active.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pm25l1.audit import run_audit  # noqa: E402
from pm25l1.build import build_all  # noqa: E402
from pm25l1.config import AUDIT, PROCESSED, load_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="fail if panel hashes differ from reports/audit/panel_hashes.json")
    args = ap.parse_args()
    t0 = time.time()
    cfg = load_config()
    man = build_all(cfg)
    hashes = {k: v["content_sha256"] for k, v in man["panels"].items()}
    ref = AUDIT / "panel_hashes.json"
    if args.check:
        expected = json.loads(ref.read_text(encoding="utf-8"))
        if expected != hashes:
            print("Panel content differs from the committed reference:", expected, hashes)
            return 1
        print("Panel content identical to the committed reference.")
    audit = run_audit(cfg)
    AUDIT.mkdir(parents=True, exist_ok=True)
    if not args.check:
        ref.write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    ok_leak = all(v.get("features_unchanged_after_perturbing_future", True) for k, v in audit["leakage_checks"].items() if isinstance(v, dict))
    print(json.dumps({"panels": hashes, "leakage_checks_pass": ok_leak,
                      "seconds": round(time.time() - t0, 1)}, indent=2))
    return 0 if ok_leak else 2


if __name__ == "__main__":
    raise SystemExit(main())
