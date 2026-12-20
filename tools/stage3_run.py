"""Stage 3 runner (decision D46): run a plan of configs/runs.yaml into results/<run>/,
resume after an interruption, and verify the stored files. Prints no error measure.

    python tools/stage3_run.py run --plan pilot_core                  # timing pilot, part core (D47)
    python tools/stage3_run.py run --plan pilot_neural                # timing pilot, part neural
    python tools/stage3_run.py status --plan pilot_core
    python tools/stage3_run.py verify
    python tools/stage3_run.py run --plan pilot_core --sites Dongsi,Huairou,Tiantan --max-epochs 1 --run smoke

The run name defaults to `stage3_pilot` for the pilot plans; restricted runs (--sites,
--horizons, --max-epochs) get different job ids, so they never mix with full runs.
Interrupt with Ctrl+C at any time and start the same command again: finished jobs are skipped.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pm25l1  # noqa: E402,F401  (D32: system C++ runtime before pyarrow)
from pm25l1.runner import RESULTS, Store, expand_plan, load_runs_config, run_jobs, verify  # noqa: E402


def _jobs(a, runs):
    if a.plan not in runs["plans"]:
        raise SystemExit(f"unknown plan {a.plan!r}; plans: {', '.join(runs['plans'])}")
    sites = tuple(a.sites.split(",")) if a.sites else None
    hs = tuple(int(x) for x in a.horizons.split(",")) if a.horizons else None
    return expand_plan(runs["plans"][a.plan], runs, sites=sites, horizons=hs, max_epochs=a.max_epochs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["run", "status", "verify"])
    ap.add_argument("--plan", default=None)
    ap.add_argument("--run", default=None, help="run directory name under results/")
    ap.add_argument("--sites", default=None)
    ap.add_argument("--horizons", default=None)
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--redo-broken", action="store_true")
    a = ap.parse_args()
    runs = load_runs_config()
    plan_run = ((runs.get("plans") or {}).get(a.plan) or {}).get("run") if a.plan else None
    name = a.run or plan_run or ("stage3_pilot" if (a.plan or "pilot").startswith("pilot") else a.plan)
    run_dir = RESULTS / name
    if a.command == "verify":
        rep = verify(run_dir)
        print(json.dumps(rep, indent=1))
        return 0 if rep["ok"] else 1
    if not a.plan:
        ap.error("--plan is required for run and status")
    jobs = _jobs(a, runs)
    if a.command == "status":
        st = Store(run_dir).status(jobs)
        for j in jobs:
            print(f"{st[j.id]:8s} {j.id}")
        counts = {s: sum(v == s for v in st.values()) for s in ("done", "pending", "broken")}
        print(json.dumps(counts))
        return 0
    rep = run_jobs(jobs, run_dir, runs, plan_name=a.plan, redo_broken=a.redo_broken)
    print(json.dumps(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
