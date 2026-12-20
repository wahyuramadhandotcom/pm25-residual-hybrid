"""Stage 3 runner (D46) and timing split (D47)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pm25l1 import runner as R  # noqa: E402
from pm25l1.design import split_definitions  # noqa: E402

PANEL = ROOT / "data" / "processed" / "bj12_panel.parquet"


def _runs():
    return R.load_runs_config()


# ------------------------------------------------------------------ plans and ids
def test_pilot_plans_expand():
    runs = _runs()
    core = R.expand_plan(runs["plans"]["pilot_core"], runs)
    ids = [j.id for j in core]
    assert len(ids) == len(set(ids))
    assert all(j.split == "tpilot" and j.dataset == "bj12" for j in core)
    assert all(j.seed is None for j in core if j.model in R.DETERMINISTIC)
    assert {j.horizon for j in core if j.model == "arlrx" and j.stage1 == "structural"} == {6}
    neural = R.expand_plan(runs["plans"]["pilot_neural"], runs)
    order = [j.model for j in neural]
    assert order.index("kang") > order.index("xgboost") and order.index("kang") > order.index("lstm")


def test_restricted_runs_change_ids():
    runs = _runs()
    full = {j.id for j in R.expand_plan(runs["plans"]["pilot_core"], runs)}
    smoke = R.expand_plan(runs["plans"]["pilot_core"], runs, sites=("Dongsi",), horizons=(6,),
                          max_epochs=1)
    assert all(j.horizon == 6 for j in smoke)
    assert not full & {j.id for j in smoke}
    lstm = [j for j in smoke if j.model == "lstm"][0]
    assert dict(lstm.options)["max_epochs"] == 1


# ------------------------------------------------------------------ timing split (D47)
def test_tpilot_inside_every_real_training_block():
    sd = split_definitions("bj12")
    tp = sd["tpilot"]
    assert tp["train"][1] < tp["validation"][0] <= tp["validation"][1] < tp["test"][0]
    for s in ("main", "o1", "o2", "o3", "o4"):
        assert tp["test"][1] < sd[s]["validation"][0], s
        assert tp["test"][1] <= sd[s]["train"][1], s
    assert "tpilot" not in split_definitions("five")


# ------------------------------------------------------------------ guard
def _git(d, *a):
    subprocess.run(["git", "-C", str(d), *a], check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@t", "PATH": __import__("os").environ["PATH"],
                        "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", "")})


@pytest.fixture
def repo(tmp_path):
    d = tmp_path / "r"
    d.mkdir()
    _git(d, "init", "-q")
    (d / "a.txt").write_text("x")
    _git(d, "add", "a.txt")
    _git(d, "commit", "-q", "-m", "one")
    return d


def test_guard_blocks_real_splits_before_tag(repo):
    runs = _runs()
    assert R.check_guard("bj12", "tpilot", runs, repo) == {"guarded": False}
    assert R.check_guard("bj12", "pseudo", runs, repo) == {"guarded": False}
    for ds, sp in (("bj12", "main"), ("bj12", "o1"), ("bj12", "o4"), ("five", "pseudo"), ("five", "o2")):
        with pytest.raises(R.GuardError, match="does not exist"):
            R.check_guard(ds, sp, runs, repo)


def test_guard_after_tag(repo):
    runs = _runs()
    tag = runs["guard"]["prereg_tag"]
    _git(repo, "tag", tag)
    g = R.check_guard("bj12", "o1", runs, repo)
    assert g["guarded"] and g["head_is_tag"]
    (repo / "a.txt").write_text("changed")                       # uncommitted change
    with pytest.raises(R.GuardError, match="uncommitted"):
        R.check_guard("bj12", "o1", runs, repo)
    _git(repo, "commit", "-q", "-am", "two")                      # later commit: allowed
    g = R.check_guard("five", "o3", runs, repo)
    assert g["guarded"] and not g["head_is_tag"]
    _git(repo, "checkout", "-q", "--orphan", "other")             # tag not an ancestor
    _git(repo, "commit", "-q", "-m", "orphan")
    with pytest.raises(R.GuardError, match="not an ancestor"):
        R.check_guard("bj12", "main", runs, repo)


# ------------------------------------------------------------------ digests
def _rows(n=5):
    return pd.DataFrame({"site": ["A"] * n, "site_code": np.arange(n) % 2,
                         "origin": pd.date_range("2015-06-01", periods=n, freq="h"),
                         "target_ts": pd.date_range("2015-06-01 06:00", periods=n, freq="h"),
                         "part": np.array([0, 0, 0, 1, 1][:n], np.int8),
                         "y": np.linspace(10, 50, n), "y_origin": np.linspace(9, 49, n)})


def test_rows_digest_is_format_independent(tmp_path):
    r = _rows()
    p = tmp_path / "r.parquet"
    r.to_parquet(p, index=False)
    assert R.rows_digest(pd.read_parquet(p)) == R.rows_digest(r)
    r2 = r.copy()
    r2.loc[4, "y"] += 1e-9
    assert R.rows_digest(r2) != R.rows_digest(r)


# ------------------------------------------------------------------ store, resume, verify
@pytest.mark.skipif(not PANEL.exists(), reason="processed panel not built")
def test_run_resume_and_integrity(tmp_path):
    runs = _runs()
    plan = {"dataset": "bj12", "split": "tpilot", "horizons": [1],
            "jobs": [{"model": "persistence"}, {"model": "seasonal_naive_24"}]}
    jobs = R.expand_plan(plan, runs, sites=("Dongsi",))
    run_dir = tmp_path / "run"
    quiet = lambda *a, **k: None                                    # noqa: E731
    assert R.run_jobs(jobs, run_dir, runs, log=quiet)["ran"] == 2
    assert R.run_jobs(jobs, run_dir, runs, log=quiet)["ran"] == 0  # resume: nothing left
    rep = R.verify(run_dir)
    assert rep["ok"] and rep["jobs"] == 2 and rep["rows_files"] == 1
    lines = R.Manifest(run_dir / "manifest.jsonl").entries()
    for e in lines:                                                  # D46: no error measure stored
        txt = json.dumps(e).lower()
        assert "rmse" not in txt and "mae" not in txt and "mse" not in txt
        assert e["guard"] == {"guarded": False} and e["n_val"] > 0 and e["n_test"] > 0
    # aligned with the rows file; persistence equals the origin value
    st = R.Store(run_dir)
    rows = pd.read_parquet(run_dir / lines[0]["rows_file"])
    v, t = st.read_column(jobs[0], "pred")
    assert np.array_equal(np.concatenate([v, t]), rows["y_origin"].to_numpy())
    # a changed file stops the run; --redo-broken runs it again
    p = run_dir / lines[0]["file"]
    df = pd.read_parquet(p)
    df.loc[0, "pred"] += 1.0
    df.to_parquet(p, index=False)
    assert R.Store(run_dir).status(jobs)[jobs[0].id] == "broken"
    assert not R.verify(run_dir)["ok"]
    with pytest.raises(R.IntegrityError):
        R.run_jobs(jobs, run_dir, runs, log=quiet)
    assert R.run_jobs(jobs, run_dir, runs, redo_broken=True, log=quiet)["ran"] == 1
    assert R.verify(run_dir)["ok"]
    # a file without a manifest line (crash before the line) is simply run again
    extra = R.expand_plan({**plan, "jobs": [{"model": "linear_regression"}]}, runs, sites=("Dongsi",))
    st.pred_path(extra[0]).parent.mkdir(parents=True, exist_ok=True)
    st.pred_path(extra[0]).write_bytes(b"partial")
    assert R.Store(run_dir).status(extra)[extra[0].id] == "pending"


@pytest.mark.skipif(not PANEL.exists(), reason="processed panel not built")
def test_kang_needs_its_members(tmp_path):
    runs = _runs()
    plan = {"dataset": "bj12", "split": "tpilot", "horizons": [1],
            "jobs": [{"model": "kang", "seeds": [42], "members": ["xgboost", "lstm"]}]}
    jobs = R.expand_plan(plan, runs, sites=("Dongsi",))
    with pytest.raises(R.IntegrityError, match="not in the store"):
        R.run_jobs(jobs, tmp_path / "run", runs, log=lambda *a, **k: None)


@pytest.mark.skipif(not PANEL.exists(), reason="processed panel not built")
def test_guard_runs_before_any_fit(tmp_path):
    runs = _runs()
    plan = {"dataset": "bj12", "split": "o1", "horizons": [1], "jobs": [{"model": "persistence"}]}
    jobs = R.expand_plan(plan, runs, sites=("Dongsi",))
    with pytest.raises(R.GuardError):
        R.run_jobs(jobs, tmp_path / "run", runs, repo=tmp_path, log=lambda *a, **k: None)
    assert not (tmp_path / "run").exists()


# ------------------------------------------------------------------ neural schedule (D49)
@pytest.mark.skipif(not PANEL.exists(), reason="processed panel not built")
def test_site_epoch_schedule_equals_published_for_one_site():
    """With one site, a check every ceil(n / batch) batches is one epoch, so schedule S must
    reproduce the published schedule P bit for bit (same shuffles, checks and refit)."""
    import copy
    from pm25l1.design import build_design, load_models_config, load_panel
    from pm25l1.models.neural import checks_per_site_epoch, run_neural
    mcfg = load_models_config()
    p = load_panel("bj12")
    p = p[p["site"] == "Dongsi"].reset_index(drop=True)
    d = build_design("bj12", 1, "pseudo", panel=p, mcfg=mcfg)
    out = {}
    for sched in ("epoch", "site_epoch"):
        m = copy.deepcopy(mcfg)
        m["models"]["lstm"].update({"max_epochs": 2, "schedule": sched, "hidden": 16})
        out[sched] = run_neural(d, p, m, "lstm", seeds=[42])
    a, b = out["epoch"], out["site_epoch"]
    assert np.array_equal(a.val_pred, b.val_pred) and np.array_equal(a.test_pred, b.test_pred)
    ps = b.extra["per_seed"][42]
    n_tr = int((d.frame["block"] == "train").sum())
    assert ps["batches_per_check"] == checks_per_site_epoch(n_tr, 1, 64) == int(np.ceil(n_tr / 64))
    assert ps["best_epoch"] == a.extra["per_seed"][42]["best_epoch"]


def test_site_epoch_batches():
    from pm25l1.models.neural import checks_per_site_epoch
    assert checks_per_site_epoch(240_000, 12, 64) == 313
    assert checks_per_site_epoch(10, 12, 64) == 1


# ------------------------------------------------------------------ confirmatory plans
def test_confirmatory_plans_expand():
    runs = _runs()
    bj = R.expand_plan(runs["plans"]["confirm_bj12"], runs)
    assert {j.split for j in bj} == {"o1", "o2", "o3", "o4"}
    assert all(j.dataset == "bj12" for j in bj)
    for j in bj:
        if j.model in ("xgboost", "lightgbm", "arlrx"):
            assert j.seed in (42, 1, 2, 3, 4)
        if j.model in ("lstm", "cnn_lstm"):
            assert j.seed in (42, 123, 777)
    kang = [j for j in bj if j.model == "kang"]
    assert len(kang) == 4 * 3 * 3
    k = [j for j in kang if j.member_seeds == (1, 123)][0]
    assert k.member_job("xgboost").seed == 1 and k.member_job("lstm").seed == 123
    ids = {j.id for j in bj}
    assert k.member_job("xgboost").id in ids and k.member_job("lstm").id in ids
    for name in ("confirm_shanghai", "confirm_guangzhou", "supp_chengdu"):
        js = R.expand_plan(runs["plans"][name], runs)
        assert all(j.dataset == "five" and len(j.cities) == 1 for j in js)
    for name, plan in runs["plans"].items():                       # every confirmatory plan is guarded
        if not name.startswith("pilot"):
            assert plan["run"] == "confirm"
            for j in R.expand_plan(plan, runs)[:1]:
                with pytest.raises(R.GuardError):
                    R.check_guard(j.dataset, j.split, runs, ROOT / "nonexistent")


def test_drop_doy_option():
    runs = _runs()
    js = R.expand_plan(runs["plans"]["sens_nodoy_bj12"], runs)
    assert all(j.design_key.endswith("__drop_doy") for j in js)
    with pytest.raises(ValueError, match="drop_doy"):
        R.expand_plan({"dataset": "bj12", "split": "o1", "horizons": [1],
                       "jobs": [{"model": "lstm", "drop_doy": 1}]}, runs)


@pytest.mark.skipif(not PANEL.exists(), reason="processed panel not built")
def test_drop_doy_design_keeps_rows():
    import copy
    from pm25l1.design import build_design, load_models_config, load_panel
    mcfg = load_models_config()
    p = load_panel("bj12")
    p = p[p["site"] == "Dongsi"].reset_index(drop=True)
    a = build_design("bj12", 24, "tpilot", panel=p, mcfg=mcfg)
    m = copy.deepcopy(mcfg)
    m["features"]["exclude"] = list(R.DESIGN_OPTIONS["drop_doy"])
    b = build_design("bj12", 24, "tpilot", panel=p, mcfg=m)
    assert set(a.features) - set(b.features) == {"target_doy_sin", "target_doy_cos"}
    assert R.rows_digest(R.rows_table(a)) == R.rows_digest(R.rows_table(b))
