# pm25-residual-hybrid

Multi-horizon (1, 6, 24 h) benchmark of an adaptive residual hybrid forecaster (AR-LRX:
first-stage model plus gated XGBoost correction of its cross-fitted residuals) for hourly
PM2.5, with a residual-condition analysis by station, season, horizon and heavy-pollution
episode. Primary data: 12 Beijing stations. Confirmation: Shanghai and Guangzhou.

Status: Stage 1 (data, audit, scope), Stage 2 (model code, comparators) and Stage 2b
(development on the pseudo split) complete; Stage 3 (runner, timing pilot,
pre-registration) in progress. See `docs/decision_log.md` (D1 onwards),
`reports/audit/audit_report.md`, `reports/stage2/check.json`,
`reports/stage2b/stage2b_report.md` and `reports/stage3/`.

**Pre-registration.** `docs/preregistration.md`, frozen at the tag `stage3-prereg`
(commit cc8f008, 20 December 2026) and archived on Zenodo: doi:10.5281/zenodo.25453130.
The file's header still reads "DRAFT"; it is the registered version, and the analysis code
is frozen afterwards at the tag `stage3-analysis` before any confirmatory result is scored
(decision D52).

## Data

| Code | Dataset | Licence | DOI |
|---|---|---|---|
| bj12 | Beijing Multi-Site Air Quality (UCI 501) | CC BY 4.0 | 10.24432/C5RK5G |
| five | PM2.5 Data of Five Chinese Cities (UCI 394) | CC BY 4.0 | 10.24432/C52K58 |

Please cite the datasets and their introductory papers (full references in
`configs/data.yaml`). The data are not stored in this repository. Download the two archives
from the URLs in `configs/data.yaml` and save them, unchanged and with their original names, in
`data/raw/`. The pipeline checks every file against its SHA-256 digest.

## Reproduce (Windows, Python 3.10)

```
cd "C:\Users\Admin1\projects\Penelitian Scopus\pm25-l1\pm25-residual-hybrid"
git submodule update --init --recursive
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q tests
python tools\build_data.py --check
python tools\stage2_check.py
python tools\stage2b_dev.py --step A      # then B, then C (D33); about 25 min each on two cores
python tools\stage2b_conformal.py             # 2b-3 (D39); needs the cache of steps A, B
python tools\stage2b_warning.py               # 2b-4 (D41); same cache
python tools\stage2b_report.py
python tools\stage3_run.py run --plan pilot_core      # timing pilot, part core (D47); resumable
python tools\stage3_run.py run --plan pilot_neural    # part neural (early stopping)
python tools\stage3_run.py verify                     # SHA-256 of every stored file (D46)
python tools\stage3_timing.py                         # reports/stage3/timing.json, budget
```

The runner refuses the real splits and the UCI 394 designs until the pre-registration tag
`stage3-prereg` is on the checked-out commit's history and the tracked files are clean (D46).

`external/sag` is the code of an earlier pre-registered gating study (tag results-v1); it
pins the published AR-LRX code (v1.0-dissertation-code) as its own submodule. Both are
used unchanged.

`--check` rebuilds both panels and stops if their content differs from
`reports/audit/panel_hashes.json`. The Five-Cities archive contains a RAR file; it is opened
with the built-in `tar.exe` (bsdtar) or 7-Zip. If neither works, extract
`FiveCitiePMData.rar` by hand into `data/interim/five_manual/`; the files are still verified
against their digests.

## Layout

```
configs/data.yaml        sources, digests, scope, bounds, leakage rules, origins (proposal)
src/pm25l1/raw.py        integrity checks and extraction
src/pm25l1/build.py      canonical hourly panels (data/processed/*.parquet)
src/pm25l1/features.py   leakage-safe direct multi-horizon design matrices, split embargo
src/pm25l1/audit.py      Stage 1 audit (reports/audit/)
src/pm25l1/design.py     feature matrix, splits (main, seasonal origins, pseudo), AR-LRX keys
src/pm25l1/ext.py        imports of the pinned external code
src/pm25l1/physical.py   Stage 2b inputs: pressure tendency, wind vector, dew-point
                         depression, precipitation totals, upwind PM2.5 (D33)
src/pm25l1/target_scale.py  log1p target and back-transform (naive, Duan smearing) (D33)
src/pm25l1/conformal.py  split conformal prediction intervals, methods A and B (D39)
src/pm25l1/warning.py    exceedance probabilities, Brier decomposition, warning contingency (D41)
src/pm25l1/models/       persistence, seasonal naive, linear, Ridge, Elastic Net, XGBoost,
                         LightGBM, ARIMA, Prophet, LSTM, CNN-LSTM, Kang combinations, AR-LRX
configs/models.yaml      features and model configurations (sources cited)
tools/build_data.py      Stage 1 entry point
tools/stage2_check.py    Stage 2 checks (identity with published AR-LRX, determinism,
                         published persistence RMSE); no model accuracy is computed
tools/stage2b_dev.py     Stage 2b steps A-C on the Beijing pseudo split, rule of D33
tools/stage2b_conformal.py  2b-3 interval evaluation from the cached pseudo-split fits (D39)
tools/stage2b_warning.py  2b-4 warning evaluation from the cached pseudo-split fits (D41)
tools/stage2b_report.py  reports/stage2b/stage2b_report.md from the step files
configs/runs.yaml        Stage 3 plans, timing split, seeds, pre-registration guard (D46, D47)
src/pm25l1/runner.py     Stage 3 runner: prediction store, SHA-256 manifest, resume, guard
tools/stage3_run.py      run / status / verify a plan (results/<run>/, not committed)
tools/stage3_timing.py   timing pilot summary and budget extrapolation (D47)
tests/                   leakage, integrity and model tests
docs/decision_log.md     decisions D1 onwards
```
