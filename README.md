# pm25-residual-hybrid

Multi-horizon (1, 6, 24 h) benchmark of an adaptive residual hybrid forecaster (AR-LRX:
first-stage model plus gated XGBoost correction of its cross-fitted residuals) for hourly
PM2.5, with a residual-condition analysis by station, season, horizon and heavy-pollution
episode. Primary data: 12 Beijing stations. Confirmation: Shanghai and Guangzhou.

Status: Stage 1 (data, audit, scope) and Stage 2 (model code, comparators) complete.
See `docs/decision_log.md` (D1 to D31), `reports/audit/audit_report.md` and
`reports/stage2/check.json`.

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
```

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
src/pm25l1/models/       persistence, seasonal naive, linear, Ridge, Elastic Net, XGBoost,
                         LightGBM, ARIMA, Prophet, LSTM, CNN-LSTM, Kang combinations, AR-LRX
configs/models.yaml      features and model configurations (sources cited)
tools/build_data.py      Stage 1 entry point
tools/stage2_check.py    Stage 2 checks (identity with published AR-LRX, determinism,
                         published persistence RMSE); no model accuracy is computed
tests/                   leakage, integrity and model tests
docs/decision_log.md     decisions D1 onwards
```
