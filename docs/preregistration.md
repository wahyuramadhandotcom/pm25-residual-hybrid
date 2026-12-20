# Pre-registration (DRAFT, not registered)

**Status: DRAFT for the first author's review (20 December 2026).** When approved and the
readiness items of section 14 are closed, this file is frozen at the annotated git tag
`stage3-prereg` and archived with that tag on Zenodo; the DOI goes into `README.md` and
`docs/decision_log.md` (a document cannot hold the DOI of its own archive). The runner
refuses every real split and every UCI 394 design until the tag exists (D46), so no
confirmatory number can be computed from this draft. After registration this file is not
edited; any change to the study is a deviation and is reported as section 12 prescribes.

**Title (working).** When does residual correction help air-quality forecasting? A fair,
pre-registered multi-horizon benchmark of an adaptive residual hybrid model for hourly
PM2.5 across stations, seasons and cities.

**Authors.** Wahyu Ramadhan (Universitas Islam Negeri Mataram), Idham (Universitas
Muhammadiyah Mataram), Haeruddin (Universitas Internasional Batam), Sayidina Ahmadal
Qososyi (Bimajaya, Mataram). Corresponding author: Wahyu Ramadhan, wahyu@uinmataram.ac.id.

**Code.** Repository `pm25-residual-hybrid` (this repository). Published AR-LRX code
(v1.0-dissertation-code, 627d4f1) and the gate code of an earlier pre-registered study
(prereg-v1, doi:10.5281/zenodo.25109070; tag results-v1) are git submodules used unchanged
(D22). Every decision cited here as Dn is in `docs/decision_log.md`.

---

## 1. Background and development evidence

AR-LRX forecasts y = max(S1(x) + w * S2(x), 0): S1 is a first stage (linear, structural or
structural-linear), S2 an XGBoost model of the cross-fitted residual of S1, and w a gate
weight chosen on validation data. In L1, the gate is chosen per station (D16), because an
earlier pre-registered study by the first author did not support a binary gate driven by
validation R2res.

The closest prior work, Wang and Du (2026, arXiv 2607.07279), compares models on the same
Beijing data and horizons; L1 differs in the residual hybrid and its gates, the
residual-condition analysis, the seasonal origins, the confirmation cities and the retrained
deep and hybrid comparators (D17).

All development work used only data inside the training blocks (D19, D47): the Beijing
pseudo split (training block of the 70/15/15 split re-split 70/15/15; it ends on
2015-12-18 15:00) and the timing split `tpilot` (ends 2015-11-30). The only quantity
computed on a real test block before registration is the persistence RMSE under the split
of Wang and Du (2026), a published number without a fitted model, reproduced within 0.06%
(D29). No outcome of the confirmation cities was ever computed (D14).

Development decisions, each with its rule written in the log before the numbers:

| Decision | Result on the pseudo split |
|---|---|
| D34: physical input set F1 (pressure tendency, wind vector, dew-point depression, precipitation totals) | accepted for every model |
| D35: log1p target | rejected; all models on ug/m3 |
| D38: upwind PM2.5 input (five seeds) | rejected |
| D50: neural early-stopping check every pass over one site's rows instead of every epoch | adopted (pseudo-test RMSE -7.2% at h = 6, -10.5% at h = 24; no difference at h = 1) |

Descriptive development evidence relevant to the hypotheses (pseudo-test block, D34
matrix, mean of five seeds for the tree models and AR-LRX, D38):

| | h = 1 | h = 6 | h = 24 |
|---|---|---|---|
| RMSE AR-LRX (linear first stage, scalar gate per site), ug/m3 | 15.69 | 46.59 | 74.17 |
| RMSE LightGBM (the better tree model on validation) | 16.31 | 49.81 | 79.90 |
| Relative gain of AR-LRX over LightGBM | 3.8% | 6.5% | 7.2% |
| Site gate weights w*_s (range over sites, seed mean, D44) | 0.48-0.98 | 0.44-0.56 | 0.10-0.22 |

Other development findings that shape sections 10 and 11: interval coverage of a single
width per site fails at episode origins, and conditioning on the origin regime repairs
most of it up to h = 6 (D40); onset warnings add value over persistence up to h = 6 but
heavy-pollution onsets one day ahead are almost never warned (D42); at h = 24 the second
stage leans on the day-of-year terms, while the gate passes about one fifth of its output
(D44).

## 2. Research questions

- **RQ1.** How does an adaptive residual hybrid (AR-LRX) compare with retrained published
  comparators across forecast horizons of 1, 6 and 24 hours under one protocol?
- **RQ2.** When does residual correction help: how do the gate weights, the transfer of
  validation gains to test gains, and the gain in heavy-pollution episodes depend on the
  horizon, station and season?
- **RQ3.** Do the answers to RQ1 and RQ2 hold in two other cities?

## 3. Data

- **Beijing (primary).** UCI 501, 12 stations, 2013-03-01 00:00 to 2017-02-28 23:00
  (D1, D4). Every station is analysed (D7).
- **Confirmation (H5).** UCI 394, Shanghai (Jingan, Xuhui, US Post) and Guangzhou
  (US Post, 5th Middle School; the duplicated `PM_City Station` column is dropped, D6),
  2013-01-01 to 2015-12-31 (D5, D8).
- **Supplementary.** Chengdu (Caotangsi, Shahepu, US Post), reported separately and not
  counted for H5 (D5).
- **Not used.** Beijing from UCI 394 and Shenyang (D5).
- Licence CC BY 4.0; the datasets and their introductory papers are cited (D2). Data are
  rebuilt from the verified archives (`tools/build_data.py --check`, D1).
- The target is never altered or imputed (D10, D12); covariate values outside physical
  bounds are set to missing (D11).

## 4. Splits, origins and rows

- **Primary: four seasonal origins per dataset** (`configs/data.yaml`, frozen here). Each
  test block is one meteorological season, validation is the three months immediately
  before it, and training is every earlier hour (expanding window).

  | Origin | Beijing test (validation) | UCI 394 test (validation) |
  |---|---|---|
  | o1 | 2016-03-01 to 2016-05-31 (2015-12-01 to 2016-02-29) | 2014-12-01 to 2015-02-28 (2014-09-01 to 2014-11-30) |
  | o2 | 2016-06-01 to 2016-08-31 (2016-03-01 to 2016-05-31) | 2015-03-01 to 2015-05-31 (2014-12-01 to 2015-02-28) |
  | o3 | 2016-09-01 to 2016-11-30 (2016-06-01 to 2016-08-31) | 2015-06-01 to 2015-08-31 (2015-03-01 to 2015-05-31) |
  | o4 | 2016-12-01 to 2017-02-28 (2016-09-01 to 2016-11-30) | 2015-09-01 to 2015-11-30 (2015-06-01 to 2015-08-31) |

  The four test blocks of a dataset form one contiguous year; "test year" below means
  their union.
- **Secondary: the 70/15/15 split** of the dissertation protocol (C1 to C8), reported for
  continuity (Beijing, Shanghai, Guangzhou).
- **Horizons:** h = 1, 6, 24 hours; direct strategy, one model per horizon (D13).
- **Rows:** a row (site, origin t, h) belongs to a block when its origin and its target hour
  lie in the block (horizon embargo, D13); it is scored when y(t + h) is observed and the
  site's own PM2.5 at t is available after a past-only forward fill of at most 3 hours (this
  limit is final, D10, D18). Every model is scored on exactly the same rows.
- Every model is tuned on validation data only, refitted once on training + validation,
  and predicts each test row once (protocol C3, C6, C7).

## 5. Inputs and scale

The D34 matrix for every tabular model and AR-LRX: the D20 matrix (own PM2.5 lags and
means, other sites of the city at t - 1 and t - 2, covariates at t, wind direction, target
calendar, site indicators, Beijing heating-season flag; leakage rules of D9 and D13) plus
the physical set F1. Neural models take the same hourly series and F1 as input channels.
Missing inputs: training median plus an indicator (D20). Target in ug/m3, predictions
clipped at zero (D23, D35).

## 6. Models

| Model | Configuration |
|---|---|
| Persistence; seasonal naive 24 h | reference forecasts (D17) |
| Linear regression; Ridge; Elastic Net | D17, published grids (Wang and Du, 2026) |
| XGBoost; LightGBM | AR-LRX stage-two grid; protocol grid with bagging (D17) |
| ARIMA(5,1,2) per site | D25 |
| Prophet per site and horizon | regressors observed at the origin (D26) |
| LSTM; CNN-LSTM | published architectures, PyTorch deterministic (D24); site-epoch early-stopping schedule (D49, D50) |
| Kang et al. combinations Equal and Residual | members XGBoost and LSTM (D27) |
| AR-LRX | published code unchanged (D21, D22); three first stages, plain and augmented; four gates (D16) |

- **Primary AR-LRX variant (fixed here):** linear first stage, plain (not augmented),
  scalar gate per site. It is the variant of every development analysis (D33 to D44).
- **Secondary AR-LRX variants (descriptive):** the other five first-stage variants; the soft,
  panel (published AR-LRX) and ungated rules; and AR-LRX-sel, whose first stage is chosen
  among the three plain variants by the lowest validation RMSE pooled over sites (per
  dataset, origin, horizon and seed), computed from the stored predictions without a new
  fit.
- **Seeds (D37, D24).** XGBoost, LightGBM and every AR-LRX variant: seeds 42, 1, 2, 3, 4
  (through `protocol.SEED`, D37). LSTM and CNN-LSTM: 42, 123, 777. Kang pairs (XGBoost seed,
  LSTM seed): (42, 42), (1, 123), (2, 777). Models without randomness run once.
- **Seed pooling.** For a seed-dependent model the loss of a row is the mean over its seeds
  of the squared error; RMSE is the root of the mean of that loss. The seed range of every
  RMSE is reported next to it (D44: selected hyper-parameters also vary by seed).

## 7. Units and strata

- **Station x origin units** (Beijing 12 x 4 = 48 per horizon; Shanghai 12, Guangzhou 8)
  for H2 and H3. Each origin is one season.
- **Episode regime** at the origin: PM2.5 at t > 150 ug/m3 (final, D15). Outcome-defined
  strata are reported as descriptive only (Lerch et al., 2017).
- Beijing heating season of the origin (15 November to 15 March) as a secondary stratum.
- Strata with fewer than 1,000 rows (pooled analyses) or fewer than 100 rows (per unit) are
  flagged and not described in the text.

## 8. Outcomes

RMSE in ug/m3 (primary) and MAE, per model and horizon on the test year (section 4), and
by origin, site and stratum. MAPE is not used (D12). Relative differences are
RMSE_a / RMSE_b - 1.

## 9. Hypotheses and tests

Every hypothesis is reported whatever the outcome. **Confirmatory family:** H1, H2, H3a
(three horizons) and H4 (three horizons), Beijing, eight p-values, Benjamini-Hochberg at
q = 0.05. H3b is secondary (decided by its interval). H5 is a replication by sign in each
confirmation city.

**Resampling (all intervals and bootstrap p-values).** Two-way bootstrap over stations and
7-day blocks of origin time, the same time blocks for every station (D13), 2,000
replicates, percentile intervals, seed 20261220 + hypothesis number. For H3 (unit-level
correlations), a cluster bootstrap over stations. A one-sided bootstrap p-value is
(1 + number of replicates on the wrong side of the null) / (1 + 2,000).

| ID | Hypothesis | Statistic and decision |
|---|---|---|
| **H1** | The relative gain of AR-LRX over the best tree model grows from h = 1 to h = 24 | G_h = 1 - RMSE_AR-LRX / RMSE_T(h) on the test year, T(h) = XGBoost or LightGBM, whichever has the lower validation RMSE pooled over the four origins at h. Supported if G_24 - G_1 > 0 with its one-sided bootstrap p-value significant in the family. G_6 reported |
| **H2** | Gate weights are smaller at h = 24 than at h = 1 | per station x origin unit, d = w*(h = 1) - w*(h = 24), w* the scalar gate weight averaged over the five seeds; the units of one station share its series and the stations share weather (D13), so the test unit is the station: Wilcoxon signed-rank test on the 12 station means of d over the four origins, one-sided (d > 0), zero differences dropped. Reported with it: the same for the soft gate, and the number of closed gates (w* = 0) per horizon |
| **H3a** | Validation gains of the residual correction carry over to the test block | per unit and horizon, g_val and g_test = 1 - RMSE(ungated AR-LRX) / RMSE(S1) on the validation and test block (seed mean); Spearman rho(g_val, g_test) > 0, one-sided cluster-bootstrap p-value, one test per horizon |
| H3b | The carry-over is weaker in units whose validation R2res (uncentred, D16) is not positive | rho(R2res > 0) - rho(R2res <= 0) with its 90% cluster-bootstrap interval, per horizon; supported if the interval lies above 0; not decided when a group has fewer than 8 units |
| **H4** | At episode origins, AR-LRX loses ground to XGBoost | Q_h = [RMSE_AR-LRX / RMSE_XGBoost] at origins > 150 ug/m3 divided by the same ratio at the other origins; Q_h > 1, one-sided bootstrap p-value, one test per horizon. XGBoost is the comparator because it is the second-stage learner of AR-LRX fitted alone, so Q_h isolates what the linear first stage and the gate add in episodes |
| H5 | The directions of H1, H2 and H3a hold in Shanghai and Guangzhou | per city: G_24 - G_1 > 0, median of the station means of d > 0 and rho > 0 in at least two of the three horizons. Supported in a city if all three hold; overall if in both cities. Intervals are reported; with two or three stations per city the decision rests on the signs, not on significance |

**Change from the draft hypotheses (disclosed).** The working plan (17 December 2026)
stated H2 in the opposite direction ("at h = 1 the gate closes more often and the soft
weight is smaller than at h = 24"). The pseudo-split gate weights (D44, table in section 1)
point the other way, and H2 is registered in the direction of the development evidence.
H1, H3 and H4 are registered as drafted.

**Forecast-accuracy comparison (results table, all models).** For each dataset and
horizon, every model against primary AR-LRX on the test year: RMSE, MAE, relative RMSE
difference with its two-way bootstrap 95% interval, and a Diebold-Mariano test of the
squared-error difference averaged over stations per origin hour (seed-pooled losses),
Newey-West variance with lag L = max(h - 1, floor(4 (T/100)^(2/9))), Harvey-Leybourne-Newbold
correction, two-sided. Benjamini-Hochberg at q = 0.05 over all models x horizons of a
dataset. These are descriptive of the benchmark and are not part of the confirmatory
family.

## 10. Secondary analyses (descriptive, defined now)

- **Residual conditions (RQ2).** By station, origin (season), horizon, episode regime and
  heating season: validation R2res, w*, soft weights, gates closed, and the RMSE change of
  primary AR-LRX against S1, XGBoost and persistence.
- **Prediction intervals (D39, resolves D40).** Every model, nominal 80% and 95%; method B
  (Mondrian split conformal per site, horizon and origin regime) primary, method A reported;
  calibration on the validation block of the same origin (the season before the test
  block). Coverage, mean width and interval score overall and by stratum. Sensitivity:
  adaptive conformal inference (Gibbs and Candes, 2021; to be checked before citing) with
  step gamma = 0.005, run forward in time per site and horizon using only errors whose
  target hour is at or before the origin.
- **Warnings (D41, resolves D42).** Events PM2.5 > 75 and > 150 ug/m3; probabilities from
  the method-B conformal predictive distribution. Primary verification: Brier score, Brier
  skill score against the site climatology of the calibration rows, Murphy decomposition.
  Added: area under the ROC curve and relative economic value over cost/loss ratios 0.01 to
  0.99 (Richardson, 2000). In the onset and continuation strata the skill score uses the
  climatology of the same stratum; models are compared by Brier-score differences with
  two-way bootstrap intervals. The categorical rule P >= 0.5 is reported as in D41, with
  the note that it does not suit rare events (D42).
- **Explanation of the correction (D43, D45).** TreeSHAP of the second stage of primary
  AR-LRX on the four Beijing test blocks, five seeds, definitions and wording rules of D43;
  the replication markers of `fig_main_shap_regime` are the four origins (D45).
- **Supplementary city.** Chengdu: every analysis of Shanghai and Guangzhou, reported
  separately.

## 11. Sensitivity analyses (pre-specified)

1. Day-of-year terms removed from the common matrix of linear regression, Ridge, XGBoost,
   LightGBM and primary AR-LRX (D44; plan `sens_nodoy_bj12`); H1 and the results table
   recomputed.
2. Target hours inside runs of 12 or more identical values excluded from scoring (D12; no
   new fit).
3. The 70/15/15 split (section 4).
4. Seed-averaged predictions in place of seed-pooled losses (D37).
5. Outcome-defined episode stratum for H4 (descriptive, D15).

Not performed, with reasons: validation on the same season one year earlier (D8; it needs
new splits, and the seasonal origins already test transfer across seasons); log1p target
(D35); upwind input (D38).

## 12. Exclusions, failures and deviations

- Runs on the reference machine only (Windows PC of the first author, Python 3.10.11,
  `requirements.txt`; decided 20 December 2026). Tree-model seed realizations differ between
  Windows and Linux (D37), so no confirmatory job runs elsewhere.
- `tools/stage3_run.py run --plan <plan>` writes every job once, atomically, with its SHA-256
  in `results/confirm/manifest.jsonl`; a restarted run skips finished jobs and stops on any
  changed file (D46). `verify` is run before every analysis and before the archive.
- A job that stops on an error is run once more on the same commit. A model that still
  fails on a design is reported as missing there and left out only of the comparisons that
  need it; nothing is refitted with changed settings.
- Analysis tables are produced only by the analysis code frozen at registration
  (section 14) from the stored predictions.
- Any deviation from this document is listed, with its reason, in a "Deviations" section of
  the results report and in the decision log; none is applied silently.

## 13. Compute budget and run order

Rule of D47 (pilot cost x fit size of the target design / fit size of the pilot design,
safety factor 1.25) with the neural cost of the adopted schedule (D50); reference machine,
measured 19-20 December 2026 (`reports/stage3/budget.json`):

| Order | Plan | Jobs | Hours | Predictions (GB) |
|---|---|---|---|---|
| 1 | `confirm_bj12` (H1-H4) | 672 | 104.5 | 1.19 |
| 2 | `confirm_shanghai` (H5) | 492 | 12.3 | 0.17 |
| 3 | `confirm_guangzhou` (H5) | 492 | 8.2 | 0.11 |
| 4 | `supp_chengdu` | 492 | 12.3 | 0.17 |
| 5 | `main_bj12`, `main_shanghai`, `main_guangzhou` | 369 | 24.0 | 0.53 |
| 6 | `sens_nodoy_bj12` | 204 | 23.2 | 0.25 |
| | total | 2,721 | 184.6 | 2.42 |

Plans 1 to 3 carry every confirmatory hypothesis (about 125 h). The TreeSHAP analysis of
section 10 refits the second stage of primary AR-LRX (D43) and is budgeted separately in
Stage 6 (about 22 h: the D44 run time of 3.9 h for the pseudo split, times four origins,
times their mean fit size relative to the pseudo design, about 1.4).

## 14. Readiness at registration (open items of this draft)

1. **Analysis code** for sections 9 to 11 (scoring, seed pooling, two-way and cluster
   bootstrap, Diebold-Mariano with Newey-West and HLN, the hypothesis decisions, intervals,
   warnings), written and tested end to end before the tag on a dry run of the confirmatory
   plans over development origins inside the training window, with every estimate masked in
   the tracked tables (as in the earlier study's readiness check).
2. Repository metadata for the archive: licence, `.zenodo.json`, authors and affiliations.
3. Approval of this document by the first author.
