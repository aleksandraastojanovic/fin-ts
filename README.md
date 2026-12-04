# Regime-Aware Evaluation of Statistical and Deep Learning Models for Financial Time Series Forecasting

> **Status: Phase 4 of 6 complete.** The data pipeline, market regimes, baselines, ARIMA, the
> LSTM, the Transformer and the walk-forward framework are implemented and tested. No final
> experiment has been run, so this repository contains no model results. The methodology below
> was fixed before any model was evaluated. Sections marked *(planned)* describe steps that are
> not implemented yet.

## Research question

Do LSTM and Transformer models give statistically significant out-of-sample improvements over
ARIMA and simple baselines when forecasting next-day SPY total returns? Does the answer differ
between bull, bear and sideways market regimes?

The study is not designed to show that deep learning wins. Finding that no model consistently
beats a zero-return forecast would be a valid result.

## Motivation

Daily equity index returns are close to unpredictable in the mean. Deep learning forecasts for
them are nevertheless often reported without strong baselines, temporal validation or
significance tests. This project evaluates statistical and neural models under one leakage-free
walk-forward protocol. It then asks whether any apparent gains survive formal testing, both
overall and within market regimes.

## Dataset

- **SPY** (SPDR S&P 500 ETF Trust), daily, from Yahoo Finance via `yfinance`. The sample runs
  from 1993-01-29, SPY's first trading day, to 2025-12-31. That is 8,288 trading days,
  8,287 daily returns and 133 dividend events.
- The data is downloaded once (`auto_adjust=False`, `repair=False`). Three series are kept: the
  raw close, the cash dividends, and Yahoo's adjusted close, which is used only as a check. The
  data is stored locally as Parquet and is not committed to the repository.
- **Validation** (all checks passed):
  - Dates are in order, with no duplicates and no missing values.
  - All prices are positive; there are no splits and no zero-volume days.
  - The first date is SPY's first trading day.
  - Every full year has 248–254 trading days.
  - Only three gaps exceed four calendar days, all real market closures: September 2001,
    2 January 2007 (a national day of mourning) and Hurricane Sandy in October 2012.
  - The raw data reproduces Yahoo's adjusted returns (see below).
- **Metadata:** download timestamp, date range, counts, every check result, package versions and
  the data config.
- **Hash:** a SHA-256 hash of the processed dataset (date, close, dividends, return in a fixed
  text form). It is checked every time the data is loaded. The processed data is built from raw
  closes and dividends only, so Yahoo rescaling its adjusted prices after a later dividend does
  not change the hash; a change to any historical value does.
- **Data version used:** SHA-256 `c4f99eba280d…`, downloaded on 2026-11-28.

## Target variable

$$r_t = \ln\left(\frac{C_t + D_t}{C_{t-1}}\right)$$

$C_t$ is the raw close and $D_t$ the cash dividend whose ex-date is day $t$. This is the
one-day holding-period total return, the same convention CRSP uses. It is what an investor
earns by holding SPY from the close of $t-1$ to the close of $t$.

**Relation to Yahoo's adjusted close.** Yahoo instead multiplies all earlier prices by
$1 - D_t/C_{t-1}$, which yields $\ln(C_t/(C_{t-1}-D_t))$. Our raw data reproduces Yahoo's
adjusted returns to within $1.3\times10^{-6}$ on every day. The two conventions differ only on
ex-dividend days, by roughly (dividend yield × that day's return): at most $2.6\times10^{-4}$,
and they never disagree on the sign. We use the total-return form because it is the realized
return of a position that actually exists. Yahoo's form treats yesterday's capital as already
net of a dividend that has not been paid yet.

The forecast of $r_t$ uses only information available at the close of $t-1$. The horizon is one
trading day.

## Model inputs

Every model sees only past daily returns. The upcoming dividend amount is **not** used as an
input, for three reasons:

- **Information availability.** Yahoo provides ex-dates and amounts but not declaration dates.
  Without another source we cannot establish that an amount was public by the close of $t-1$.
- **Timing uncertainty.** Using it anyway would risk look-ahead bias.
- **Information parity.** The baselines and ARIMA see only returns. Giving the neural networks
  extra information would mix up the effect of the architecture with the effect of the inputs.

The total-return target already removes the mechanical price drop on ex-dividend days.

## Market regimes

Regimes are used only to split the evaluation; they are never model inputs. They are computed
from the rules below, never from historical event dates. Both rules use a **total-return index**:

$$I_{1993\text{-}01\text{-}29} = 1, \qquad I_t = I_{t-1}\cdot\frac{C_t + D_t}{C_{t-1}}$$

- **Primary (three regimes).** $R = I_{t-1}/I_{t-127} - 1$. Bull if $R > +8\%$, bear if
  $R < -8\%$, sideways otherwise (bounds inclusive).
- **Alternative (binary robustness check).** Bull if $I_{t-1}$ is above the average of
  $I_{t-200},\dots,I_{t-1}$, otherwise bear.

The label for day $t$ uses the index only up to $t-1$. Tests confirm that changing the price on
day $t$ (or later) never changes the label for day $t$.

**Why a total-return index?**

- It is the same series the models forecast and are scored on.
- It reproduces the originally specified dividend-adjusted price basis. Labels computed from
  Yahoo's adjusted close are identical on every test day except one alternative-definition day.

**Regime counts in the test years 2005–2025** (5,283 days, not rebalanced):

| Definition | Bull | Sideways | Bear |
|---|---|---|---|
| Primary | 2,339 (44.3%) | 2,534 (48.0%) | 410 (7.8%) |
| Alternative | 4,221 (79.9%) | – | 1,062 (20.1%) |

**Comparison with a price-only index (documentation only).** Dividends raise the 126-day trailing
return by 0.31–2.15 percentage points (0.98 on average). With a price-only index:

- 358 primary labels (6.8%) would move down one step: 300 from bull to sideways and 58 from
  sideways to bear.
- 116 alternative labels (2.2%) would move from bull to bear.
- No label moves in the other direction.

**Bear episodes (descriptive only).** Runs of bear days fewer than 63 trading days apart are
grouped into one episode. Primary definition, test years:

| Period | Bear days (total-return index) | Bear days (price-only index) |
|---|---|---|
| 2008-01 – 2009-05 | 216 | 237 |
| 2010-07 | 1 | 4 |
| 2011-08 – 2011-11 | 45 | 56 |
| 2015-08 – 2015-09 | 3 | 6 |
| 2016-01 – 2016-02 | 18 | 27 |
| 2018-12 – 2019-01 | 6 | 7 |
| 2020-03 – 2020-04 (to 2020-05-14 price-only) | 19 | 21 |
| 2022-04 – 2022-11 | 95 | 101 |
| 2025-04 | 7 | 9 |
| **Total** | **410** | **468** |

Both indices find the same nine periods; start and end dates shift by a few days at most. Two
differences stand out:

- **2020 grows under price-only.** It gains two short bear runs in late April and May 2020,
  which merge into the episode and extend it to 14 May.
- **The "substantial episode" count changes (3 vs 5)** when "substantial" means at least 20 bear
  days. That's because two periods sit right at the cutoff: early 2016 (18 vs 27 days) and spring
  2020 (19 vs 21). The 20-day cutoff is only a descriptive label, so the count of substantial
  episodes should not be over-read.

The robust summary is concentration: the two largest episodes, 2008–09 and 2022, contain 76% of
the primary bear days (72% with price-only).

Under the alternative definition, the 1,062 bear days form 16 episodes, 8 of them with at least
20 days. The two largest (August 2007–May 2009 and January 2022–March 2023) hold 56% of the days.

`python report.py --regimes` writes all of these tables and two figures to
`results/regimes-<data hash>/`: the SPY price with regimes shaded, and annual regime counts.

## Walk-forward evaluation

There is one test fold per year from 2005 to 2025 (21 folds). The training window grows from
1993-01-29. The fold dates are defined once and shared by every model. Each model receives
returns only up to the end of its test year.

| Test year Y | Neural tuning data | Validation | Final training (all models) |
|---|---|---|---|
| 2005 | 1993-01-29 – 2003-12-31 | 2004 | 1993 – 2004 |
| … | … | … | … |
| 2025 | 1993 – 2023 | 2024 | 1993 – 2024 |

- **Neural models** (LSTM and Transformer). Each configuration is trained with
  all five seeds. The configuration with the lowest mean validation MSE is chosen, and the epoch
  count is the median of the five seeds' best epochs. The models are then reinitialized and
  retrained on all data before $Y$, with the scaler fit on that training data only. That gives
  840 training runs in total. Details in [Neural network training](#neural-network-training).
- **ARIMA.** Select the order by AIC on data before $Y$. Forecast one day ahead, and only after
  each forecast append the realized return (`append(..., refit=False)`).
- **Common sample.** Metrics are computed only on dates where every model has a forecast. If a
  model is missing dates (for example because of a documented failure), the run's metadata
  reports how many and which years.
- **No look-ahead, tested.** For every model, the tests check that:
  - changing $r_t$ or any later return never changes the forecast for day $t$;
  - ARIMA's order and parameters are unaffected by test-year values;
  - each actual return is appended only after its own forecast;
  - models never receive data after their test year;
  - fold boundaries are correct for all 21 years, on synthetic dates and on the real data.

### ARIMA details

- **Parameterization.** With $d = 0$, statsmodels estimates a regression on a constant with
  ARMA errors, so the constant is the process mean.
- **Percent units.** Models are fitted on returns in percent, because the likelihood is
  better-conditioned at that scale. Forecasts are converted back. Rescaling shifts every
  candidate's AIC by the same amount, so the AICs are reported on the original return scale.
  - Why this matters: on 1993–2004 training data, fitting in raw units sometimes stopped at a
    clearly worse likelihood while still reporting convergence (ARIMA(1,0,1): AIC −18,424 instead
    of −18,439), and that changed the selected order.
- **Iteration limit.** At most 500 optimizer iterations; statsmodels' default of 50 stopped
  ARIMA(3,0,3) three iterations short of converging.
- **Failures.** A candidate is eligible only if it converged. Fits that fail or don't converge
  are logged with their warnings and excluded. If no candidate converges, the model makes no
  forecasts for that year and the failure is recorded; nothing is substituted.
- **Diagnostics so far** (training data only, run before any test-period evaluation):
  - All 336 candidate fits (21 folds × 16 orders) converged.
  - The only warnings were statsmodels' notices about starting values.
  - AIC chose the largest order in the grid, (3,0,3), in 17 of 21 folds.

## Models and baselines

| Model | Description |
|---|---|
| Zero return | $\hat r_t = 0$ (primary benchmark) |
| Expanding mean | Mean of all returns observed before $t$ |
| Always up | Directional benchmark only (no return forecast) |
| ARIMA(p, 0, q) | With constant; $p, q \in \{0,1,2,3\}$ selected by AIC |
| LSTM | 2 layers, dropout 0.2, linear head on the last time step; window $\in \{20, 60\}$, hidden size $\in \{32, 64\}$ (12,961 or 50,497 trainable parameters) |
| Transformer | 2-layer encoder, $d_{model}=64$, 4 heads, feed-forward width 128, dropout 0.1, learned positional encoding, causal mask, linear head on the last position; window $\in \{20, 60\}$ (68,417 or 70,977 trainable parameters) |

The neural models use Adam (learning rate 0.001), MSE loss, batch size 64, at most 100 epochs,
early stopping with patience 10, and seeds 42, 123, 2024, 7 and 99. The primary neural forecast is
the per-date mean of the five seed forecasts; individual seeds are also reported.

**Transformer details** (`fints/models/transformer.py`):

- **Input.** A linear layer maps each daily return in the window to 64 dimensions. A learned
  positional embedding, one vector per window position initialized from $N(0, 0.02^2)$, is added.
- **Encoder.** Two standard PyTorch encoder layers with PyTorch's defaults (layer norm after each
  sublayer, ReLU). Each layer is initialized separately; `nn.TransformerEncoder` would copy one
  layer and start both from identical weights.
- **Causal mask.** Position $i$ attends only to positions up to $i$. A test checks that changing
  the input at one position leaves the encoder output at every earlier position unchanged.
- **Output.** A linear head on the last position (the day before the target), as in the LSTM.

## Neural network training

The same procedure is used for the LSTM and the Transformer (`fints/training.py`).

- **Inputs.** The input for target $r_t$ is the window $r_{t-W},\dots,r_{t-1}$, so the
  target-day return is never part of its own input. Inputs and targets are standardized with one
  scaler, fitted on returns from a training period only:
  - **Tuning step:** returns before $Y-1$. The validation year is excluded.
  - **Final step:** all returns before $Y$. At that point $Y-1$ is training data; the test year
    never is.
- **Training.** Adam (learning rate 0.001) and MSE on standardized returns, batch size 64. Batches
  are shuffled with a generator seeded by the run's seed.
- **Early stopping (tuning only).** Validation MSE is computed after every epoch. Training stops
  after 10 epochs without improvement, and the best epoch's weights give the configuration's
  validation score.
- **Selection.** The configuration with the lowest mean validation MSE over the five seeds wins.
  The epoch count is the median of the seeds' best epochs, rounded up. The final models train for
  exactly that many epochs, with no validation data.
- **Forecasts.** Parameters stay fixed during the test year, and each window ends the day before
  its target. Forecasting all windows at once therefore gives the same forecasts as forecasting
  day by day, up to float32 rounding (a test bounds the difference at $10^{-5}$ in standardized
  units).
  Tests confirm that changing $r_t$ or later never changes the forecast for $t$, and that test-year
  values never change the validation losses, early stopping, scalers or selected configuration.
- **Compute.** On an Apple M5 CPU (4 PyTorch threads), the full LSTM tuning for the first fold
  (4 configurations × 5 seeds, training on 1993–2003 and validating on 2004) took 2.5 minutes.
  Early stopping triggered in every run (best epochs 2–30). Scaling with training-set size, the
  whole LSTM walk-forward is estimated at about 2 hours. The Transformer tuning for the same fold
  (2 configurations × 5 seeds) took 2.6 minutes, with early stopping in every run (best epochs
  9–37); its whole walk-forward is estimated at 2–3 hours.
- **Reproducibility.** `set_seed()` seeds Python, NumPy and PyTorch and turns on PyTorch's
  deterministic algorithms. Everything runs on CPU, and the thread count is recorded. The same seed
  gives identical forecasts on the same machine; bitwise equality across platforms is not claimed.
- **Outputs.**
  - `predictions.csv` stores each seed's forecast (`member = seed`) and the ensemble mean
    (`member = ensemble`, empty seed). Baselines and ARIMA are `single`.
  - `training_history.csv` holds every epoch's training and validation loss, for tuning and final
    runs, on standardized returns.
  - `selected_hyperparameters.json` records, per fold: the chosen configuration and epoch count,
    the trainable parameter count, every candidate's validation MSE and best epoch per seed, both
    scalers, and the training time.

## Evaluation metrics

- **RMSE** and **MAE.**
- **RMSE skill vs. the zero forecast:** $1 - \mathrm{RMSE}_{model}/\mathrm{RMSE}_{zero}$. This is
  not an out-of-sample $R^2$.
- **Directional accuracy.** Days with a zero realized return are excluded. A forecast of exactly
  zero is a "no call": it stays in the denominator and is never counted as correct. A model that
  never makes a call, the zero forecast, gets N/A. The number of evaluated days and no-calls is
  reported.

## Statistical inference *(planned)*

**Diebold–Mariano test against the zero forecast**, on $d_t = e_{zero,t}^2 - e_{model,t}^2$:

- **Calendar-preserving variance.** For a regime $k$, the statistic is the mean of $d_t$ over
  regime-$k$ days. Its Newey–West variance (Bartlett weights, lag 5) is computed on
  $\mathbb{1}\{t\in k\}(d_t - \bar d_k)$ over the full calendar series. Regime days that are far
  apart are therefore never treated as neighbours. This is identical to regressing $d_t$ on
  regime dummies with Newey–West standard errors. The regime is known at $t-1$, so the test is
  conditional on a predetermined variable.
- **Reference distribution.** Two-sided p-values from the standard normal distribution.
  Lags 0, 10 and 20 are reported as a sensitivity analysis. Lag 0 ignores autocorrelation and is
  the least reliable of these.
- **No Harvey–Leybourne–Newbold correction.** That correction and its $t_{n-1}$ reference were
  derived for the equal-weight variance estimator of h-step forecasts. They do not carry over to
  a masked Newey–West estimator, and at our sample sizes they would change no p-value
  materially.
- **Calibration check.** A Monte Carlo check will estimate the false-rejection rate under stated
  synthetic assumptions. Those assumptions are null loss differentials with SPY's realized
  volatility pattern, heavy tails, mild autocorrelation and the actual regime masks. It is a
  calibration check under those assumptions only. It is **not** proof that the test is valid
  under every real-world data-generating process; structural breaks, longer memory and
  differences between episodes are not covered.
- **What is being tested.** We test the forecasts as produced, not population-level models. The
  zero forecast is nested in every model, so for a population-level null this test would be
  conservative.

**McNemar test** of directional correctness against always-up, on identical dates. The exact
version is used when there are fewer than 25 discordant pairs.

**Moving-block bootstrap** for RMSE skill:

- **What is resampled.** Actual returns, every model's forecasts and the regime labels are
  resampled together, in blocks of consecutive trading days drawn from the full 2005–2025
  timeline. This keeps their alignment and their order within each block.
- **How regime results are computed.** Regime-specific skill is computed from the resampled days
  carrying that label; a bear-only series is never built.
- **Block length 20.** About one trading month, chosen in advance. It is close to $n^{1/3}$
  (17 for n = 5,283), the usual order for block length. Sensitivity checks use block lengths 10
  and 40.
- **Settings.** 5,000 resamples, 95% percentile intervals, seed 12345.

**Multiple testing (Holm) and evidence tiers:**

| Tier | Groups | Holm families |
|---|---|---|
| Main inference | All days, primary bull, primary sideways | Diebold–Mariano 4 models × 3 groups; McNemar 3 models × 3 groups |
| Exploratory | Alternative bull and bear | Diebold–Mariano 4 × 2; McNemar 3 × 2 |
| Descriptive only | Primary bear, individual episodes, individual seeds, lag sensitivity | None |

- **Models in the families.** The 4 Diebold–Mariano models are the expanding mean, ARIMA, the
  LSTM ensemble and the Transformer ensemble. The McNemar families cover ARIMA and the two
  ensembles. The expanding mean joins them only if its calls are not all identical to always-up.
- **Why primary bear is descriptive only.** About three-quarters of its days come from two
  episodes, and inference about bear markets in general needs episodes, not days, as the unit.
- **Alternative bear is exploratory.** Its results are reported as findings about this sample
  only, for example "on days in 2005–2025 when SPY was below its 200-day average…". They are
  never stated as general claims about bear markets.

## Reproducibility

- **Configuration.** One YAML file, `configs/main.yaml`, holds every parameter.
  `configs/smoke.yaml` runs a small pipeline check whose outputs are labelled `smoke`.
- **Data integrity.** The dataset is hashed, and the hash is checked every time it is loaded.
- **Run outputs.** Each run writes to a new `results/<run_type>-<UTC timestamp>/` directory and
  never overwrites an earlier one. It contains:
  - `predictions.csv`, `metrics.csv` and `regime_counts.csv`;
  - `selected_hyperparameters.json` and `arima_fits.csv` (every candidate fit with its warnings);
  - `config.yaml` (the exact config used), `data_hash.txt` and `metadata.json`;
  - `git_commit.txt`: the commit hash and whether the working tree had uncommitted changes. It is
    read with Git read-only commands, and if no commit exists the file says so.
- **Run types.** Every run is labelled:
  - `final`: the full configured experiment;
  - `smoke`: a pipeline check;
  - `debug`: the main config restricted with `--models` or `--years`.

  Only `final` runs are experimental results. `run.py` prints no performance numbers.
- **Seeding.** Python, NumPy and PyTorch are seeded from one place (`set_seed()`). Everything runs
  on CPU. Bitwise reproducibility across platforms is not claimed.

## Installation

Tested with Python 3.12 on macOS (Apple Silicon), CPU only.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Linux, install a CPU-only PyTorch wheel from `https://download.pytorch.org/whl/cpu` to avoid
downloading CUDA libraries. This setup has not been tested on Linux yet.

## Usage

```bash
pytest                                                        # test suite
python scripts/download_data.py --config configs/main.yaml    # download once; later runs verify the hash
python scripts/download_data.py --force                       # download again and compare hashes
python report.py --regimes                                    # regime tables and figures
python run.py --config configs/smoke.yaml                     # smoke test of the pipeline (not results)
python run.py --config configs/main.yaml && python report.py  # full reproduction (Phases 5-6)
```

## Results

No forecasting experiments have been run yet. This section will be written only from generated
outputs.

## Limitations

- **One asset, one frequency.** The study covers a single ETF at daily frequency.
- **Changing markets.** Returns are nonstationary, and the expanding window weights 1993 as
  heavily as 2024.
- **Few bear episodes.** About 76% of primary bear days come from two episodes (2008–09 and
  2022), so bear-regime results describe those periods, not bear markets in general.
- **Sensitivity to definitions.** Results may depend on the regime definitions. For example, the
  price-only index relabels 6.8% of days.
- **Limited replication.** Only five neural seeds are used.
- **ARIMA's likelihood ignores volatility clustering.** ARIMA is fitted with a Gaussian
  likelihood that assumes constant variance, and AIC picks the largest order in the grid in most
  folds. Both are kept as predeclared; neither is tuned on test results.
- **No trading costs.** Transaction costs are ignored. This is a forecasting study, not a trading
  strategy, and historical forecasting performance does not guarantee future performance.

## Project structure

```
configs/            main.yaml (final experiment), smoke.yaml (pipeline check)
data/               raw/ and processed/ (git-ignored)
fints/              data, regimes, plots, features, training, evaluation, metrics, tests, models/
scripts/            download_data.py
tests/              unit, data and no-look-ahead tests
results/            one directory per run or report (git-ignored)
run.py, report.py   experiment and report entry points
```
