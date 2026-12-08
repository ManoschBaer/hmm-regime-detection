# Hidden Markov Models for Market Regime Detection

This project analyses the usage of HMM models to decrease risk on intraday trading using MACD cross-over (co) and mean-reversion (mr) strategies. The idea is to use a day HMM to identify identify chop days (best for mr trading) or calm days (best for co trading). The next-day predicted HM-state then acts as a veto allowing certain strategies to be used depending on the next-day HM-state-profile. Intraday and day statistics are used to change position sizing depending on the day-state and predicted posterior, and n-minute state and forward volitility, here n is the bar-width used (e.g. 1-, 5-, 15-min bars). 

The dataset contains 2 years of daily and minute OCLHV data gathered from massive.io.

The optimal HMM is selected via a grid search over the number of states, the random seed, and the covariance type (diagonal or full), using the BIC as the selection criterion.

The project contains a vectorized Backtest. In the Backtest the HMMs are trained on a 4-week cyclus, 13 cyclusses are used for backtesting. Every cyclus the data is split in three parts:
- 4 weeks of backtesting data, not used for training or normalization to prevent look-ahead bias.
- a test set to analyse forward volitility of the trained HMM models.
- a train set to train the HMMs.

For the intraday and day HMMs the test set contains 4 and 12 weeks of data, respectively. 

## Layout

- data_pipe.py: data_pipeline transforming OCLHV-data into state features, computes train/test/backtest data, used in gs_analysis.py and Backtest.py
- Analysis: contains analysis of the day and intraday grid search methods; and analysis of the data.
- Backtest: contains vectorized Backtest.

## 1. data_pipe.py

data_pipe.py turns raw OCLHV bars into the normalized features needed for training, analysis and backtesting. It contains three components: DataPipeline (loading + feature engineering, done once per ticker), NormalScaler (z-scoring fit on train data only), and a dataclass: WindowData (one walk-forward window: cleaned features, sequences, and the scaler needed to unscale model parameters back to real units).

Data is read from a per-ticker DuckDB file (`{ticker}_{T_data}.duckdb`, with `T_data` the bar-type (day or minute)). For minute data, bars are restricted to regular market hours (09:30-15:59). A 2-minute look-ahead open (`open_2min_shift`) is stored so signals generated at bar $t$ can be executed at the open of bar $t+1$, mirroring how positions can realistically be sized and entered in live trading.

For period > 1 (e.g. 15-minute bars built from 1-minute bars), bars are downsampled to period-aligned buckets before features are computed. high/low are rolling extrema over the last p bars, open is the open p-1 bars ago, and a rolling p-bar volume sum is kept (`1_period_volume`). For minute data, the 1-min shifted variants `high_2min_shift`/`low_2min_shift` (2-min shifted next period's high/low) are kept for backtest early stopping.

### Features

- `1_period_return`: log return, $r_t = ln(C_t / C_{t-1})$, with $C_t$ the closing price at time $t$.
- `vol_raw`: \
            Garman-Klass volatility for minute bars: \
            - gk_var = $0.5 * ln(H/L)^2 - (2ln2 - 1) * ln(C/O)^2$, clipped at 0, then smoothed with an EWMA with decay $\lambda = 0.94$. \
            Yang-Zhang volatility for daily bars: \
            - overnight = $\ln(O_t / C_{t-1})^2$ \
            - oc        = $\ln(C_t / O_t)^2$ \
            - rs        = $\ln(H/O) \cdot \ln(H/C) + \ln(L/O) \cdot \ln(L/C)$      (clipped at 0) \
            - k = $0.34 / (1.34 + (\bar{n}+1)/(\bar{n}-1))$,   $\bar{n} = (1+\lambda)/(1-\lambda)$ \
            - YZ = overnight $+ k\cdot oc + (1-k) \cdot rs$, smoothed with an EWMA with decay $\lambda = 0.94$.
- The overnight gap share overnight / YZ (clipped to [0,1]) is kept as a day-level feature.
- `rel_volume` (minute bars only): time-of-day (tod) normalized volume, see below.

All features are causal.

Given a train period (everything before `train_end`) and a test window (everything between `test_start` and `test_end`), features are normalized and transformed as follows:
- tod bucket normalization (minute data only): volume and volitality (vol) depend strongly on time of day (U-shape). Each feature is ratio-normalized by the train-set median of the same tod bucket: e.g. `rel_vol` = ln(vol / median_train(vol | tod)). To preserve causality train medians are applied to both train and test.
- Winsorization: each feature is clipped to the train set's [0.001, 0.999] quantiles, applied to both train and test. This reduces the influence of single extreme bars on HMM fits.
- z-scoring: NormalScaler computes mean/std on train only and standardizes both sets. The scaler is stored in WindowData to unscale model parameters back to real units.
- Sequence splitting: the data arrays are cut into one sequence per trading day, so the HMM never fits transitions across trading days.

WindowData is a dataclass storing: the train/test date boundaries, z-score normalization class, the winsorization quantiles, `X_train`/`X_test` (lists of arrays used directly for HMM fitting), raw test returns (unwinsorized, unscaled), and the test bars as DataFrames (containing all features, not just training ones).

## 2. gs_analysis.py
Contains Walk-forward fitting, model selection, and diagnostics; this file answers "do the states mean anything and how stable are they?"; it is more a quality analysis rather than a financial analysis of the HMM. A Gaussian emission HMM with K hidden states (pomegranate DenseHMM, normally distributed emissions with diagonal or full covariance) is fitted per walk-forward window with random initialization, up to 200 EM iterations. `grid_search` fits models over `covariance_type` $\in$ (`diag`, `full`), `K` $\in [3, 6]$, and 10 seeds and selects the lowest BIC. Fits are rejected if the BIC is non-finite or if any covariance has an eigenvalue < 1e-8 (numerically singular matrix). Failed fits are counted and reported. WalkForward slides over the data with `train_months` of history per window and a 1-month (minute) or 3-month (day) test step, re-running the grid search every window. Per window it saves BIC/K/seed/covariance diagonality, computed diagnostics and a summary.

### Diagnostics (per window, per HMM)

For each fitted model, Diagnostics computes the state parameters, the posterior probabilities $\gamma_t(k)$ and the Viterbi hard state path. The following metrics are computed:
- Forward-vol: for horizons H $\in$ {6, 12, 24, 78} bars (minute) or H $\in$ {1, 5, 10} (days), computes realized forward vol $std(r_{t+1..t+H})$ and reports per-state mean/std/n of forward vol.
- Posterior confidence & entropy: distribution of $max_k \gamma_t(k)$ and of the posterior entropy $-\Sigma_k \gamma_t(k) \ln \gamma_t(k)$ (max uncertainty equals ln K), grouped by state. Low entropy / high max-probability means the model is decisive about the state.
- Occupancy by time: mean and std of posterior per state per tod (minute data) or per date (day data). This reveals tod dependency of states.
- KL divergence matrix: symmetric KL between each pair of Gaussian emissions,
    $KL(i||j) = \tfrac{1}{2} [ \mathrm{Tr}(\Sigma_i^{-1} \Sigma_j) + (\mu_i-\mu_j)^{T} \Sigma_i^{-1} (\mu_i-\mu_j) - d + \ln|\Sigma_j|/|\Sigma_i| ]$
reports matrices that are both unaveraged and averaged over both directions, and a matrix that weights each pair by the stationary occupancy $\pi_i \, \pi_j$, with $\pi$ the stationary distribution of the transition matrix (eigenvector of $A^T$ for eigenvalue 1). Used to check whether states are actually distinct and actually visited.
- Run lengths: median/mean/p90 Viterbi persistance time per state versus prediction $E[run] = \frac{1}{(1 - A_{ss})}$, with $A_{ss}$ the same-state transition probability. Mismatch flags a state that is visited in burst-lengths not represented by the transition matrix.
- Forward label checks: compares each state's fitted $(\mu, \sigma)$ (unscaled) with the forward mean and vol of returns realized after H bars starting from a bar with that state.
- OOS log-likelihood per bar: out-of-sample log-likelihood.
- Refit stability (`stability_vs_model`): Pearson correlation between consecutive windows' posteriors after canonically sorting states by vol. NaN when `K` changed between windows. This quantifies the label-switching and fit-stability across refits.

## Backtest.py
Vectorized backtest of the two-layer HMM trading rule. All entry/exit logic is event-based (1 = enter, 0 = exit, NaN = hold), position sizing can be attached per entry. Position sizing is completed using `pd.Series.ffill()`

### Strategy layers:
- Signal: MACD co (fast 12 / slow 26 / signal 9) direction on n-minute bars: long while MACD > signal line, flat otherwise. A mr arm (z-score entry/exit) is created for later implementation. The day is always closed flat.
- Daily regime layer (day_veto): a daily-bar HMM classifies each day. States are labeled from their efficiency ratio $ER = |\Sigma r| / \Sigma |r|$ on the calibration window: trending states (ER ≥ eff_hi) allow co entries, choppy states veto them. The next day's state is predicted with the transition matrix: $predicted_{t+1}  = \argmax(\gamma_t A)$, so entries on day t+1 only rely on information of day t.
- Risk / sizing layer: on every entry, position size is min(day vol-target size, intraday risk-based size), capped at max_position (2x):
    - Vol targeting via the daily layer: state-conditional daily vol ($\sigma_d$ = median EWMA Yang-Zhang vol of the day-state) gives `size_vol` = `target_ann_vol` / $(\sigma_d \sqrt(252))$.
    - Risk-based sizing via the intraday layer: the minute HMMs current state determines bar vol $\sigma_m$ and expected trade length $h$, `stop_pct` = $k \cdot \sigma_m \cdot \sqrt(h)$ ($k = 2.5$),  `size_risk` = `risk_per_trade` / `stop_pct`. $h$ is the median trade duration of the plain co on the calibration (test) window. It uses a shrinkage chain to account for states with not enough trades in the calibration window.
- Early stopping: hard stop set at `entry` * (1 - `stop_pct`) (entries fill at 2-min's open after detecting an entry signal). Stops are compared against the next period's high/low (`high_2min_shift`/`low_2min_shift`), so no same-bar look-ahead; after a stop the position is closed until the signal itself fires a new entry.

### Fitting & calibration

HMM.fit splits each 4-week backtest cycle into a calibration window and a backtest window, both normalized with the same train-set statistics. HMM models are stored on disk (.pt with .pkl fallback) to speed up future reruns; otherwise BIC grid search runs (same criterion as in `gs_analysis.py`).

Posteriors and states assignment computation in the backtest is causal. `_forward_filter` uses pomegranate to evaluate the emission log-probabilities of each observation under each state, and then applies the forward algorithm explicitly using the model's transition probabilities:
    $\alpha_t(j) = [\Sigma_i \alpha_{t-1}(i) A_{ij}] \cdot \mathcal(N)(x_t; \mu_j, \Sigma_j)$
returning filtered probabilities $P(z_t | x_1..x_t)$, so the trader at bar t is never given future observations.

### Execution & accounting

- Costs: commission + slippage per side (CostModel, default 1 + 2 = 3 bps), charged on position changes (entries/exits).
- Returns are computed on `open_1min_shift` (signal at bar close, fill one minute later); $return = pos \cdot ret - |\delta pos| \cdot cost\_fraction$.
- Metrics: annualized Sharpe, total return, max drawdown.
- A trade log per experiment records entry/exit times, day state, minute state, bars held.

### Experiments

The experiments dict is a combination of each factor turned on/off: daily veto, daily vol-targeting, intraday (stop + risk) sizing, and early stopping, running from pure co to full_model. `BackTest.run` loops over 4-week walk-forward windows between `d_start` and `d_final`, refitting and calibrating the day and intraday HMMs each cycle. The `__main__` block runs the full experiment grid per ticker with multiprocessing.

## To do

- Implement short selling co and mr strategies in the Backtest.py.
- Implement grid search for parameter optimazation in Backtest.py.
- Write analysis script for backtest results.
- Gather more data.

## Remarks
- LLMs have been used as a tool to generate code. All code and mathematics have been verified to work as intended and have been altered to increase clarity or improve performance.
- This project is an application of machine learning and statistical modelling to financial trading data. Coming from a background in physics and machine learning, this also serves me as an opportunity to develop practical experience with quantitative finance. Therefore, the projects intend is to explore HMM behaviour and explore financial time-series data, rather than building an actual trading-algo.
- The project is still under active development. The main focus is on establishing a complete backtesting and analysis framework. Subsequent work will focus on refining feature engineering, analysing hidden states and evaluating state definitions and trading rules.