"""
Backtest evaluation + diagnostics.

Backtest strategies:
    -- Cross over based trading algo
    -- 2-layered HMM based trading algo with risk adjusted position sizing
       (CO only for now; MR is a one-column addition later)

Simplifications:
    -- Entries/exits at bar open, 2 minute after entry signal.
    -- Early stopping computed on the high/low of the 2-min shifted period-bars
    -- EOD flat
"""
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import date, timedelta
from itertools import product
from dataclasses import dataclass
from scipy.special import logsumexp
import torch
import contextlib
import multiprocessing as mp
import pickle 
import os

from pomegranate.distributions.normal import Normal
from pomegranate.hmm.dense_hmm import DenseHMM

Base = Path.cwd().parent  # ssd
import sys
sys.path.append(f"{Base}")

from data_pipe import DataPipeline

# ------ Configs ------
@dataclass
class CostModel:
    commission_bps: float = 1.0        # per transaction
    slippage_bps: float = 2.0          # per transaction
    def cost_fraction(self):           # per transaction
        return (self.commission_bps + self.slippage_bps) * 1e-4

@dataclass
class RiskConfig:
    target_ann_vol: float = 0.15
    max_position: float = 2.0          # max leverage of base
    stop_vol_mult: float = 2.5         # stop distance = k * state_vol * sqrt(h)
    min_position: float = 0.05
    risk_per_trade: float = 0.005      # loss at stop-out, fraction of position size

# ------ Data ------
def _load_data(ticker, m_period):
    df_min = DataPipeline(ticker, 'minute', m_period).raw
    df_day = DataPipeline(ticker, 'day', 1).raw
    return df_min, df_day

# ------ Events ------
def co_direction(close, fast=12, slow=26, signal=9):
    """
    Generates long-only MACD crossover signals.

    A value of 1 indicates that the MACD line is above its signal line;
    0 indicates that it is below or equal to the signal line.

    Parameters:
        close: pd.Series; closing prices, ordered chronologically.
        fast: int; fast EMA span.
        slow: int; slow EMA span.
        signal: int; signal-line EMA span.

    Returns:
        pd.Series: binary directional signal with the same index as `close`.
    """
    macd = close.ewm(span=fast, adjust=False).mean() - close.ewm(span=slow, adjust=False).mean()
    line = macd.ewm(span=signal, adjust=False).mean()
    return pd.Series(np.where(macd > line, 1.0, 0.0), index=close.index)

def mr_direction(close, lookback=40, z_entry=2.0, z_exit=0.5):
    """
    Generates long-only mean-reversion signals from a rolling price z-score.

    Enters when the z-score falls below -z_entry and exits when it rises
    above -z_exit. 

    A value of 1 indicates a long position; 0 indicates no position.

    Parameters:
        close: pd.Series; closing prices, ordered chronologically.
        lookback: int; rolling window used to calculate the mean and standard deviation.
        z_entry: float; negative z-score threshold for entering a position.
        z_exit: float; negative z-score threshold for exiting a position.

    Returns
        pd.Series: binary position signal with the same index as `close`.
    """
    z = (close - close.rolling(lookback).mean()) / close.rolling(lookback).std()
    pos = pd.Series(np.nan, index=close.index)
    pos[z < -z_entry] = 1.0
    pos[z > -z_exit] = 0.0
    return pos.ffill().fillna(0.0)

# ----------- HMM Calibration functions -----------
def count_params(K, d, cov):
    """
    Calculates the dof of a Gaussian HMM.

    Parameters:
        K: int; number of hidden states.
        d: int; number of observed features.
        cov: ('diag', 'full'); covariance type of the emission distributions.

    Returns:
        int: total number of free model parameters.

    Notes:
        The initial and transition probabilities are normalized, so each contributes one
        less dof than its number of parameters.
    """
    return K*(K-1) + (K-1) + K*d + (K*d*(d+1)//2 if cov == 'full' else K*d)

def get_model_params(model):
    """
    Extracts the transition matrix and Gaussian emission parameters
    from a fitted HMM.

    Parameters:
        model: DenseHMM

    Returns:
        K: number of states.
        A: transition matrix.
        means: unnormalized feature means matrix.
        covs: unnormalized covariance matrices. 
    
    Notes:
        Covariance vectors are converted into diagonal matrices if covariance_type='diag'
        so that all returned covariance matrices have a consistent shape.
    """
    K = len(model.distributions)
    A = np.exp(np.asarray(model.edges))
    means = np.stack([np.asarray(d.means).flatten() for d in model.distributions])
    covs = np.stack([np.diag(np.asarray(d.covs)) if np.asarray(d.covs).ndim == 1
                     else np.asarray(d.covs) for d in model.distributions])
    return K, A, means, covs

def _as_np(x):
    return x.detach().cpu().numpy() if hasattr(x, 'detach') else np.asarray(x)

def _model_transition_matrix(model):
    """
    Extracts the row-normalized state transition matrix from a pomegranate HMM:
        A[i, j] = P(z[t+1] = j | z[t] = i)

    Parameters:
        model: DenseHMM

    Returns:
        ndarray; shape (K, K); transition probability matrix.

    Raises:
        ValueError: transition-matrix row has an invalid or zero sum.
    """
    log_edges = _as_np(model.edges).astype(float)
    A = np.exp(log_edges - np.max(log_edges, axis=1, keepdims=True)) # Numerical stability: avoids overflow and reduces underflow by bounding exponents to [-inf,0]
    row_sum = A.sum(axis=1, keepdims=True)
    if np.any(row_sum <= 0) or not np.all(np.isfinite(row_sum)):
        raise ValueError("Invalid HMM transition matrix")
    return A / row_sum # Ensures properly normalized probabilities

def _model_start_probabilities(model):
    """
    Extracts the initial hidden-state probability distribution:
        P(z[0] = k)

    The pomegranate model stores initial-state probabilities in
    log-space. These are converted into normalized probabilities.

    Parameters:
        model: DenseHMM

    Returns:
        ndarray; shape (K,); initial-state probabilities.

    Notes:
        A uniform distribution is used as a fallback if the model does not provide initial-state probabilities.
    """
    starts = getattr(model, "starts", None)
    if starts is None:
        return np.full(len(model.distributions), 1.0 / len(model.distributions))
    log_starts = _as_np(starts).astype(float).reshape(-1)
    p = np.exp(log_starts - logsumexp(log_starts))
    return p / p.sum()

def _forward_filter(model, X):
    """
    Computes causal posterior probabilities in log-space for the hidden states:
        P(z[t] = k | x[0], ..., x[t])

    At each time step, the previous posterior is propagated through
    the transition matrix and updated using the current observation's
    emission probabilities.

    Parameters:
        model: DenseHMM.
        X: ndarray.

    Returns:
        ndarray: shape (T, K); state posterior probabilities.

    Raises:
        ValueError: X is not a non-empty two-dimensional array.
        FloatingPointError: if the posterior cannot be normalized at an observation.
    """
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2 or len(X) == 0:
        raise ValueError("forward_filter expects a non-empty (n_observations, n_features) array")

    # --- Emission probabilities, independent of previous/following state ---
    emission_logp = []
    for dist in model.distributions:
        lp = dist.log_probability(torch.as_tensor(X, dtype=torch.float32))
        emission_logp.append(_as_np(lp).reshape(-1))
    E = np.column_stack(emission_logp).astype(float) # dim: (len(X), K)

    # --- Prediction probabilities, dependent on previous state ---
    A = _model_transition_matrix(model)
    start = _model_start_probabilities(model)
    log_A = np.log(A, where=A > 0, out=np.full_like(A, -np.inf))
    log_start = np.log(start, where=start > 0, out=np.full_like(start, -np.inf))

    log_alpha = np.empty_like(E)
    log_alpha[0] = log_start + E[0]
    log_alpha[0] -= logsumexp(log_alpha[0])
    for t in range(1, len(X)):
        predicted = logsumexp(log_alpha[t - 1][:, None] + log_A, axis=0)
        log_alpha[t] = predicted + E[t] # combine according to Bayes
        norm = logsumexp(log_alpha[t])
        if not np.isfinite(norm):
            raise FloatingPointError(f"Non-finite HMM filter normalization at observation {t}")
        log_alpha[t] -= norm
    return np.exp(log_alpha)

def _decode(model, X):
    """
    Computes state probabilities and their most likely states.

    Parameters
    model: DenseHMM.
    X: list of ndarray

    Returns:
        tuple: 
            gamma: list of ndarray (T_i, K); posterior probabilities for each sequence.
            hard : list of ndarray (T_i,); most likely state at each observation.
    """
    gamma = [_forward_filter(model, x) for x in X]
    hard  = [g.argmax(axis=-1) for g in gamma]
    return gamma, hard

@dataclass
class DayStats:
    """
    Stores day-state properties, from daily bars + day-HMM.
    
    Attributes:
        vol: dict; mapping from state index to median daily volatility.
        eff_ratio: dict; mapping from state index to efficiency ratio, defined as
                    |sum(returns)| / sum(|returns|) over observations assigned to
                    that state. It ranges from zero (strong cancellation between positive and negative
                    returns) to one (returns predominantly in the same direction).
    """
    vol:        dict
    eff_ratio:  dict
    def valid(self, s):
        """
        Checks whether a finite daily volatility estimate exists for a state.

        Parameters:
            s : int; state index.

        Returns:
            bool.
        """
        return s in self.vol and np.isfinite(self.vol[s])

@dataclass
class MinStats:
    """
    Stores minute-state properties, from minute bars + minute-HMM.
    
    Attributes:
        vol: dict; mapping from state index to median daily volatility.
        trade_h: dict; mapping from state index to median trade length.
        trade_n: dict; mapping from state index to number of trades behind the estimates above.
    """
    vol:        dict      # GK
    trade_h:    dict      # '_pooled' = all trades
    trade_n:    dict
    def valid(self, s):
        """
        Checks whether a finite daily volatility estimate exists for a state.

        Parameters:
            s : int; state index.

        Returns:
            bool.
        """
        return s in self.vol and np.isfinite(self.vol[s])

def _calibrate_day_stats(X_cal, day_frames, model):
    """
    Estimates daily volatility and trend efficiency for each HMM state.
    The calibration results are assigned to their most likely state.

    Parameters
        X_cal: list of ndarray
        day_frames: list of pd.DataFrame; corresponding daily dataframes.
        model: DenseHMM

    Returns:
        DayStats: per-state median daily volatility and trend-efficiency estimates.
    """
    _, hard = _decode(model, X_cal)
    rows = []
    for f, s in zip(day_frames, hard): # frame, state
        r = np.log(f['close'] / f['close'].shift(1)).fillna(0.0).to_numpy()
        v = f['vol_raw'].to_numpy()                    # Yang-Zhang EWMA vol per day
        for t in range(len(s)): # time
            rows.append((int(s[t]), r[t], v[t]))
    df = pd.DataFrame(rows, columns=['state', 'ret', 'vol'])
    return DayStats(
        vol   = df.groupby('state')['vol'].median().to_dict(),
        eff_ratio = df.groupby('state')['ret']
                      .apply(lambda x: abs(x.sum()) / x.abs().sum()).to_dict())

def _trade_durations(min_frames, hard):
    """
    Estimates trade durations on calibration window and assigns them to entry states.

    Simulates long-only MACD crossover trades over the calibration frames. 
    Positions are exited at the next exit crossover or at the end of the trading day.

    Parameters:
        min_frames: list of pd.DataFrame; intraday calibration frames.
        hard: list of ndarray; most likely HMM state sequences corresponding to min_frames.

    Returns
        list of tuple: (entry_state, duration_in_bars) for each simulated trade.

    Notes:
        Trade durations measured in bars.
    """
    closes = pd.concat([f['close'] for f in min_frames])
    dates  = pd.concat([f['date']  for f in min_frames])
    state  = pd.Series(np.concatenate(hard), index=closes.index)

    d  = co_direction(closes).diff()
    ev = pd.Series(np.where(d == 1, 1.0, np.where(d == -1, 0.0, np.nan)),
                   index=closes.index)
    ev[dates.ne(dates.shift(-1))] = 0.0 # EOD flat, same as trading

    ent = closes.index[ev == 1] # Enter position
    ext = list(closes.index[ev == 0]) # Exit position
    loc = {i: k for k, i in enumerate(closes.index)}
    ext_locs = sorted(loc[i] for i in ext)
    out = []
    for i0 in ent:
        later = [l for l in ext_locs if l > loc[i0]]
        i1 = closes.index[later[0]] if later else closes.index[-1]
        out.append((int(state[i0]), int(loc[i1] - loc[i0])))
    return out

def _calibrate_min_stats(X_cal, min_frames, model):
    """
    Estimates intraday volatility and trade duration for each HMM state.

    Observations are assigned to their most likely filtered state.
    Median volatility is calculated per state, while calibration trade
    durations are grouped by the HMM state observed at trade entry.

    Parameters
        X_cal: list of ndarray
        min_frames: list of pd.DataFrame; corresponding minute dataframes.
        model: DenseHMM

    Returns:
        MinStats: per-state median volatility, median trade duration and calibration trade counts.

    Notes:
        A pooled median trade duration is also calculated across all
        calibration trades to provide a fallback for states without
        enough observations in the calibration window.
    """
    _, hard = _decode(model, X_cal)
    rows = []
    for f, s in zip(min_frames, hard):
        v = f['vol_raw'].to_numpy()
        for t in range(len(s)):
            rows.append((int(s[t]), v[t]))
    df = pd.DataFrame(rows, columns=['state', 'vol'])

    dur = _trade_durations(min_frames, hard)
    list_h = [h for _, h in dur] # list of trade lengths
    trade_h, trade_n = {}, {}
    for s in df['state'].unique():
        h_s = [h for s1, h in dur if s1 == s] # list of trade lengths per state
        if h_s:
            trade_h[s], trade_n[s] = float(np.median(h_s)), len(h_s)
    if list_h:
        trade_h['_pooled'], trade_n['_pooled'] = float(np.median(list_h)), len(list_h)
    return MinStats(vol=df.groupby('state')['vol'].median().to_dict(),
                    trade_h=trade_h, trade_n=trade_n)

def get_h(min_stats, s, default_h=12, min_trades=5):
    """
    Returns a state-specific estimated trade duration.

    The estimate is based on the median duration of calibration trades
    entered in state s. Estimates with fewer than min_trades observations
    are mixed with the pooled median duration.

    Parameters:
        min_stats: MinStats; intraday calibration statistics.
        s: int; state at trade entry.
        default_h: float, default trade duration when no pooled estimate is available.
        min_trades: int, number of trades required to use the state median without mixing h_pooled.

    Returns:
        int: estimated trade duration in bars.

    Notes:
        Estimate is computed as follows:

        1. state h with calibration trades > min_trades     -> return h_s
        2. state h with calibration trades < min_trades     -> return h_pooled * (1 - trades_s / min_trades) + h_s * trades_s / min_trades
        3. no trades in the calibration window              -> return default_h (hyperparameter)
    """
    pooled = min_stats.trade_h.get('_pooled', default_h)

    h_s = min_stats.trade_h.get(s)
    if h_s is None or not np.isfinite(h_s):
        return pooled                                        # case 2/3
    n = min_stats.trade_n.get(s, 0)
    if n >= min_trades:
        return h_s                                           # case 1
    w = n / min_trades
    return np.ceil(w * h_s + (1.0 - w) * pooled)             # case 2

def assign_states(day_stats, eff_hi=0.35):
    """
    Classifies daily HMM states into trending and choppy regimes.

    States with a trend-efficiency ratio greater than or equal to
    eff_hi are assigned to the crossover strategy. Remaining states
    are assigned to the mean-reversion strategy.

    Parameters
        day_stats: DayStats; daily calibration statistics.
        eff_hi: float, threshold separating trending and choppy states.

    Returns:
        tuple:
            allow_co: set; state indices permitted for co trading.
            allow_mr: set; state indices assigned to mr trading.
    """
    allow_co = {s for s, e in day_stats.eff_ratio.items() if e >= eff_hi}
    allow_mr = {s for s, e in day_stats.eff_ratio.items() if e <  eff_hi}
    return allow_co, allow_mr

# ----------- HMM Training -----------
class HMM:
    """
    Handles HMM training, calibration and preparation of walk-forward data.

    Uses a DataPipeline for the selected ticker and data frequency.
    Models are loaded from disk when available or fitted using grid search
    when no compatible saved model is found.

    Parameters:
        ticker: str.
        T_data: str; data frequency ('minute' or 'day').
        period: int; number of observations per aggregated bar.

    Attributes:
        pipe: DataPipeline; used to construct training, calibration and test windows.
    """
    def __init__(self, ticker, T_data, period=1):
        self.pipe = DataPipeline(ticker, T_data, period)
        self.ticker, self.T_data, self.period = ticker, T_data, period

    def fit(self, d_end, ca_weeks, te_weeks):
        """
        Loads or trains an HMM and calibrates its state characteristics.

        Constructs training, calibration and test windows relative to
        d_end. The model is fitted using the training data, while the
        calibration data is used to estimate state-dependent statistics.
        The test window is returned for backtesting.

        Parameters:
            d_end: datetime.date; end date of the test window.
            ca_weeks: int; number of weeks allocated to the calibration window.
            te_weeks: int; number of weeks allocated to the training window preceding calibration.

        Returns:
            tuple
                stats: DayStats or MinStats; state characteristics estimated on the calibration data.
                model: DenseHMM
                win_te: window object; backtest window returned by DataPipeline.

        Notes:
            The backtest set consists of the te_weeks weeks before d_end. The calibration window 
            consists of ca_weeks weeks before the backtest window starts.
        """
        d_cate = d_end - timedelta(weeks=ca_weeks) # Date separating calibration from test set
        d_trca = d_cate - timedelta(weeks=te_weeks) # Date separating train from calibration set
        win_cal = self.pipe.window(d_trca, d_trca, d_cate)
        win_te  = self.pipe.window(d_trca, d_cate, d_end)

        # --- Open model if exists, else fit using grid search ---
        hmm_loc = rf"HMM_models/{self.ticker}/{self.period}-{self.T_data}/{win_cal.train_start}_{d_trca}"
        try:  # Default loading using torch
            model = torch.load(rf"{hmm_loc}.pt", weights_only=False)
            print(f"Loaded existing model from: {hmm_loc}.pt")

        except (RuntimeError, pickle.UnpicklingError, EOFError, FileNotFoundError) as e:
            print(".pt file not found. Trying .pkl backup." if isinstance(e, FileNotFoundError) 
                  else f".pt file corrupted or incompatible: {e}. Trying .pkl backup.")

        if 'model' not in locals():
            try:  # Backup loading using pickle
                with open(rf"{hmm_loc}.pkl", 'rb') as f:
                    model = pickle.load(f)
                print(f"Loaded existing model from: {hmm_loc}.pkl")

            except (pickle.UnpicklingError, EOFError, AttributeError, FileNotFoundError) as e:
                print(f".pkl file not found." if isinstance(e, FileNotFoundError)
                      else f".pkl file corrupted or incompatible: {e}")

                print("Starting grid search.")
                model, _ = grid_search(win_cal.X_train) # model, (cov, K, seed, BIC, ll)

                os.makedirs(os.path.dirname(hmm_loc), exist_ok=True)

                with open(rf"{hmm_loc}.pkl", 'wb') as f:
                    pickle.dump(model, f)

                torch.save(model, rf"{hmm_loc}.pt")

                print(f"Saved model in both .pkl and .pt formats to: {hmm_loc}.")

        if self.T_data == 'minute':
            stats = _calibrate_min_stats(win_cal.X_test, win_cal.test_frames, model)
        else:
            stats = _calibrate_day_stats(win_cal.X_test, win_cal.test_frames, model)

        return stats, model, win_te

def grid_search(X_train, cov_types=('diag','full'), K_range=range(3,7), seeds=range(10)):
    """
    Performs grid search over HMM configurations and selects the model with the lowest BIC score.

    Parameters:
        X_train: list of np.ndarray
        cov_types: iterable of ('diag', 'full'); covariance structures to evaluate.
        K_range: iterable of int; number of hidden states to evaluate.
        seeds: iterable of int; random seeds used for model initialization.

    Returns:
        tuple: model, (cov, n_state, seed, BIC, log_likelihood); 
                Best fitted model and its hyperparameters:
    
    Raises:
        RuntimeError; every fit failed or was rejected.

    Notes:
        Models with non-finite BIC scores or singular emission covariance matrices are rejected.
    """
    best, n_err = None, 0
    for cov, n_state in product(cov_types, K_range):
        for seed in seeds:
            try:
                m = _fit_hmm(X_train, cov, n_state, seed)
                b, ll = bic(m, X_train, cov)
                if not np.isfinite(b): # model unusable
                    n_err += 1
                    continue
                _, _, _, covs = get_model_params(m)
                if np.any(np.linalg.eigvalsh(covs) < 1e-8): # Singular covariant matrix
                    n_err += 1
                    continue
                if best is None or b < best[4]:
                    best = (m, cov, n_state, seed, b, ll)
            except Exception:
                n_err += 1
    if best is None:
        raise RuntimeError("All fits degenerate: check features for near-constant columns")
    print(f"  GS: cov={best[1]} K={best[2]} seed={best[3]} BIC={best[4]:.0f} ({n_err} failed fits)")
    return best[0], best[1:]

def _fit_hmm(X_train, cov, n_state, seed):
    """
    Fits a Gaussian hidden Markov model to the training sequences.

    Each state has a multivariate Normal emission distribution.
    The model is initialized randomly.

    Parameters:
        X_train: list of np.ndarray.
        cov: ('diag', 'full'); covariance type of the emission distributions.
        n_state: int; number of states.
        seed: int; random seed used for model initialization.

    Returns:
        DenseHMM
    """
    model = DenseHMM(distributions=[Normal(covariance_type=cov) for _ in range(n_state)],
                     init="random", max_iter=200, random_state=np.random.RandomState(seed))
    model.fit(X_train)
    return model

def bic(model, X_train, cov):
    """
    Computes the BIC for a HMM:
        BIC = -2 * log_likelihood + p * log(n)

    with p the dof and n the total number of training bars.

    Parameters:
        model : DenseHMM
        X_train : list of np.ndarray
        cov : ('diag', 'full'); covariance type of the emission distributions.

    Returns:
        tuple (float, float); BIC score and total log-likelihood.

    Notes:
        The log-likelihood is summed over all training sequences, treating
        each sequence as an independent observation. The sample size is the 
        total number of observed time steps across all sequences.
        Lower BIC values indicate a better trade-off between model fit and model complexity.

    """
    ll, n = 0.0, 0
    for seq in X_train: # Calculates the ll and n as a sum over each date (for min data) or just normal (for day data).
        ll += model.log_probability(seq.reshape(1, -1, seq.shape[1]))
        n += seq.shape[0]
    K, _, means, _ = get_model_params(model)
    return float(-2*ll + count_params(K, means.shape[1], cov) * np.log(n)), float(ll)

# ----------- Vectorized backtest -----------
def entry_size(day_state, min_state, day_stats, min_stats, cfg, day_sizing=True, min_sizing=True):
    """
    Determines position size and stop distance for a new trade.

    Position sizing can use daily volatility targeting and intraday 
    stop-based risk targeting. 

    Daily volatility targeting:
        size_vol = target_ann_vol / (daily_vol * sqrt(252))

    Intraday risk targeting:
        stop_pct = stop_vol_mult * minute_vol * sqrt(h)
        size_risk = risk_per_trade / stop_pct

    Parameters:
        day_state: int; daily HMM state at entry.
        min_state: int; intraday HMM state at entry.
        day_stats: DayStats; daily calibration statistics.
        min_stats: MinStats; intraday calibration statistics.
        cfg: RiskConfig; position-sizing and risk parameters.
        day_sizing: bool; if daily volatility targeting is applied.
        min_sizing: bool; if intraday stop-based risk targeting is applied.

    Returns:
        tuple of float:
        position_size: float; position size as a fraction of the base position.
        stop_pct: float; stop distance as a fraction of entry price. NaN when
            intraday sizing is disabled.

    Notes:
        The intraday holding period h is estimated from calibration trades.
        using get_h(). 
        If both daily and intraday sizing are enabled, the final size is the 
        minimum of the two estimates, that satisfies both risk models.
    """
    size = 1.0
    stop_pct = np.nan

    # Daily volatility targeting
    if day_sizing:
        if not day_stats.valid(day_state):
            return 0.0, np.nan
        size_vol = (cfg.target_ann_vol / (day_stats.vol[day_state] * np.sqrt(252)))

    # Intraday stop distance and risk-based sizing
    if min_sizing:
        if not min_stats.valid(min_state):
            return 0.0, np.nan
        h = get_h(min_stats, min_state)
        stop_pct = (cfg.stop_vol_mult * min_stats.vol[min_state] * np.sqrt(h)) # sqrt of time
        size_risk = cfg.risk_per_trade / stop_pct # size risk based on stop distance and max intended loss
        size = min(size_vol, size_risk) if day_sizing else size_risk

    return float(np.clip(size, cfg.min_position, cfg.max_position)), stop_pct

def enforce_stops(pos, low, high, stop_px):
    """
    Sets positions to zero from the first detected stop hit onward.

    Each non-zero position run is checked against its stop
    level. Long positions are stopped when the observed low reaches
    or falls below the stop price. Short positions are stopped when
    the observed high reaches or exceeds the stop price.

    Parameters:
        pos: pd.Series; Position series, with positive values for long positions and
                negative values for short positions.
        low: pd.Series; observed lows corresponding to the position index.
        high: pd.Series; observed highs corresponding to the position index.
        stop_px: pd.Series; stop prices corresponding to the position index.

    Returns:
        pd.Series: copy of the position series with positions set to zero from
                    their first detected stop hit onward.

    Notes:
        This function truncates positions but does not simulate execution
        at the stop price.
    """
    pos = pos.copy()
    in_run = pos != 0
    run_id = (in_run & ~in_run.shift(fill_value=False)).cumsum()
    stop_hits = []
    for _, g in pos[in_run].groupby(run_id[in_run]):
        d = np.sign(pos.loc[g.index[0]])
        if d > 0:
            hit = g.index[low.loc[g.index]  <= stop_px.loc[g.index]]
        else:
            hit = g.index[high.loc[g.index] >= stop_px.loc[g.index]]
        if len(hit) > 0:
            stop_hits.append(hit[0])
            pos.loc[hit[0]:g.index[-1]] = 0.0
    if stop_hits:
        print(f"Stop hits at: {list(stop_hits)}")
    return pos

class BackTest:
    """
    Runs a walk-forward backtest of a MACD crossover strategy with
    optional daily regime filtering, volatility-based position sizing
    and intraday stop detection using two HMM layers:
    - Daily HMM: identifies daily market regimes and estimates daily
      volatility for regime filtering and position sizing.
    - Intraday HMM: estimates intraday volatility and typical trade
      duration for stop-based position sizing.

    The backtest proceeds through consecutive four-week test windows.
    HMMs are calibrated using historical data preceding each test window.

    Parameters:
        ticker: str
        m_period: int; intraday bar aggregation period in minutes.
        name: str; experiment name, used when saving trade logs.
        day_veto: bool; if daily HMM veto is applied.
        day_sizing: bool; if daily position sizing is applied.
        min_sizing: bool; if intraday position sizing is applied.
        early_stopping: bool; if early_stopping is used.
        d_start: datetime.date; start date of backtest iterations.
        d_final: datetime.date; end date of backtest iterations.

    Attributes
        cfg: RiskConfig; risk and position-sizing configuration.
        hmm_min: HMM; intraday HMM handler.
        hmm_day: HMM; daily HMM handler.
        df_min: pd.DataFrame; intraday market data and generated crossover signals.
        df_day: pd.DataFrame; daily market data.
        dates_avail: list; available trading dates in current backtest window.
        pos_all: pd.Series; position sizes accumulated across all test windows.
        trade_log_all: list; trade records accumulated across all test windows.
    """
    def __init__(self, ticker, m_period, name, day_veto=True, day_sizing=True, min_sizing=True, early_stopping=True, d_start=date(2025, 11, 3), d_final=date(2026, 11, 2),):
        # --- data, classes and other variables ---
        self.cfg = RiskConfig()
        self.ticker = ticker
        self.m_period = m_period
        self.name = name
        self.day_veto, self.day_sizing, self.min_sizing, self.early_stopping = day_veto, day_sizing, min_sizing, early_stopping
        self.hmm_min, self.hmm_day = HMM(ticker, 'minute', m_period), HMM(ticker, 'day', 1)
        self.df_min, self.df_day = _load_data(ticker, m_period)
        self.dates_avail = sorted(self.df_day['date'].unique())

        # --- Crossover signals ---
        self.df_min['co_pos'] = co_direction(self.df_min['close'])
        d = self.df_min['co_pos'].diff()

        self.df_min['co_buy'] = np.where(d == 1, 1.0, np.where(d == -1, 0.0, np.nan))

        self.eod = self.df_min['date'].ne(self.df_min['date'].shift(-1))

        # --- Dates ---
        self.d_start, self.d_final = d_start, d_final
        self.d_ends = [d_start + timedelta(weeks=4*i) for i in range(1, (d_final - d_start).days // 28 + 1)]

        # --- Accumulators ---
        self.pos_all = pd.Series(0.0, index=self.df_min.index) # Series object with all position sizes over the test window, date range will be masked later.
        self.trade_log_all = []

    def run(self):
        """
        Executes the complete walk-forward backtest.

        For each test window, the method:
        1. Obtains daily HMM states when daily filtering or sizing is enabled.
        2. Constructs crossover entry and exit signals.
        3. Obtains intraday HMM states when intraday sizing is enabled.
        4. Calculates position sizes and stop distances at trade entry.
        5. Applies optional early stopping.
        6. Stores positions and trade records.

        After all windows have been processed, strategy returns are
        calculated, transaction costs are deducted, and performance
        statistics are reported. The trade log is saved as a CSV file.

        Returns:
            tuple of pd.Series
                strat_ret: pd.Series; returns after transaction costs.
                pos_all: pd.Series; position sizes over the backtest period.
        """
        for d_end in self.d_ends:
            d_cate = d_end - timedelta(weeks=4)

            print(f"\n=== backtest window {d_cate} .. {d_end} ===")

            # ------- daily layer, needed for daily veto or daily sizing -------
            if self.day_veto or self.day_sizing:
                pred_state = self._daily_model(d_end, d_cate)

                if self.day_veto:
                    self.allow_co, _ = assign_states(self.day_stats)

                self.idx = self.df_min.index[self.df_min['date'].isin(pred_state)] # Index of valid trading dates in current window.
                self.ds_bar = self.df_min.loc[self.idx, 'date'].map(pred_state) # Series of min idx with predicted day-state mapped to it.

            else:
                days_te = [d for d in self.dates_avail if d_cate <= d < d_end] # trading dates in backtesting window

                self.idx = self.df_min.index[self.df_min['date'].isin(days_te)] # Index of trading minutes with dates in current window.
                self.ds_bar = pd.Series(1, index=self.idx, dtype=int) # Series with constant state = 1 of trading minutes.

            # ------- Construct co signal -------
            if self.day_veto:
                allowed = self.ds_bar.isin(self.allow_co)
                self._make_signal(allowed)
            else:
                self._make_signal()

            # ------- Dynamic min sizing -------
            if self.min_sizing:
                self._intraday_states(d_end)
            else:
                self.ms_te = pd.Series(1, index=self.idx, dtype=int) # Constant min states if dynamic sizing is off

            # ------- Position sizing and stop percentage -------
            entry = self.sig.eq(1) #True on entry, False on exit, Nan otherwise

            sizes = pd.Series(0.0, index=self.idx)
            stop_pct = pd.Series(np.nan, index=self.idx)

            for i in self.idx[entry]:
                sizes.loc[i], stop_pct.loc[i] = entry_size(
                    self.ds_bar.loc[i],
                    self.ms_te.loc[i],
                    self.day_stats if self.day_sizing else None,
                    self.min_stats if self.min_sizing else None,
                    self.cfg,
                    day_sizing=self.day_sizing, 
                    min_sizing=self.min_sizing,
                )

            pos = self.sig.ffill().fillna(0.0) * sizes.where(entry).ffill().fillna(0.0)

            # ------- Early stopping -------
            if self.early_stopping:
                entry_price = self.df_min.loc[self.idx, 'open_2min_shift']

                stop_level = pd.Series(np.nan, index=self.idx)
                stop_level.loc[entry] = (entry_price.loc[entry] * (1.0 - stop_pct.loc[entry]))
                stop_level = stop_level.ffill()

                pos = enforce_stops(pos, self.df_min.loc[self.idx, 'low_2min_shift'], self.df_min.loc[self.idx, 'high_2min_shift'], stop_level)

            self.pos_all.loc[self.idx] = pos

            # ------- Trade log -------
            # Count actual transitions from flat to invested and invested to flat.
            in_pos = pos.ne(0)
            entries = in_pos & ~in_pos.shift(fill_value=False) #could be equal to entry
            exits = ~in_pos & in_pos.shift(fill_value=False)

            entry_idx = list(self.idx[entries])
            exit_idx = list(self.idx[exits])

            loc = {i: k for k, i in enumerate(self.idx)}
            exit_locs = sorted(loc[i] for i in exit_idx)

            for i0 in entry_idx:
                later = [k for k in exit_locs if k > loc[i0]]
                i1 = self.idx[later[0]] if later else self.idx[-1]

                self.trade_log_all.append({
                    'window': str(d_cate),
                    'entry_time': str(self.df_min.loc[i0, 'ts_dt']),
                    'exit_time': str(self.df_min.loc[i1, 'ts_dt']),
                    'day_state': int(self.ds_bar.loc[i0]),
                    'minute_state': int(self.ms_te.loc[i0]),
                    'bars_held': int(loc[i1] - loc[i0]),
                })

        # ------- Returns -------
        ret = self.df_min['open_2min_shift'].shift(-1).pct_change().fillna(0.0) # 2-min shifted opens to account for computation time
        costs = (self.pos_all.diff().abs().fillna(0.0) * CostModel().cost_fraction())
        strat_ret = self.pos_all * ret - costs

        mask = self.df_min['date'].between(self.d_start, self.d_final)

        strat_ret = strat_ret.loc[mask]
        pos_all = self.pos_all.loc[mask]

        print(
            f"\nSharpe ({self.m_period}-min): {sharpe(strat_ret, 252*390/self.m_period):.2f} | "
            f"trades: {int((pos_all.diff().fillna(0) > 0).sum())}"
            f"\nTotal returns: {total_return(strat_ret)} | "
            f"max dd: {max_drawdown(strat_ret)}"
        )

        folder = f"trade_log/trade_log_{self.ticker}"
        os.makedirs(folder, exist_ok=True)
        pd.DataFrame(self.trade_log_all).to_csv(f"{folder}/{self.name}.csv", index=False)

        return strat_ret, pos_all

    def _daily_model(self, d_end, d_cate):
        """
        Obtains daily HMM states for the current backtest window.

        Parameters
            d_end: datetime.date; exclusive end date of the current backtest window.
            d_cate: datetime.date; start date of the current backtest window.

        Returns:
            dict: mapping from trading date to predicted daily HMM state.

        Notes:
            The state prediction uses:
                P(z[t+1] | x[1:t]) = P(z[t] | x[1:t]) @ A
            The most probable next state is selected using argmax.
        """
        prev_day = max(d for d in self.dates_avail if d < d_cate)
        self.day_stats, m_day, _ = self.hmm_day.fit(d_end, ca_weeks=12, te_weeks=4)

        win_day = self.hmm_day.pipe.window(d_cate - timedelta(weeks=12), prev_day, d_end)

        gamma_day, _ = _decode(m_day, win_day.X_test) 

        days_te = list(win_day.test_frames[0]['date'])
        assert len(days_te) == gamma_day[0].shape[0]

        A_day = _model_transition_matrix(m_day)

        pred_state = {d: int(np.argmax(gamma_day[0][t] @ A_day)) for t, d in enumerate(days_te[1:])}
        return pred_state

    def _make_signal(self, allowed=None):
        """
        Constructs sparse MACD crossover entry and exit events.

        Signal values are:
            1    : enter a long position
            0    : exit or remain flat
            NaN  : maintain the previous position

        Crossover signals are multiplied by an allowed-state mask. 
        Signals are also forced to zero at the final bar of each trading day.

        Parameters:
            allowed: pd.Series; boolean mask indicating dates/bars on which crossover signals
                are permitted.

        Notes:
            Multiplying the signal by the allowed mask converts disallowed
            entry signals into exit signals. It rejects new positions while 
            preserving open positions. 
        """
        sig = self.df_min.loc[self.idx, 'co_buy'].copy()

        if allowed is not None:
            sig = sig * allowed.astype(float)
        # Finish the day with an exit.
        sig.loc[self.eod.reindex(self.idx, fill_value=False)] = 0.0

        self.sig = sig # series with 1 for trade starts, 0 for trade ends and not allowed trades, Nan for holds.

    def _intraday_states(self, d_end):
        """
        Obtains intraday HMM states and calibration statistics.

        Fits or loads the intraday HMM, calibrates state-dependent
        volatility and trade-duration estimates, and computes filtered
        states over the current test window.

        Parameters:
            d_end: datetime.date; exclusive end date of the current backtest window.

        Raises:
            ValueError: if the intraday HMM states cannot be mapped to all required backtest indices.
        """
        self.min_stats, m_min, win_te = self.hmm_min.fit(d_end, ca_weeks=4, te_weeks=4)
        _, hard_min = _decode(m_min, win_te.X_test)

        idx_min = pd.concat([f[['ts_dt']] for f in win_te.test_frames]).index
        ms_con = pd.Series(np.concatenate(hard_min),index=idx_min) # concatenate hard_min to one continuous array over all days.
        if ms_con.isna().any():
            print("ms_con has nan")
        self.ms_te = ms_con.reindex(self.idx)

        if self.ms_te.isna().any():
            raise ValueError("Minute HMM states are missing for some backtest indices.")

# ------ Analysis ------
def sharpe(returns, bars_per_year):
    """Annualized Sharpe. bars_per_year: 252 for daily, 252*26 for 15-min bars."""
    sd = returns.std()
    return returns.mean() / sd * np.sqrt(bars_per_year) if sd > 0 else np.nan

def equity_curve(returns):
    return (1 + returns).cumprod()

def total_return(returns):
    return equity_curve(returns).iloc[-1] - 1

def max_drawdown(returns):
    equity = equity_curve(returns)
    high_water_mark = equity.cummax()
    drawdown = equity / high_water_mark - 1
    return drawdown.min()

# ------ Run ------
experiments = {
    'crossover': {
        'day_veto': False,
        'day_sizing': False,
        'min_sizing': False,
        'early_stopping': False,
    },
    'crossover_day_veto': {
        'day_veto': True,
        'day_sizing': False,
        'min_sizing': False,
        'early_stopping': False,
    },
    'crossover_intraday_sizing': {
        'day_veto': False,
        'day_sizing': False,
        'min_sizing': True,
        'early_stopping': True,
    },
    'crossover_intraday_sizing_no_early_stopping': {
        'day_veto': False,
        'day_sizing': False,
        'min_sizing': True,
        'early_stopping': False,
    },
    'full_model': {
        'day_veto': True,
        'day_sizing': True,
        'min_sizing': True,
        'early_stopping': True,
    },
        'full_model_no_early_stopping': {
        'day_veto': True,
        'day_sizing': True,
        'min_sizing': True,
        'early_stopping': False,
    },
}

# ------ Run solo ------
#if __name__ == "__main__":
#    for name, settings in experiments.items():
#        print(f"Starting backtest for {name}.")
#        bt = BackTest('AAPL', 15, name, **settings)
#        _, _ = bt.run()

# ------ Multiprocessing ------
def worker(ticker, m_period=15):
    for name, settings in experiments.items():
        print(f"Starting backtest for {name} using {ticker}-data.")

        folder = f"out/{ticker}_{m_period}_min"
        os.makedirs(folder, exist_ok=True)
        with open(f"{folder}/run_{name}.out", "w") as f:
            with contextlib.redirect_stdout(f):
                bt = BackTest(ticker, m_period, name, **settings)
                _, _ = bt.run()
        tag = f"{ticker}_{m_period}_min"
    return tag
if __name__ == "__main__":
    grid = ['AAPL', 'NVDA', 'TSLA', 'META', 'GOOGL', 'MSFT', 'BA']
    #results = {}
    with mp.Pool(processes=2) as pool:
        for tag in pool.imap_unordered(worker, grid):
            #results[tag] = result
            print(f"finished {tag}")