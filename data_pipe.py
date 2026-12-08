"""
Computes features used for:
    -- Analysis/Data/plt_features.ipynb
    -- Analysis/gs_analysis.py
    -- Backtest/backtest.py

Contains the DataPipeline class, responsible for: computing features before test window is known, and the WindowData class which normalizes, winsorizes and tod normalizes based on train set.
"""
import numpy as np
import pandas as pd
import duckdb
import matplotlib
matplotlib.use("Agg")
from datetime import datetime, time, date
from pathlib import Path
from dataclasses import dataclass

BASE_SSD = Path(__file__).resolve().parents[2] # /ssd
END_DATE = datetime(2026, 11, 11).date()

class NormalScaler:
    """
    Standardizes features using statistics fitted on the training data.

    The scaler is fitted once on the training set and then applied to both
    training and test data. This prevents information from the test set
    influencing the normalization parameters and preserves causality.
    """

    class Column:
        def __init__(self, mean, std):
            self.mean, self.std = mean, std

        def transform(self, x):
            """x unscaled -> scaled (works on scalars/arrays)."""
            return (x - self.mean) / self.std

        def inverse(self, x):
            """x scaled -> unscaled (works on scalars/arrays)."""
            return np.asarray(x) * self.std + self.mean

    def fit(self, df):
        self.columns = {c: self.Column(df[c].mean(), df[c].std()) for c in df.columns}
        return self

    def transform(self, df):
        out = df.copy()
        for c in df.columns:
            out[c] = self.columns[c].transform(df[c])
        return out

    def inverse(self, x, header):
        """Unscaled-unit conversion for linear features (e.g. unscale a state's mu)."""
        return self.columns[header].inverse(x)

    def var_scale(self, header):
        """Unscaled-unit conversion for a variance."""
        return self.columns[header].std ** 2


class DataPipeline:
    """
    Loads market data and computes features used for HMM training and analysis.

    Raw data is loaded from the ticker-specific DuckDB database. Features
    are computed before the train/test window is known. The window() method
    subsequently performs train-dependent normalization and returns the
    corresponding training and test sequences.

    Parameters:
        ticker: str.
        T_data: str; data frequency ('minute' or 'day').
        period: int; number of observations per aggregated bar.
        end_date: datetime.date; last date to include in the loaded dataset.
    """
    def __init__(self, ticker, T_data, period=1, end_date=END_DATE):
        self.ticker, self.T_data, self.period = ticker, T_data, period
        self.raw = self._load(end_date)

    def _load(self, end_date):
        """
        Load market data and compute the raw features used by the pipeline.

        Data is sorted chronologically, converted to New York time.

        For minute data, data is restricted to regular trading hours,
        columns are added with shifted execution-price and stop-detection features
        to account for the assumed execution delay. Bars are aggregated containing self.period 
        original one-minute bars per observation, and retaining only observations timestamped at 
        d_start + n * self.period minutes.

        Computes period returns, volume and volatility. Minute
        volatility uses the exponentially weighted Garman-Klass;
        daily volatility uses the exponentially weighted Yang-Zhang.

        Parameters:
            end_date: datetime.date; last date to include in the loaded dataset.

        Returns:
            pandas.DataFrame: chronologically ordered data with timestamps, market
            features and the additional day-/minute-dependent features.
        """
        # -- Load data from db --
        conn = duckdb.connect(database=f"{BASE_SSD}/Data/{self.ticker}/{self.ticker}_{self.T_data}.duckdb", read_only=True)
        df = conn.sql(f"SELECT * FROM {self.T_data}_data").df()
        conn.close()

        # -- sort, timezone, market hours --
        df = df.sort_values('timestamp').reset_index(drop=True)
        df['ts_dt'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True).dt.tz_convert('America/New_York')
        if self.T_data == 'minute':
            df = df[df['ts_dt'].dt.time.between(time(9, 30), time(15, 59))]
        df = df[df['ts_dt'].dt.date <= end_date]
        df['tod'] = df['ts_dt'].dt.time
        df['date'] = df['ts_dt'].dt.date

        # -- compute intra-period features
        if self.T_data == 'minute':
            df["open_2min_shift"] = df["open"].shift(-2) # Open and close trades ~1 min after getting trade signal to account for position sizing calculations. 

        # -- Compute intra-period features --
        p = self.period
        if self.T_data == 'minute':
            g = df.groupby('date', sort=False)

            df['open_2min_shift'] = g['open'].shift(-2) # Open and close trades ~1 min after getting trade signal to account for position sizing calculations. 
            last_idx = g.tail(1).index
            df.loc[last_idx, 'open_2min_shift'] = df.loc[last_idx, 'open'] # Set shifted open to last minute open at the EOD.

            high_values = g['high'].shift(-2)
            low_values = g['low'].shift(-2)

            # breaks down for p<=2, since for p<=2 the shifted values contain only data outside regular trading hours.
            df['high_2min_shift'] = (high_values.groupby(df['date']).rolling(p, min_periods=max(1,p-2)).max().reset_index(level=0, drop=True))
            df['low_2min_shift'] = (low_values.groupby(df['date']).rolling(p, min_periods=max(1,p-2)).min().reset_index(level=0, drop=True))

            if p != 1:
                df_period = df.copy()
                df_period['open'] = df_period['open'].shift(p-1)
                df_period['high'] = df_period['high'].rolling(p).max()
                df_period['low'] = df_period['low'].rolling(p).min()

                df[['open', 'high', 'low']] = df_period[['open', 'high', 'low']]

        df['1_period_volume'] = df['volume'].rolling(p).sum() # tod bucket normalization happens when training window is known.

        # -- remove intra period data --
        if self.T_data == 'minute':
            # -- downsample to period-aligned bars --
            df = df[df['timestamp'] % (p * 60000) == ((p-1) * 60000)].reset_index(drop=True) #day starts at min 0 first full period is completed at min p-1

        # -- Features --
        df['1_period_return'] = np.log(df['close'] / df['close'].shift(1))

        # -- vol + jump features (all causal i.e. backward-looking only) --
        lam = 0.94 if self.T_data == 'minute' else 0.94 # Needs some refinement
        if self.T_data == 'minute':
            # -- Garman–Klass Volitility --
            gk_var = (0.5*np.log(df['high']/df['low'])**2
                      - (2*np.log(2) - 1)*np.log(df['close']/df['open'])**2).clip(lower=0)
            df['vol_raw'] = np.sqrt(gk_var.ewm(alpha=1-lam, adjust=False).mean())

        else:  # daily bars
            # -- Yang–Zhang volitility--
            o, h, l, c = df['open'], df['high'], df['low'], df['close']
            overnight_var = np.log(o / c.shift(1))**2
            oc_var       = np.log(c / o)**2
            rs_var       = (np.log(h/o)*np.log(h/c) + np.log(l/o)*np.log(l/c)).clip(lower=0)
            n_eff = (1.0 + lam) / (1.0 - lam)
            k = 0.34 / (1.34 + (n_eff+1)/(n_eff-1))
            yz_var = (overnight_var + k*oc_var + (1-k)*rs_var).clip(lower=0)
            df['gap_share'] = (overnight_var / yz_var).clip(0, 1)    # raw, winsorized in window()
            df['vol_raw'] = np.sqrt(yz_var.ewm(alpha=1-lam, adjust=False).mean())

        keep = ['1_period_return', '1_period_volume', 'vol_raw']
        if self.T_data == 'minute':  keep += ['open_2min_shift', 'high_2min_shift', 'low_2min_shift'] # Used to open trades and compute early stopping.
        else:                        keep += ['gap_share']
        df = df.dropna(subset=keep).reset_index(drop=True)

        return df

    def _split_sequences(self, df):
        """
        Split a dataframe into independent sequences at timestamp gaps.

        A new sequence starts whenever consecutive timestamps differ by
        something other than the expected period length. Sequences shorter
        than two observations are discarded.

        Parameters:
            df: pandas.DataFrame; chronologically ordered dataframe.

        Returns:
            list[pandas.DataFrame]: individual contiguous sequences.
        """
        pos = df['timestamp'].to_numpy()
        breaks = np.where(np.diff(pos) != 60000 * self.period)[0] + 1
        bounds = [0, *breaks.tolist(), len(df)]
        return [df.iloc[a:b] for a, b in zip(bounds[:-1], bounds[1:]) if b - a >= 2]

    def _tod_bucket_normalize(self, df_tr, df_te, col):
        """
        Normalize a feature relative to its tod median.

        The normalization is performed causaly: the median of each tod bucket is calculated on the 
        train set and applied to both the train and test sets in log space:
            log(feature / training_median)
        This makes deviations symmetric and removes tod dependence.

        Parameters:
            df_tr: pandas.DataFrame; training dataframe.
            df_te: pandas.DataFrame; test dataframe.
            col: str; feature to normalize.

        Returns:
            tuple[pandas.Series, pandas.Series]: normalized training and test features.
        """
        tr, te = df_tr.copy(), df_te.copy()
        
        tod_med = tr.groupby('tod')[col].median()
        tr['tod_med_col'] = tr['tod'].map(tod_med)
        te['tod_med_col']  = te['tod'].map(tod_med)
        tr['rel_col'] = np.log(tr[col] / tr['tod_med_col'])
        te['rel_col']  = np.log(te[col]  / te['tod_med_col'])
        return tr['rel_col'], te['rel_col']

    def window(self, train_end, test_start, test_end, tod_norm=None):
        """
        Construct a training and test window with train-dependent causal preprocessing.

        Training and test periods are selected using half-open date intervals:
            training: date < train_end
            test:     test_start <= date < test_end

        Features are optionally normalized by time-of-day bucket, winsorized
        using training-set quantiles, and standardized using training-set
        statistics. The resulting scaler and winsorization thresholds are
        stored in the returned WindowData object.

        For minute data, observations are split into separate contiguous
        sequences (typically one per trading day). For daily data, each window
        is represented as a single sequence.

        Raw, unstandardized test returns are stored separately for
        performance analysis.

        Parameters:
            train_end: datetime.date; exclusive end date of the training period.
            test_start: datetime.date; inclusive start date of the test period.
            test_end: datetime.date; exclusive end date of the test period.
            tod_norm: list[str]; features to normalized relative to their tod medians.

        Returns:
            WindowData: training and test sequences, raw test returns, preprocessing
                parameters and the corresponding test dataframes.
        """
        d = self.raw['date']
        train = self.raw[d < train_end].copy()
        test  = self.raw[(d >= test_start) & (d < test_end)].copy()
        ret_raw = test[['1_period_return', 'timestamp', 'ts_dt']].copy()

        feats = ['1_period_return']

        train['vol'], test['vol'] = train['vol_raw'], test['vol_raw']
        if self.T_data == 'minute':
            feats += ['rel_volume']
            # -- Normalize train and test in tod bucket using train medians --
            train['rel_volume'], test['rel_volume'] = self._tod_bucket_normalize(train, test, '1_period_volume')
            if tod_norm is None:
                tod_norm = [] 
            for feat in ['vol']:
                if feat in tod_norm:
                    train[f"tod_{feat}"], test[f"tod_{feat}"] = self._tod_bucket_normalize(train, test, feat)
                    feats += [f"tod_{feat}"]
                else:
                    feats += [feat]
    
        else:
            feats += ['vol', 'gap_share']
    
        # -- winsorize on TRAIN quantiles, apply to BOTH --
        self.win_quantiles = {c: train[c].quantile([0.001, 0.999]) for c in feats}
        for c in feats:
            lo, hi = self.win_quantiles[c]
            train[c] = train[c].clip(lo, hi)
            test[c]  = test[c].clip(lo, hi)
    
        # -- z-score on train stats --
        scaler = NormalScaler().fit(train[feats])
        tr, te = scaler.transform(train[feats]), scaler.transform(test[feats])
        for col in ['ts_dt', 'timestamp', 'tod', 'date', 'vol_raw', 'close']:
            tr[col], te[col] = train[col], test[col]
    
        if self.T_data == 'minute':
            for col in ['open', 'high', 'low', 'open_2min_shift', 'high_2min_shift', 'low_2min_shift']:
                tr[col], te[col] = train[col], test[col]
            seqs_tr, seqs_te = self._split_sequences(tr), self._split_sequences(te)
            seqs_ret = self._split_sequences(ret_raw)
            X_train = [s[feats].to_numpy() for s in seqs_tr] # Used directly for HMM training\test
            X_test  = [s[feats].to_numpy() for s in seqs_te] # Used directly for HMM training\test
            ret_test = [s[['1_period_return']].to_numpy() for s in seqs_ret] # Raw non-normalized returns used for analysis
            test_frames = seqs_te # test df split by day
        else:
            X_train, X_test = [tr[feats].to_numpy()], [te[feats].to_numpy()] # Used directly for HMM training\test
            ret_test, test_frames = [ret_raw[['1_period_return']].to_numpy()], [te] # Raw non-normalized returns used for analysis; and test df.
    
        return WindowData(train_start=tr['date'].min(), train_end=train_end, test_start=test_start, test_end=test_end, 
                          scaler=scaler, win_quantiles=self.win_quantiles,
                          X_train=X_train, X_test=X_test,
                          ret_test=ret_test, test_frames=test_frames)

@dataclass
class WindowData:
    """
    Container for a processed training and test window.

    Stores the model-ready feature sequences, raw test returns, associated
    dataframes and the processing parameters used to construct the
    window. For minute data, sequences are split at gaps between trading
    periods.
    """
    train_start: date
    train_end: date
    test_start: date
    test_end: date
    scaler: NormalScaler
    win_quantiles: dict
    X_train: list[np.ndarray]
    X_test: list[np.ndarray]
    ret_test: list[np.ndarray]
    test_frames: list[pd.DataFrame]

    # -- unscaling helpers for model parameters --
    def unscale_return_mean(self, mean_z):
        return self.scaler.inverse(mean_z, '1_period_return')

    def unscale_return_var(self, var_z):
        return var_z * self.scaler.var_scale('1_period_return')