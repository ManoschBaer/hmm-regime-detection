# HMM_WF.py
"""
Walk-forward evaluation + diagnostics.

Classes:  NormalScaler   -- fit on train, transform train/test on the same
                           footing, inverse-transform to unscale model params
          DataPipeline   -- loads raw data, computes features
          WindowData     -- one walk-forward window: winsorized + scaled data, sequences,
          Diagnostics    -- fitted model + metrics
          WalkForward    -- driver: windows, refits, storage, summary
Functions: pure math (BIC, KL, ...) --
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime, timedelta
from itertools import product
import pickle 
import torch
import os

from pomegranate.distributions.normal import Normal
from pomegranate.hmm.dense_hmm import DenseHMM

Base = Path.cwd().parent #HMM
END_DATE = datetime(2026, 10, 25).date()

import sys
sys.path.append(f"{Base}")

from data_pipe import DataPipeline

# ------- Helper functions for fitting and analysis -------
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

def _gs_debug(X_train):
    """
    Prints total number of train bars, number of non-finite bars per column, and std + value ranges
    for each feature.

    Parameters:
        X_train : list of np.ndarray
    """
    A = np.concatenate(X_train, axis=0)
    print("train bars:", A.shape)
    print("non-finite per col:", (~np.isfinite(A)).sum(axis=0))
    print("std per col:      ", A.std(axis=0))
    print("min/max per col:  ", A.min(axis=0), A.max(axis=0))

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

# ----- Analysis of the fit -----
class Diagnostics:
    """
    Computes out-of-sample diagnostics for a fitted HMM.

    Evaluates state characteristics, posterior probabilities, temporal
    persistence, and the relationship between inferred states and
    subsequent market behaviour.

    Parameters:
        model: DenseHMM.
        window: WindowData; data container holding the test sequences, test frames, and
                corresponding returns.
        is_minute: bool describing whether the model operates on intraday (minute) data.
                    Influences how state occupancy is aggregated over time.
    Notes:
        Posterior probabilities and states are evaluated on the
        test sequences. The test data should be unwinsorized in order to preserve
        the original market observations.
    """
    def __init__(self, model, window, is_minute):
        self.model, self.win = model, window
        self.K, self.A, self.means, self.covs = get_model_params(model)
        self.gamma = [_as_np(model.predict_proba([X]))[0] for X in window.X_test]   # (n_seq, T, K)
        self.vit   = [_as_np(model.predict([X]))[0] for X in window.X_test] #(n_seq, T)
        self.hard  = [g.argmax(axis=-1) for g in self.gamma] 
        self.is_minute = is_minute

    # ---- Forward vol ----
    def forward_vol(self, H_list):
        """
        Measures realized forward volatility over future horizons, with length h,
        dependent on the current observed state at t:
            fwd_vol = std(r[t+1 : t+H+1])

        Parameters:
            H_list: iterable of int; forward horizons in bars.

        Returns:
            df: DataFrame; columns: H, state, and fwd_vol.
            table: dict; statistics: mean, standard deviation, and sample grouped by horizon and state.

        Notes:
            The final H observations of each sequence are excluded for
            horizon H because their forward window is shorter than H.
        """
        recs = []
        for g, ret in zip(self.gamma, self.win.ret_test):
            T = len(ret)
            hard = g.argmax(axis=-1)
            for t in range(T):
                for H in H_list:
                    if t + H <= T - 1:
                        recs.append((H, int(hard[t]), np.std(ret[t+1:t+1+H], ddof=1))) # Calculates forward vol and assigns it to the state at h_i=0 where i is in range(H)
        df = pd.DataFrame(recs, columns=['H', 'state', 'fwd_vol'])
        table = {}
        for H in H_list:
            d = df[df['H'] == H]
            if len(d) == 0:
                table[H] = pd.DataFrame()
                continue
            grp = d.groupby('state')['fwd_vol']
            table[H] = pd.DataFrame({'mean': grp.mean(), 'std': grp.std(), 'n': grp.size()})
        return df, table

    # ---- occupancy by time ----
    def occupancy_by_time(self):
        """
        Computes posterior state occupancy over the test window.

        Intraday models:
            Averages posterior probabilities across days for each
            time-of-day bucket and computes their tod std.

        Daily models:
            Returns the plain posterior probabilities for each individual date.

        Returns:
            occ : DataFrame with mean posterior occupancy per state.
            occ_std : DataFrame with tod std of posterior occupancy per state; empty for daily models.
        """
        frames = [f[['ts_dt']].assign(**{f'p_{s}': g[:, s] for s in range(self.K)})
                  for f, g in zip(self.win.test_frames, self.gamma)]
        df = pd.concat(frames, ignore_index=True)
        cols = [f'p_{s}' for s in range(self.K)]
    
        if self.is_minute:
            df['tod'] = df['ts_dt'].dt.time
            occ     = df.groupby('tod')[cols].mean()          # E[P(state) | tod]
            occ_std = df.groupby('tod')[cols].std()           # across days in the window
            idx = [t.strftime('%H:%M') for t in occ.index]
            occ.index, occ_std.index = idx, idx
        else:
            occ = df.set_index('ts_dt')[cols].sort_index()    # per-date posteriors
            occ.index = occ.index.date
            occ_std = occ.copy() * 0                          # no cross-day aggregation at day level
        return occ, occ_std

    # ---- kl matrix ---- 
    def kl_matrix(self):
        """
        Computes pairwise symmetric KL divergences.

        For states i and j:
            D_sym(i,j) = 0.5 * (KL(i||j) + KL(j||i))

        Also returns a stationary-occupancy-weighted divergence matrix:
            D_weighted(i,j) = pi_i * pi_j * D_sym(i,j)

        where pi is the stationary distribution implied by the
        transition matrix.

        Returns:
            M: ndarray, shape (K, K); pairwise symmetric KL divergence matrix.
            M_weighted : ndarray, shape (K, K); divergence matrix weighted by stationary state occupancy.
            pi : ndarray, shape (K,); stationary state probabilities.
        """
        def kl(i, j):
            dmu = self.means[i] - self.means[j]
            dd = len(dmu)
            return 0.5 * (np.trace(np.linalg.solve(self.covs[i], self.covs[j]))
                          + dmu @ np.linalg.solve(self.covs[i], dmu)
                          - dd + np.linalg.slogdet(self.covs[i])[1]
                          - np.linalg.slogdet(self.covs[j])[1])
        M = np.zeros((self.K, self.K))
        for i, j in product(range(self.K), repeat=2):
            if i != j:
                M[i, j] = 0.5 * (kl(i, j) + kl(j, i))
        w, v = np.linalg.eig(self.A.T)
        pi = np.real(v[:, np.argmin(np.abs(w - 1))]); pi /= pi.sum()
        return M, M * np.outer(pi, pi), pi          # forward weighting: pi_i * pi_j

    # ---- Confidence of states ---- #
    def posterior_confidence(self):
        """
        Computes metrics on the certainty of the posterior state assignments.

        Confidence is defined as the maximum posterior probability:
            confidence_t = max_k P(z_t = k | X)

        Entropy is defined as:
            entropy_t = -sum_k gamma_tk * log(gamma_tk)

        Returns:
            df: DataFrame; mean and std of confidence and entropy grouped by the most probable state.
            mean_conf: float; average maximum posterior probability.
            mean_entropy: float; average posterior entropy.

        Notes:
            High confidence and low entropy indicate assignment certainty.
        """
        conf = np.concatenate([g.max(axis=-1) for g in self.gamma])
        conf_index = np.concatenate([g.argmax(axis=-1) for g in self.gamma])

        G = [np.clip(g, 1e-12, 1) for g in self.gamma]
        ent = np.concatenate([-(G[i] * np.log(G[i])).sum(axis=-1)
                              for i in range(len(G))]) # Entropy

        df = pd.DataFrame({'confidence': conf, 'state': conf_index, 'entropy': ent})

        st_res = {
            f'{stat} {col}': df.groupby('state')[col].agg(stat)
            for col in ['confidence', 'entropy']
            for stat in ['mean', 'std']
        }

        return pd.DataFrame(st_res), conf.mean(), ent.mean()

    def run_lengths(self):
        """
        Compares state persistence with the theoretical persistence
        implied by the transition matrix. Run lengths are calculated 
        from the decoded state sequences. 
        The theoretical expected duration of state s is:
            E[D_s] = 1 / (1 - A[s,s])

        Returns:
            DataFrame:
                Number of observed runs, median and mean run length,
                90th percentile run length, and theoretical expected
                duration for each state.

        Notes:
            Run lengths are measured in bars. Runs do not continue across sequence boundaries.
        """
        """Checks if viterbi run lengths compare to state matrix predictions.""" 
        runs = {s: [] for s in range(self.K)}
        for v in self.vit:
            change = np.where(np.diff(v) != 0)[0]
            starts = np.concatenate([[0], change + 1])
            ends   = np.concatenate([change, [len(v) - 1]])
            for a, b in zip(starts, ends):
                runs[int(v[a])].append(b - a + 1)
        rows = []
        for s in range(self.K):
            L = np.array(runs[s]) if runs[s] else np.array([np.nan])
            rows.append({'state': s, 'n_runs': 0 if np.isnan(L).any() else len(L),
                         'median_run': np.nanmedian(L), 'mean_run': np.nanmean(L),
                         'p90_run': np.nanpercentile(L, 90),
                         'theory_D': 1.0 / max(1.0 - self.A[s, s], 1e-12)})
        return pd.DataFrame(rows)

    def forward_label_checks(self, H):
        """
        Compares the emission characteristics of each state with
        realized returns and volatility over the following H bars.

        The state mean and standard deviation are obtained from the
        fitted Gaussian emission distributions.

        Forward returns and volatility are calculated from the
        subsequent H observations and grouped by the most probable
        state at the current observation.

        Returns:
            DataFrame; State emission mean and volatility, forward return and volatility, and number of evaluated observations.

        Notes: 
            Emission statistics describe current observations, whereas
            forward statistics describe future observations. They
            should therefore not be interpreted as equivalent.
        """
        mu  = self.win.unscale_return_mean(self.means[:, 0]) # Unscaled mean
        sig = np.sqrt(self.win.unscale_return_var(self.covs[:, 0, 0])) # Unscaled std of mean
        rows = {s: {'fr': [], 'fv': []} for s in range(self.K)}
        for g, ret in zip(self.gamma, self.win.ret_test):
            T = len(ret)
            hard = g.argmax(axis=-1)
            for t in range(T - H):
                w = ret[t+1:t+1+H]
                rows[int(hard[t])]['fr'].append(np.mean(w))
                rows[int(hard[t])]['fv'].append(np.std(w))
        out = [{'state': s, 'sigma': sig[s], 'mu': mu[s],
                'fwd_ret': np.mean(rows[s]['fr']), 'fwd_vol': np.mean(rows[s]['fv']),
                'n_bars': len(rows[s]['fr'])} for s in range(self.K)]
        return pd.DataFrame(out).sort_values('sigma').reset_index(drop=True)

    def ll_oos_per_bar(self):
        """
        Calculates the average out-of-sample log-likelihood across all test sequences.

        Returns:
            float: total log-likelihood divided by the total number of test sequences.
        """
        n = sum(x.shape[0] for x in self.win.X_test)
        ll = sum(self.model.log_probability(x.reshape(1, -1, x.shape[1]))
                 for x in self.win.X_test)
        return float(ll) / n

    def stability_vs_model(self, prev_model):
        """
        Measures posterior-state stability between two consecutive walk-forward models.

        Both models are evaluated on the current test window. States
        are matched by sorting their emission standard deviations
        before comparing posterior probabilities.

        Returns:
            float: Pearson correlation between the aligned posterior probabilities of both models. 
                    Returns NaN if the number of states differs.

        Notes:
            States are not guaranteed to match between different models.
        """
        prev = Diagnostics(prev_model, self.win, is_minute=self.is_minute)
        if prev.K != self.K:
            return np.nan                     # K changed between windows: not comparable
        o_prev = np.argsort(np.sqrt(prev.covs[:, 0, 0]))
        o_curr = np.argsort(np.sqrt(self.covs[:, 0, 0]))
        a = np.concatenate([g[:, o_prev] for g in prev.gamma]).ravel()
        b = np.concatenate([g[:, o_curr] for g in self.gamma]).ravel()
        return float(np.corrcoef(a, b)[0, 1])

    # ---- plots ----
    def plot_fwd_vol(self, df_fv, H_list, outdir):
        """Plots mean realized forward volatility by state and horizon.

        Error bars indicate one std across observations.
        Saves the figure as fwd_vol.png.
        """
        Hs = [H for H in H_list if (df_fv['H'] == H).any()]     # only H with data
        if not Hs:
            return
    
        for s in sorted(df_fv['state'].unique()):
            d = df_fv[df_fv['state'] == s]
            m  = d.groupby('H')['fwd_vol'].mean().reindex(Hs)
            sd = d.groupby('H')['fwd_vol'].std().reindex(Hs)
            plt.errorbar(Hs, m, yerr=sd, marker='o', capsize=3, label=f"state {s}")

        plt.xlabel("H (bars)"); plt.ylabel("mean fwd vol ($\pm$std)")
        plt.title("Forward vol per state vs horizon")
        plt.legend(); plt.grid(alpha=0.3)

        plt.tight_layout(); plt.savefig(f"{outdir}/fwd_vol.png", dpi=130); plt.close()

    def plot_occupancy(self, occ, occ_std, outdir):
        """Plots posterior state occupancy over time.

        Intraday models show mean occupancy and cross-day standard
        deviation by tod. Daily models show plain posterior probabilities per date.

        Saves the figure as occupancy_time.png.
        """
        fig, ax = plt.subplots(figsize=(10, 4))
        for c in occ.columns:
            ax.plot(occ.index, occ[c], marker='.', label=c.replace('p_', 'state '))
        ax.set_ylabel("posterior probability")
        ax.set_xlabel("time of day" if self.is_minute else "date")
        ax.set_title("Soft state occupancy")
        ax.legend(); ax.grid(alpha=0.3)
        if self.is_minute:
            n, step = len(occ.index), max(1, len(occ.index) // 10)
            ax.set_xticks(range(0, n, step))
            ax.set_xticklabels(occ.index[::step], rotation=45)
        else:
            plt.xticks(rotation=45)
        fig.tight_layout(); fig.savefig(f"{outdir}/occupancy_time.png", dpi=130); plt.close(fig)

class WalkForward:
    """
    Performs out-of-sample evaluation of an HMM.

    The dataset is divided into training and test windows.
    A model is fitted on historical observations and evaluated on the
    test window. The process is repeated until the dataset is exhausted.

    For each test window, the class computes and saves diagnostics
    describing model likelihood, state occupancy, emission separation,
    posterior confidence, state persistence, and forward market behaviour.

    Parameters:
        ticker: str.
        T_data: str; data frequency ('minute' or 'day').
        period: int; number of observations per aggregated bar.
        train_weeks: int; Historical training-window length in weeks.
        tod_norm: iterable of str; features to normalize by tod buckets, used for testing.
        out_root: Path; root directory for diagnostic outputs.

    Notes:
        Models are loaded from disk when available. Otherwise, a grid search
        is performed using the current training window. Every iteration, the length of the training
        window is increased to accumulate the previous test window.
    """
    def __init__(self, ticker, T_data, period=1, train_weeks=52,
                 tod_norm=(), out_root=Path("HMM_results")):
        self.ticker, self.T_data, self.period = ticker, T_data, period
        self.train_weeks = train_weeks
        self.H_list = [6, 12, 24, 78] if T_data == 'minute' else [1, 5, 10]
        self.H_label = self.H_list[len(self.H_list) // 2]
        self.pipe = DataPipeline(ticker, T_data, period)
        self.tod_norm = list(tod_norm)
        self.outdir = out_root / f"{ticker}__{period}_{T_data}_tod-{'-'.join(self.tod_norm) or 'none'}"
        self.outdir.mkdir(parents=True, exist_ok=True)

    def run(self):
        """
        Executes the walk-forward evaluation for all possible test windows.

        For each window:
            1. Construct training and test datasets.
            2. Load an existing model or perform a grid search.
            3. Evaluate the model on the test sequences.
            4. Compute and save diagnostic tables and plots.

        The final summary.csv contains diagnostics for all completed test windows.
        """
        # ---- Variables and accumulators ----
        d = self.pipe.raw['ts_dt'].dt.date
        test_weeks = 4 if self.T_data == 'minute' else 12
        summary, prev_model, hp = [], None, None
        i = 0
        test_start = d.min() + timedelta(weeks=self.train_weeks)

        # ---- Walk-forward iterations ----
        while test_start < d.max():
            test_end = min(test_start + timedelta(weeks=test_weeks), d.max())
            n_test = int(((d >= test_start) & (d < test_end)).sum())
            if n_test < max(self.H_list):      # can't even compute the longest horizon
                print(f"window {i}: only {n_test} test bars, skipping")
                test_start = test_end
                i += 1
                continue
            outdir = self.outdir / f"window_{i:02d}_{test_start}_{test_end}"
            outdir.mkdir(exist_ok=True)
            print(f"\n=== window {i}: train < {test_start}, test {test_start}..{test_end} ===")

            win = self.pipe.window(test_start, test_start, test_end, tod_norm=self.tod_norm)
        
            hmm_loc = rf"HMM_models/{self.ticker}/{self.period}-{self.T_data}/{d.min()}_{test_start}_tod-{'-'.join(self.tod_norm) or 'none'}"
            try:  # Default loading using torch
                model = torch.load(rf"{hmm_loc}.pt", weights_only=False)
                with open(f"{hmm_loc}_hp.pkl", 'rb') as f:
                    hp = pickle.load(f)
                print(f"Loaded existing model from: {hmm_loc}.pt")

            except (RuntimeError, pickle.UnpicklingError, EOFError, FileNotFoundError) as e:
                print(".pt file not found. Trying .pkl backup." if isinstance(e, FileNotFoundError) 
                      else f".pt file corrupted or incompatible: {e}. Trying .pkl backup.")

                try:  # Backup loading using pickle
                    with open(rf"{hmm_loc}.pkl", 'rb') as f:
                        print("loading HMM from pickle")
                        model = pickle.load(f)
                    with open(f"{hmm_loc}_hp.pkl", 'rb') as f:
                        print("loading hyperparameters from pickle")
                        hp = pickle.load(f)
                    print(f"Loaded existing model from: {hmm_loc}.pkl")

                except (pickle.UnpicklingError, EOFError, AttributeError, FileNotFoundError) as e:
                    print(f".pkl file not found." if isinstance(e, FileNotFoundError)
                          else f".pkl file corrupted or incompatible: {e}")

                    print("Starting grid search.")
                    _gs_debug(win.X_train)
                    model, hp = grid_search(win.X_train) # model, (cov, K, seed, BIC, ll)

                    os.makedirs(os.path.dirname(hmm_loc), exist_ok=True)

                    with open(rf"{hmm_loc}.pkl", 'wb') as f:
                        pickle.dump(model, f)

                    torch.save(model, rf"{hmm_loc}.pt")

                    with open(f"{hmm_loc}_hp.pkl", 'wb') as f:
                        pickle.dump(hp[1:], f)

                    print(f"Saved model in both .pkl and .pt formats to: {hmm_loc}.")

            # --- Diagnostics ---
            diag = Diagnostics(model, win, is_minute=(self.T_data == 'minute'))

            df_fv, table = diag.forward_vol(self.H_list)
            occ, occ_std = diag.occupancy_by_time()
            M, M_w, pi = diag.kl_matrix()

            df_conf, conf, ent = diag.posterior_confidence()
            runs = diag.run_lengths()
            labels = diag.forward_label_checks(self.H_label)
            ll = diag.ll_oos_per_bar()
            stab = np.nan if prev_model is None else diag.stability_vs_model(prev_model)

            # -- Save and Plot diagnostics -- 
            pd.concat({f"H={H}": table[H] for H in self.H_list}).to_csv(outdir / "fwd_vol_table.csv", sep=';')
            kl_cols = [f's{j}' for j in range(len(model.distributions))]
            pd.DataFrame(M_w, index=kl_cols, columns=kl_cols).round(1).to_csv(outdir / "kl_matrix.csv", sep=';')
            pd.DataFrame({'pi': pi}).to_csv(outdir / "stationary_occupancy.csv", sep=';')
            occ.to_csv(outdir / "occupancy_time.csv", sep=';')
            occ_std.to_csv(outdir / "occupancy_time_std.csv", sep=';')
            df_conf.to_csv(outdir / "confidence.csv", sep=';')
            runs.to_csv(outdir / "run_lengths.csv", index=False, sep=';')
            labels.to_csv(outdir / "forward_labels.csv", index=False, sep=';')
            diag.plot_fwd_vol(df_fv, self.H_list, outdir)     # pass the records df, not the table dict
            diag.plot_occupancy(occ, occ_std, outdir)

            print(f"OOS LL/bar: {ll:.3f} | conf {conf:.2f} | ent {ent:.2f} (lnK {np.log(diag.K):.2f})"
                  f" | stability {stab if stab == stab else '—'}")
            print(labels.to_string(index=False))

            summary.append({'window': i, 'test_start': str(test_start),
                            'test_end': str(test_end), 'cov': hp[1], 'K': hp[2],
                            'seed': hp[3], 'll_oos_per_bar': ll,
                            'mean_conf': conf, 'mean_entropy': ent,
                            'stability_corr': stab,
                            'n_test_bars': sum(x.shape[0] for x in win.X_test)})
            pd.DataFrame(summary).to_csv(self.outdir / "summary.csv", index=False, sep=';')
            prev_model, test_start, i = model, test_end, i + 1 
        print(f"\nDone: {i} windows -> {self.outdir}")

if __name__ == "__main__":
    for tn in [[], ['vol']]:
        WalkForward('AAPL', 'minute', period=15, tod_norm=tn).run()
        WalkForward('AAPL', 'minute', period=5, tod_norm=tn).run()
        WalkForward('AAPL', 'day', period=1, tod_norm=tn).run()