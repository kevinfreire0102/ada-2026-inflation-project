# Code written with the help of Claude (Anthropic), following the author's specifications; see the appendix of the paper.
"""Shared paths, settings and functions used by several notebooks."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit


def project_root() -> Path:
    """Return the repository root, whether run from code/ or from the root."""
    cwd = Path.cwd()
    return cwd.parent if cwd.name == "code" else cwd


ROOT = project_root()
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"

# Sample period (data vintage retrieved on 7 December 2026)
START = "2005-01-01"
END = "2026-10-31"

RANDOM_STATE = 42

PREDICTORS = ["infl", "brent_ret", "bdi_ret", "gpr_chg"]


# ---------------------------------------------------------------------------
# Raw data
# ---------------------------------------------------------------------------
def load_brent_monthly(agg="last"):
    """Daily Brent spot (FRED DCOILBRENTEU) -> monthly series.
    agg="last": end-of-month close; agg="mean": monthly average."""
    b = pd.read_csv(RAW / "brent.csv", parse_dates=["observation_date"], na_values=".")
    b = b.set_index("observation_date")["DCOILBRENTEU"].dropna()
    return b.resample("MS").agg(agg).rename("brent")


# ---------------------------------------------------------------------------
# Features and targets
# ---------------------------------------------------------------------------
def build_features(data, n_lags=3, windows=(6, 12), predictors=PREDICTORS):
    """For each predictor: values at t, t-1, ..., t-(n_lags-1) and trailing
    means over the last 6 and 12 months. Everything uses information up to t."""
    feats = {}
    for v in predictors:
        for k in range(n_lags):
            feats[f"{v}_lag{k}"] = data[v].shift(k)
        for w in windows:
            feats[f"{v}_ma{w}"] = data[v].rolling(w).mean()
    return pd.DataFrame(feats, index=data.index)


def build_target(infl, h):
    """Average monthly inflation over months t+1 ... t+h (in % per month)."""
    return infl.rolling(h).mean().shift(-h).rename(f"target_h{h}")


def naive_forecast(infl, h):
    """Benchmark: average inflation over the next h months equals the average
    over the last h months (random walk on the h-month average)."""
    return infl.rolling(h).mean()


def feature_columns(columns, exclude=()):
    """Feature names, optionally dropping every feature of some predictors."""
    return [c for c in columns if not any(c.startswith(e + "_") for e in exclude)]


# ---------------------------------------------------------------------------
# Tuning and walk-forward evaluation
# ---------------------------------------------------------------------------
def tune(pipe, grid, X, y, h, n_splits=5):
    """Grid search with time-ordered folds: each of the last n_splits years of
    the training window is used once as a validation year, the model being fit
    on all earlier months. gap = h - 1 so that no training target overlaps a
    validation target (targets span h months)."""
    if not grid:
        return clone(pipe).fit(X, y), {}
    cv = TimeSeriesSplit(n_splits=n_splits, test_size=12, gap=h - 1)
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
    gs.fit(X, y)
    return gs.best_estimator_, gs.best_params_


def walk_forward(pipe, X, y, h, test_start, return_std=False, window=None):
    """Expanding window, refitted once a year. For a forecast made in year Y,
    the model is trained on every month t whose target (t+1 ... t+h) was fully
    observed by December of year Y-1.
    return_std=True (Gaussian process only): also return the predictive std.
    window=None: expanding window; window=k: only the last k months (rolling)."""
    test_idx = y.index[y.index >= test_start]
    preds = pd.Series(np.nan, index=test_idx, dtype=float)
    stds = pd.Series(np.nan, index=test_idx, dtype=float)
    for year in sorted(set(test_idx.year)):
        origin = pd.Timestamp(f"{year - 1}-12-01")
        train = y.index <= origin - pd.DateOffset(months=h)
        if window is not None:
            train &= y.index > origin - pd.DateOffset(months=h + window)
        test = test_idx[test_idx.year == year]
        model = clone(pipe).fit(X.loc[train], y.loc[train])
        if return_std:
            mu, sd = model.predict(X.loc[test], return_std=True)
            preds.loc[test], stds.loc[test] = mu, sd
        else:
            preds.loc[test] = model.predict(X.loc[test])
    return (preds, stds) if return_std else preds


def metrics(y_true, y_pred):
    err = y_true - y_pred
    return {"MAE": err.abs().mean(), "RMSE": np.sqrt((err ** 2).mean())}


def diebold_mariano(e1, e2, h):
    """Diebold-Mariano test of equal squared-error loss, with the
    Harvey-Leybourne-Newbold (1997) small-sample correction.
    e1, e2: forecast errors of models 1 and 2 on the same dates.
    Returns (DM statistic, two-sided p-value). DM < 0: model 1 more accurate.
    Long-run variance: Newey-West style with h-1 lags (forecasts overlap)."""
    from scipy import stats
    d = np.asarray(e1) ** 2 - np.asarray(e2) ** 2
    n = len(d)
    d_bar = d.mean()
    gamma = [np.mean((d[k:] - d_bar) * (d[:n - k] - d_bar)) for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        var = gamma[0] / n
    dm = d_bar / np.sqrt(var)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * hln
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return stat, p


# ---------------------------------------------------------------------------
# Model specifications (used in 03_model, 05_uncertainty and 08_robustness)
# ---------------------------------------------------------------------------
def get_models():
    """Pipelines and hyperparameter grids. Grids for k-NN and MLP were extended
    after the first run because the selected values were at the upper bound;
    Ridge was added because OLS with 20 features overfits."""
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel

    return {
        "Linear regression": (
            Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
            {},
        ),
        "Ridge": (
            Pipeline([("scaler", StandardScaler()), ("model", Ridge())]),
            {"model__alpha": [0.1, 1, 10, 30, 100, 300, 1000, 3000]},
        ),
        "k-NN": (
            Pipeline([("scaler", StandardScaler()), ("model", KNeighborsRegressor())]),
            {"model__n_neighbors": [5, 10, 15, 20, 25, 30, 40, 50],
             "model__weights": ["uniform", "distance"]},
        ),
        "MLP": (
            Pipeline([("scaler", StandardScaler()),
                      ("model", MLPRegressor(solver="lbfgs", max_iter=2000,
                                             random_state=RANDOM_STATE))]),
            {"model__hidden_layer_sizes": [(8,), (16,), (32,), (16, 8)],
             "model__alpha": [1e-3, 1e-2, 1e-1, 1.0, 3.0, 10.0]},
        ),
        # Kernel hyperparameters estimated by maximising the marginal likelihood
        "Gaussian process": (
            Pipeline([("scaler", StandardScaler()),
                      ("model", GaussianProcessRegressor(
                          kernel=ConstantKernel(1.0, (1e-3, 1e2))
                                 * RBF(length_scale=5.0, length_scale_bounds=(1e-1, 1e3))
                                 + WhiteKernel(noise_level=1.0, noise_level_bounds=(1e-5, 1e1)),
                          normalize_y=True, n_restarts_optimizer=3,
                          random_state=RANDOM_STATE))]),
            {},
        ),
    }