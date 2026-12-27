"""Three survival models with one shared method: survival(rows, days).

survival() returns P(NOT yet recovered after t days), one row per episode, one column per day.
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from lifelines import CoxPHFitter, KaplanMeierFitter, LogNormalFitter
from lifelines.utils import concordance_index
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler

import config
from src.features import FEATURES

COLS = list(FEATURES)


class KaplanMeierModel:
    """Baseline: gives every episode the same average recovery curve."""
    label = "Kaplan-Meier"

    def fit(self, df):
        self.km = KaplanMeierFitter().fit(df["duration_days"], df["recovered"])
        return self

    def survival(self, df, days):
        return np.tile(self.km.survival_function_at_times(days).to_numpy(), (len(df), 1))


class CoxModel:
    """Linear and explainable: gives a hazard ratio for each factor."""
    label = "Cox"

    def fit(self, df):
        self.scaler = StandardScaler().fit(df[COLS])
        table = self._scale(df)
        table["duration_days"] = df["duration_days"].to_numpy()
        table["recovered"] = df["recovered"].to_numpy()
        # The penalizer shrinks coefficients, which matters with few, correlated rows.
        self.cox = CoxPHFitter(penalizer=0.1).fit(table, "duration_days", "recovered")
        return self

    def _scale(self, df):
        return pd.DataFrame(self.scaler.transform(df[COLS]), columns=COLS)

    def survival(self, df, days):
        return self.cox.predict_survival_function(self._scale(df), times=days).to_numpy().T

    def hazard_ratios(self):
        s = self.cox.summary
        return pd.DataFrame({
            "factor": [FEATURES[c] for c in s.index],
            "hazard_ratio": s["exp(coef)"].to_numpy(),
            "low": s["exp(coef) lower 95%"].to_numpy(),
            "high": s["exp(coef) upper 95%"].to_numpy(),
        }).sort_values("hazard_ratio", ignore_index=True)


class XGBoostModel:
    """Boosted trees with the accelerated failure time (AFT) objective.

    AFT assumes log(time) = prediction + sigma * noise. We use normal noise.
    """
    label = "XGBoost"

    def fit(self, df):
        self.sigma = float(LogNormalFitter().fit(df["duration_days"], df["recovered"]).sigma_)
        data = xgb.DMatrix(df[COLS])
        days = df["duration_days"].to_numpy(dtype=float)
        data.set_float_info("label_lower_bound", days)
        # Censored rows: the true time is somewhere between `days` and infinity.
        data.set_float_info("label_upper_bound", np.where(df["recovered"] == 1, days, np.inf))
        params = {
            "objective": "survival:aft", "aft_loss_distribution": "normal",
            "aft_loss_distribution_scale": self.sigma, "max_depth": 2, "eta": 0.05,
            "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5,
            "lambda": 5, "seed": config.RANDOM_SEED,
            "base_score": float(np.median(days)),
        }
        self.booster = xgb.train(params, data, num_boost_round=100)
        return self

    def survival(self, df, days):
        log_time = np.log(self.booster.predict(xgb.DMatrix(df[COLS])))[:, None]
        days = np.maximum(np.asarray(days, dtype=float), 1e-9)
        return 1 - norm.cdf((np.log(days)[None, :] - log_time) / self.sigma)


MODELS = [KaplanMeierModel, CoxModel, XGBoostModel]


def time_split(df, split_date=config.SPLIT_DATE):
    """Train on earlier episodes, test on later ones.

    A training episode that ended after the split is cut off AT the split, because on
    that date nobody knew how it would end. Skipping this step is a common leakage bug.
    """
    split = pd.Timestamp(split_date)
    train = df[df["start_date"] < split].copy()
    test = df[df["start_date"] >= split].copy()
    unfinished = train["end_date"] > split
    train.loc[unfinished, "recovered"] = 0
    train.loc[unfinished, "duration_days"] = (split - train.loc[unfinished, "start_date"]).dt.days
    return train.reset_index(drop=True), test.reset_index(drop=True)


def brier_score(test, p_not_recovered, horizon):
    """Mean squared error of the probability at `horizon`. Lower is better.

    Episodes censored before the horizon have an unknown answer, so they get weight 0 and
    the known ones are weighted up to compensate (inverse probability of censoring).
    """
    t, e = test["duration_days"].to_numpy(), test["recovered"].to_numpy()
    censoring = KaplanMeierFitter().fit(t, 1 - e)
    g = lambda x: np.maximum(censoring.survival_function_at_times(x).to_numpy(), 0.05)
    done, waiting = (t <= horizon) & (e == 1), t > horizon
    # t - 1: just before the recovery day (durations are whole days)
    weights = done / g(np.maximum(t - 1, 0)) + waiting / g([horizon])[0]
    return float(np.mean(weights * (waiting - p_not_recovered) ** 2))


def _c_index(test, p_not_recovered):
    return concordance_index(test["duration_days"], p_not_recovered, test["recovered"])


def c_index_interval(test, p_not_recovered, n=300):
    """95% interval that resamples whole banks, since one bank's episodes are related."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    groups = list(test.groupby("ticker").indices.values())
    scores = []
    for _ in range(n):
        idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        try:
            scores.append(_c_index(test.iloc[idx], p_not_recovered[idx]))
        except ZeroDivisionError:      # no comparable pairs in this resample
            continue
    return np.percentile(scores, [2.5, 97.5]) if scores else (np.nan, np.nan)


def evaluate(df):
    train, test = time_split(df)
    if train["recovered"].sum() < 20 or test["recovered"].sum() < 10:
        raise SystemExit("Too few recovered episodes to train and test. Lower "
                         "DRAWDOWN_THRESHOLD or move SPLIT_DATE in config.py.")
    rows = []
    for Model in MODELS:
        p = Model().fit(train).survival(test, [365])[:, 0]
        low, high = c_index_interval(test, p)
        rows.append({"model": Model.label, "c_index": _c_index(test, p), "c_low": low,
                     "c_high": high, "brier_1y": brier_score(test, p, 365)})
    return pd.DataFrame(rows), train, test


def recovery_from_today(model, row, elapsed, days_ahead):
    """P(recovers within the next d days | has not recovered in the `elapsed` days so far)."""
    days_ahead = np.asarray(days_ahead)
    s = model.survival(row, np.concatenate([[elapsed], elapsed + days_ahead]))[0]
    return 1 - s[1:] / max(s[0], 1e-9)
