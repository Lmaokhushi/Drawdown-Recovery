import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from lifelines.utils import concordance_index

sys.path.insert(0, str(Path(__file__).parents[1]))
from src.data import simulate_demo
from src.episodes import find_episodes
from src.features import FEATURES, build_dataset
from src.models import (MODELS, KaplanMeierModel, brier_score, recovery_from_today, time_split)


def series(values):
    return pd.Series(values, index=pd.date_range("2020-01-01", periods=len(values)), dtype=float)


@pytest.fixture(scope="module")
def demo():
    prices, banks = simulate_demo(n_banks=8)
    return prices, banks, build_dataset(prices, banks)


def test_recovered_episode():
    ep = find_episodes(series([100, 90, 80, 70, 99, 100, 101])).iloc[0]
    assert ep["start_date"] == pd.Timestamp("2020-01-03")   # first close 20% down
    assert ep["end_date"] == pd.Timestamp("2020-01-06")     # back at 100, not at 99
    assert (ep["recovered"], ep["duration_days"], ep["lowest_price"]) == (1, 3, 70)


def test_open_episode_is_censored():
    ep = find_episodes(series([100, 75, 60, 90]))
    assert len(ep) == 1 and ep.loc[0, "recovered"] == 0 and ep.loc[0, "duration_days"] == 2


def test_small_fall_is_not_an_episode():
    assert find_episodes(series([100, 85, 100, 110])).empty


def test_features_do_not_use_the_future(demo):
    prices, banks, full = demo
    cutoff = pd.Timestamp("2015-06-30")
    past = build_dataset(prices[:cutoff], banks)
    both = full.merge(past, on=["ticker", "start_date"], suffixes=("", "_past"))
    assert len(both) == len(past) > 0
    for f in FEATURES:
        np.testing.assert_allclose(both[f], both[f + "_past"])


def test_split_hides_outcomes_after_the_split(demo):
    split = pd.Timestamp("2019-01-01")
    train, test = time_split(demo[2], split)
    end = train["start_date"] + pd.to_timedelta(train["duration_days"], unit="D")
    assert (end <= split).all() and (test["start_date"] >= split).all()


@pytest.mark.parametrize("Model", MODELS)
def test_survival_curves_are_valid(demo, Model):
    df = demo[2]
    s = Model().fit(df).survival(df, [30, 182, 365, 730])
    assert s.shape == (len(df), 4)
    assert ((s >= 0) & (s <= 1)).all() and (np.diff(s, axis=1) <= 1e-9).all()


def test_brier_without_censoring_is_plain_squared_error():
    df = pd.DataFrame({"duration_days": [100, 400], "recovered": [1, 1]})
    assert brier_score(df, np.array([0.2, 0.7]), 365) == pytest.approx((0.04 + 0.09) / 2)


def test_conditional_probability():
    df = pd.DataFrame({"duration_days": [10, 20, 30, 40], "recovered": 1})
    model = KaplanMeierModel().fit(df)
    # After 20 days two of four are left; one of those two recovers in the next 10.
    assert recovery_from_today(model, df.iloc[[0]], 20, [10])[0] == pytest.approx(0.5)


@pytest.mark.parametrize("Model", MODELS[1:])
def test_model_finds_a_planted_signal(Model):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(400, len(FEATURES))), columns=list(FEATURES))
    true_days = np.exp(5 + df["volatility_60d"] + rng.normal(0, 0.5, 400))
    df["recovered"] = (true_days < 500).astype(int)
    df["duration_days"] = np.ceil(np.minimum(true_days, 500))
    test = df[300:]
    p = Model().fit(df[:300]).survival(test, [150])[:, 0]
    assert concordance_index(test["duration_days"], p, test["recovered"]) > 0.7


def test_download_handles_missing_banks(monkeypatch):
    """Uses a fake Yahoo response in yfinance's (field, ticker) column layout."""
    import yfinance as yf
    from src.data import download_real
    dates = pd.bdate_range("2020-01-01", periods=5)
    columns = pd.MultiIndex.from_product([["Close", "Volume"], ["^NSEI", "SBIN.NS", "YESBANK.NS"]])
    fake = pd.DataFrame(100.0, index=dates, columns=columns)
    fake[("Close", "YESBANK.NS")] = np.nan
    monkeypatch.setattr(yf, "download", lambda *a, **k: fake)
    prices, banks = download_real()
    assert set(prices.columns) == {"MARKET", "SBIN.NS"}
    assert banks.to_dict("records") == [{"ticker": "SBIN.NS", "name": "State Bank of India", "is_psu": 1}]
