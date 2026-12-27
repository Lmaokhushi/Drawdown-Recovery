"""Describe each episode using ONLY what was known at the close of its start day.

Using anything later (for example how low the price eventually went) would be data leakage.
"""
import numpy as np
import pandas as pd

from src.episodes import find_episodes

FEATURES = {
    "depth": "Size of the fall at the start",
    "days_since_peak": "Days taken to fall from the peak",
    "return_1m": "Return over the previous month",
    "volatility_60d": "Stock volatility (60 days)",
    "distance_200dma": "Distance from 200-day average",
    "market_drawdown": "Nifty 50 drawdown",
    "market_volatility_60d": "Nifty 50 volatility (60 days)",
    "is_psu": "Public sector (PSU) bank",
}


def _volatility(price):
    # Rolling windows only look backwards. 252 trading days turns daily into yearly.
    return price.pct_change(fill_method=None).rolling(60).std() * np.sqrt(252)


def build_dataset(prices, banks):
    market = prices["MARKET"].dropna()
    market_features = pd.DataFrame({
        "market_drawdown": 1 - market / market.cummax(),
        "market_volatility_60d": _volatility(market),
    })

    rows = []
    for bank in banks.itertuples():
        price = prices[bank.ticker].dropna()
        episodes = find_episodes(price)
        if episodes.empty:
            continue
        daily = pd.DataFrame({
            "return_1m": price.pct_change(21, fill_method=None),
            "volatility_60d": _volatility(price),
            "distance_200dma": price / price.rolling(200).mean() - 1,
        }).join(market_features.reindex(price.index, method="ffill"))

        start = pd.DatetimeIndex(episodes["start_date"])
        episodes = episodes.join(daily.loc[start].reset_index(drop=True))
        episodes["depth"] = 1 - episodes["start_price"] / episodes["peak_price"]
        episodes["days_since_peak"] = (episodes["start_date"] - episodes["peak_date"]).dt.days
        episodes.insert(0, "ticker", bank.ticker)
        episodes.insert(1, "name", bank.name)
        episodes["is_psu"] = bank.is_psu
        rows.append(episodes)

    data = pd.concat(rows, ignore_index=True)
    complete = data.dropna(subset=list(FEATURES)).reset_index(drop=True)
    print(f"Episodes: {len(complete)} usable, {len(data) - len(complete)} dropped "
          "(too little price history before them)")
    return complete
