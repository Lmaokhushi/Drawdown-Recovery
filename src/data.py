"""Get daily closing prices: real ones from Yahoo Finance, or simulated ones for a demo.

Both functions return (prices, banks):
  prices : DataFrame, one column per bank plus "MARKET", indexed by date
  banks  : DataFrame with columns ticker, name, is_psu
"""
import numpy as np
import pandas as pd

import config


def download_real():
    import yfinance as yf

    names = {**config.PRIVATE_BANKS, **config.PSU_BANKS}
    tickers = [*names, config.MARKET_TICKER]
    # auto_adjust=False -> "Close" is adjusted for splits but NOT dividends,
    # so "recovered" means the share price itself is back at its old peak.
    raw = yf.download(tickers, start=config.START_DATE, auto_adjust=False, progress=False)
    if raw is None or raw.empty:
        raise SystemExit("Yahoo Finance returned no data. Check your internet, run "
                         "'pip install -U yfinance', then try again.")
    prices = raw["Close"].dropna(axis=1, how="all").sort_index()
    if config.MARKET_TICKER not in prices:
        raise SystemExit("The Nifty 50 download failed. Wait a few minutes and try again.")

    missing = [t for t in names if t not in prices]
    if missing:
        print("WARNING: no data for", ", ".join(missing), "- continuing without them.")

    # A one-day move this big is either a real shock or a badly recorded split/bonus.
    moves = prices.pct_change(fill_method=None)
    big = moves.stack()
    big = big[big.abs() > 0.35]
    if len(big):
        print("\nCHECK THESE BY HAND (one-day moves over 35%: real event or bad data?)")
        for (date, ticker), move in big.items():
            print(f"  {date.date()}  {ticker:<15} {move:+.0%}")
        print()

    prices = prices.rename(columns={config.MARKET_TICKER: "MARKET"})
    banks = pd.DataFrame([
        {"ticker": t, "name": n, "is_psu": int(t in config.PSU_BANKS)}
        for t, n in names.items() if t in prices
    ])
    return prices, banks


def simulate_demo(n_banks=24, seed=config.RANDOM_SEED):
    """Made-up prices with calm and stormy market regimes. Not real banks."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2007-01-01", "2026-11-30")
    n = len(dates)

    stormy = np.zeros(n, dtype=bool)
    for i in range(1, n):
        stormy[i] = rng.random() > 0.015 if stormy[i - 1] else rng.random() < 0.003
    market = np.where(stormy, rng.normal(-0.0012, 0.020, n), rng.normal(0.0008, 0.009, n))

    prices, banks = {"MARKET": 5000 * np.exp(np.cumsum(market))}, []
    for i in range(n_banks):
        is_psu = int(i % 5 < 2)
        own = rng.normal(-0.0001 if is_psu else 0.0002, 0.018 if is_psu else 0.014, n)
        ticker = f"DEMO{i + 1:02d}"
        prices[ticker] = 100 * np.exp(np.cumsum(1.1 * market + own))
        kind = "PSU" if is_psu else "private"
        banks.append({"ticker": ticker, "name": f"Demo Bank {i + 1:02d} ({kind})", "is_psu": is_psu})
    return pd.DataFrame(prices, index=dates), pd.DataFrame(banks)


def folder(demo):
    return config.DATA_DIR / ("demo" if demo else "real")


def save(prices, banks, demo):
    path = folder(demo)
    path.mkdir(parents=True, exist_ok=True)
    prices.to_csv(path / "prices.csv", index_label="date")
    banks.to_csv(path / "banks.csv", index=False)


def load(demo):
    path = folder(demo)
    prices = pd.read_csv(path / "prices.csv", index_col="date", parse_dates=True)
    return prices, pd.read_csv(path / "banks.csv")
