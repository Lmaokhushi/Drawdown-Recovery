"""Turn a price series into drawdown episodes. Each episode becomes one row of data."""
import pandas as pd

import config


def find_episodes(price, threshold=config.DRAWDOWN_THRESHOLD):
    """An episode STARTS on the first close at least `threshold` below the running peak
    and ENDS on the first close back at or above that peak.

    recovered = 1 : we saw the recovery, duration is exact
    recovered = 0 : not recovered by the last date (censored), duration is "at least this long"
    """
    price = price.dropna()
    episodes = []
    peak, peak_date, current = float("-inf"), None, None

    for date, value in price.items():
        if value >= peak:
            if current:
                current.update(end_date=date, recovered=1)
                episodes.append(current)
                current = None
            peak, peak_date = value, date
        elif current is None and value <= peak * (1 - threshold):
            current = {"start_date": date, "peak_date": peak_date, "peak_price": peak,
                       "start_price": value, "lowest_price": value}
        elif current:
            current["lowest_price"] = min(current["lowest_price"], value)

    if current:
        current.update(end_date=price.index[-1], recovered=0)
        episodes.append(current)

    columns = ["start_date", "peak_date", "peak_price", "start_price",
               "lowest_price", "end_date", "recovered"]
    df = pd.DataFrame(episodes, columns=columns)
    df["duration_days"] = (pd.to_datetime(df["end_date"]) - pd.to_datetime(df["start_date"])).dt.days
    # An episode that starts on the very last day has been observed for no time at all.
    return df[df["duration_days"] > 0].reset_index(drop=True)
