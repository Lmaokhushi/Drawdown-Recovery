"""Dashboard:  streamlit run app.py   (run run_pipeline.py first)"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from src import data
from src.models import CoxModel, KaplanMeierModel, XGBoostModel, recovery_from_today

BLUE, GREY, INK, GRID = "#257de0", "#8a8984", "#52514e", "#e6e5e0"

st.set_page_config(page_title="Bank drawdown recovery", layout="wide")


@st.cache_data
def load(demo, modified):          # `modified` refreshes the cache after a new pipeline run
    prices, banks = data.load(demo)
    path = data.folder(demo)
    episodes = pd.read_csv(path / "episodes.csv", parse_dates=["start_date", "peak_date", "end_date"])
    return (prices, banks, episodes, pd.read_csv(path / "results.csv"),
            pd.read_csv(path / "hazard_ratios.csv"))


@st.cache_resource
def fit_models(demo, modified):
    episodes = load(demo, modified)[2]
    return {M.label: M().fit(episodes) for M in (CoxModel, XGBoostModel, KaplanMeierModel)}


def style(fig, height=340):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                      font_color=INK, legend=dict(orientation="h", y=1.12, x=0))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


# ---------- Load ----------
ready = {name: demo for name, demo in (("Real data", False), ("Simulated demo", True))
         if (data.folder(demo) / "hazard_ratios.csv").exists()}
st.title("How long do Indian bank stocks take to recover?")
if not ready:
    st.info("No data yet. In a terminal, run `python run_pipeline.py`, then refresh this page.")
    st.stop()

demo = ready[st.sidebar.radio("Data", list(ready))]
modified = (data.folder(demo) / "hazard_ratios.csv").stat().st_mtime
prices, banks, episodes, results, ratios = load(demo, modified)
models = fit_models(demo, modified)
if demo:
    st.warning("Simulated prices, not real banks. Use this only to see how the app works.")

ticker_by_name = dict(zip(banks["name"], banks["ticker"]))
bank = st.sidebar.selectbox("Bank", list(ticker_by_name))
model_name = st.sidebar.radio("Model", list(models))
st.sidebar.caption("For research and learning. Not investment advice.")

price = prices[ticker_by_name[bank]].dropna()
drawdown = price / price.cummax() - 1
own = episodes[episodes["ticker"] == ticker_by_name[bank]]
is_open = own[own["recovered"] == 0]

# ---------- Where the stock is now ----------
st.header(bank)
a, b, c = st.columns(3)
a.metric(f"Below its peak ({price.index[-1]:%d %b %Y})", f"{-drawdown.iloc[-1]:.0%}")
b.metric(f"Falls of {config.DRAWDOWN_THRESHOLD:.0%} or more studied", len(own))
median = own.loc[own["recovered"] == 1, "duration_days"].median()
c.metric("Median time, recovered falls only", "None yet" if np.isnan(median) else f"{median:.0f} days")

fig = go.Figure(go.Scatter(x=drawdown.index, y=drawdown, line=dict(color=BLUE, width=1.5),
                           hovertemplate="%{x|%d %b %Y}<br>%{y:.0%} from peak<extra></extra>"))
fig.add_hline(y=-config.DRAWDOWN_THRESHOLD, line=dict(color=GREY, dash="dot"))
fig.update_yaxes(tickformat=".0%", range=[min(drawdown.min(), -config.DRAWDOWN_THRESHOLD) * 1.05, 0.10])
st.subheader("Fall from the previous peak")
st.plotly_chart(style(fig), width="stretch")
st.caption(f"An episode starts when the line first crosses the dotted {config.DRAWDOWN_THRESHOLD:.0%} mark "
           "and ends when it is back at 0%.")

# ---------- Prediction ----------
st.subheader("Chance of getting back to the old peak")
if is_open.empty:
    st.write(f"No open fall of {config.DRAWDOWN_THRESHOLD:.0%} or more with enough price "
             "history, so there is nothing to predict for this bank right now.")
else:
    row = is_open.iloc[[-1]]
    elapsed = int(row["duration_days"].iloc[0])
    st.write(f"The current fall started on **{row['start_date'].iloc[0]:%d %b %Y}** and has lasted "
             f"**{elapsed} days**. Chances are counted from the latest price date.")
    # Past the longest recovery ever seen there is no evidence, so we do not show a number.
    longest = int(episodes.loc[episodes["recovered"] == 1, "duration_days"].max())
    chances = recovery_from_today(models[model_name], row, elapsed, list(config.HORIZONS.values()))
    for col, (label, days), chance in zip(st.columns(3), config.HORIZONS.items(), chances):
        known = elapsed + days <= longest
        col.metric(f"Within {label}", f"{chance:.0%}" if known else "Not enough data")

    ahead = np.arange(0, 731, 10)
    ahead = ahead[elapsed + ahead <= longest]
    if len(ahead) > 1:
        fig = go.Figure()
        for name, color, dash in ((model_name, BLUE, "solid"), ("Kaplan-Meier", GREY, "dash")):
            label = "Average of all episodes" if name == "Kaplan-Meier" else name
            fig.add_scatter(x=ahead, y=recovery_from_today(models[name], row, elapsed, ahead),
                            name=label, line=dict(color=color, width=2, dash=dash),
                            hovertemplate="%{x} days: %{y:.0%}<extra>" + label + "</extra>")
            if model_name == "Kaplan-Meier":
                break
        fig.update_layout(hovermode="x unified")
        fig.update_xaxes(title="Days from now")
        fig.update_yaxes(tickformat=".0%", range=[0, 1])
        st.plotly_chart(style(fig), width="stretch")
    if elapsed + config.HORIZONS["6 months"] > longest:
        st.info(f"This fall has gone on about as long as, or longer than, the slowest recovery in the "
                f"data ({longest} days), so history gives no reliable estimate.")
    st.caption("The model uses facts from the day the fall began plus the time that has passed. "
               "It does not know about news or price moves since then.")

# ---------- Factors ----------
st.subheader("What is linked to slower or faster recovery?")
fig = go.Figure(go.Scatter(
    x=ratios["hazard_ratio"], y=ratios["factor"], mode="markers", marker=dict(color=BLUE, size=10),
    error_x=dict(type="data", symmetric=False, array=ratios["high"] - ratios["hazard_ratio"],
                 arrayminus=ratios["hazard_ratio"] - ratios["low"], color=BLUE, thickness=1.5, width=0),
    customdata=ratios[["low", "high"]],
    hovertemplate="%{y}<br>Hazard ratio %{x:.2f} (%{customdata[0]:.2f} to %{customdata[1]:.2f})<extra></extra>"))
fig.add_vline(x=1, line=dict(color=GREY, dash="dot"))
fig.update_xaxes(title="Slower recovery  \u2190  hazard ratio (log scale)  \u2192  faster recovery", type="log",
                 tickvals=[0.25, 0.5, 0.67, 0.8, 1, 1.25, 1.5, 2, 4])
st.plotly_chart(style(fig), width="stretch")
st.caption("Cox model, all episodes. Each dot is the effect of a one standard deviation rise in that "
           "factor. If the line crosses 1, there is no clear link. Links are not proof of cause.")

# ---------- Accuracy ----------
st.subheader("How good are the models?")
st.dataframe(results.assign(interval=[f"{lo:.2f} to {hi:.2f}" for lo, hi in zip(results["c_low"], results["c_high"])])
             [["model", "c_index", "interval", "brier_1y"]].round(3)
             .rename(columns={"model": "Model", "c_index": "C-index", "interval": "95% interval",
                              "brier_1y": "Brier score at 1 year"}), hide_index=True)
scores = results.set_index("model")
if model_name != "Kaplan-Meier" and scores.loc[model_name, "brier_1y"] >= scores.loc["Kaplan-Meier", "brier_1y"]:
    st.warning(f"On later, unseen episodes {model_name}'s 1-year probabilities were no better than "
               "the plain average. Give its predictions little weight.")
st.caption(f"Trained on episodes before {config.SPLIT_DATE}, tested on later ones. C-index: 0.5 is "
           "guessing, 1 is a perfect ranking. Brier score: lower is better.")

# ---------- Table ----------
st.subheader("Past episodes for this bank")
st.dataframe(
    own.assign(Status=np.where(own["recovered"] == 1, "Recovered", "Still open"),
               Lowest=(own["lowest_price"] / own["peak_price"] - 1).map("{:.0%}".format),
               Started=own["start_date"].dt.date)
    .rename(columns={"duration_days": "Days so far or to recover"})
    [["Started", "Lowest", "Days so far or to recover", "Status"]], hide_index=True)
