# Bank Stock Drawdown and Recovery Prediction

When an Indian bank stock falls 20% from its peak, how long does it take to get back?
This project answers with **survival analysis**, which also learns from falls that have
not recovered yet instead of throwing them away.

**See the results:** the live dashboard is at https://drawdown-recovery.streamlit.app

## Run it

Python 3.11 or newer. In a terminal, inside this folder:

```bash
python -m venv .venv
.venv\Scripts\activate             # Windows
source .venv/bin/activate          # Mac or Linux
pip install -r requirements.txt

python run_pipeline.py             # downloads real prices, trains, prints results
streamlit run app.py               # opens the dashboard
```

Run the tests with `python -m pytest`.

## How it works

| Step | File | What happens |
|---|---|---|
| Settings | `config.py` | Banks, 20% threshold, train/test split date |
| 1. Prices | `src/data.py` | Daily closes for 27 banks and the Nifty 50, from Yahoo Finance |
| 2. Episodes | `src/episodes.py` | Starts at 20% below the peak, ends when the peak is regained |
| 3. Features | `src/features.py` | 8 facts known on the day the episode starts |
| 4. Models | `src/models.py` | Kaplan-Meier (baseline), Cox, XGBoost AFT, and their evaluation |
| 5. Dashboard | `app.py` | Drawdown chart, recovery chances, factors, accuracy |

## Ideas to understand

- **Censoring:** a fall that is still open lasted "at least" this long. Dropping it would make recovery look faster than it is.
- **No leakage:** features use only past data. Training outcomes are cut off at the split date, because nobody knew them then.
- **Conditional chance:** a stock already down for 300 days is compared only with falls that also lasted 300 days: `1 - S(300 + d) / S(300)`.
- **Hazard ratio:** below 1 means linked to slower recovery, above 1 to faster.
- **C-index:** how well a model orders fast and slow recoveries. 0.5 is guessing, 1 is perfect.
- **Brier score:** the squared error of the predicted chances. Lower is better. Beat Kaplan-Meier or the model adds nothing.

## Results

Real prices from 2 January 2007 to 24 December 2026. The pipeline found 123 usable episodes across
26 banks: 102 recovered and 21 were still open. Another 32 were dropped for too little price history.

**How long does recovery take?** The median is 513 days (Kaplan-Meier, all episodes).

| Group | Episodes | Median days to recover | Recovered within 1 year | Within 2 years |
|---|---|---|---|---|
| All banks | 123 | 513 | 39% | 62% |
| Private | 88 | 428 | 45% | 67% |
| Public sector (PSU) | 35 | 683 | 24% | 50% |

**Can the models predict it?** Trained on 81 episodes that started before 2019, tested on 42 that started later.

| Model | C-index | 95% interval | Brier score, 1 year |
|---|---|---|---|
| Kaplan-Meier | 0.500 | 0.500 to 0.500 | 0.334 |
| Cox | 0.547 | 0.456 to 0.689 | 0.258 |
| XGBoost | 0.504 | 0.416 to 0.668 | 0.267 |

- **Ranking is weak.** Both intervals include 0.5, so neither model is shown to order recoveries better than guessing.
- **Cox scored best, but only modestly.** Both models beat the Kaplan-Meier Brier score, yet always predicting a 50% chance would score about 0.25, which is slightly better than either.
- **XGBoost did not beat the simpler Cox model.** Its scores can also shift slightly between machines.

**Which factors are linked to recovery speed?** Cox hazard ratios, fitted on all 123 episodes, per one
standard deviation increase in each factor.

| Factor | Hazard ratio | 95% interval | Linked to |
|---|---|---|---|
| Nifty 50 volatility (60 days) | 0.66 | 0.48 to 0.91 | Slower recovery |
| Size of the fall at the start | 0.74 | 0.59 to 0.92 | Slower recovery |
| Public sector (PSU) bank | 0.77 | 0.62 to 0.94 | Slower recovery |
| Return over the previous month | 0.93 | 0.74 to 1.16 | Unclear |
| Distance from 200-day average | 1.01 | 0.75 to 1.35 | Unclear |
| Stock volatility (60 days) | 1.31 | 0.95 to 1.80 | Unclear |
| Days taken to fall from the peak | 1.34 | 1.07 to 1.68 | Faster recovery |
| Nifty 50 drawdown | 1.74 | 1.28 to 2.36 | Faster recovery |

One possible reading: when the whole market is down, the bank's fall is less about the bank itself and
reverses sooner. These are associations, not causes, and the intervals treat episodes as independent, so
they are probably too narrow.

**Takeaway:** the project describes past recoveries better than it predicts new ones. Rerunning the
pipeline downloads newer prices, so these numbers will change.

## Limitations

- **Survivorship bias:** only banks still listed today are included, so real recoveries were worse than shown.
- **Small, related sample:** banks tend to fall together, so episodes are not independent. The C-index interval resamples whole banks, which only partly fixes this.
- **Data quality:** Yahoo can mis-record splits and bonuses. The pipeline lists one-day moves above 35% to check by hand.
- **Dividends are ignored:** recovery means the share price itself returns to its peak.
- **Prices only:** no bad-loan ratios, interest rates or news.

For research and learning. Not investment advice.
