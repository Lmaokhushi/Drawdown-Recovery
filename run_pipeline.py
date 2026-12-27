"""Run the whole project:   python run_pipeline.py          (real data, needs internet)
                            python run_pipeline.py --demo   (simulated data, works offline)
"""
import argparse

from src import data
from src.features import build_dataset
from src.models import CoxModel, evaluate


def main(demo=False):
    print("Simulating demo prices..." if demo else "Downloading prices from Yahoo Finance...")
    prices, banks = data.simulate_demo() if demo else data.download_real()
    data.save(prices, banks, demo)
    print(f"{len(banks)} banks, {prices.index[0].date()} to {prices.index[-1].date()}")

    episodes = build_dataset(prices, banks)
    path = data.folder(demo)
    episodes.to_csv(path / "episodes.csv", index=False)
    print(f"Recovered: {episodes['recovered'].sum()}, still open: {(episodes['recovered'] == 0).sum()}")

    results, train, test = evaluate(episodes)
    results.to_csv(path / "results.csv", index=False)
    print(f"\nTrained on {len(train)} earlier episodes, tested on {len(test)} later ones")
    print(results.round(3).to_string(index=False))
    print("\nC-index: 0.5 = guessing, 1.0 = perfect order. Brier: lower is better.")

    ratios = CoxModel().fit(episodes).hazard_ratios()
    ratios.to_csv(path / "hazard_ratios.csv", index=False)
    print("\nCox hazard ratios (below 1 = linked to SLOWER recovery)")
    print(ratios.round(2).to_string(index=False))

    if demo:
        print("\nNOTE: these numbers come from SIMULATED prices. Do not report them as results.")
    print("\nNext: streamlit run app.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="use simulated prices")
    main(parser.parse_args().demo)
