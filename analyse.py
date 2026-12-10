"""Generate reproducible figures for the NYC Airbnb price-prediction project.

The script does not train a model. It reads:
- the processed listings dataset produced by clean.py, and
- the holdout predictions produced by train.py.

Figures are written to reports/ and can be regenerated independently of the
training workflow.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data/processed/clean_New_York_listings.csv"
DEFAULT_REPORTS = ROOT / "reports"
DEFAULT_HOLDOUT = DEFAULT_REPORTS / "holdout_predictions.csv"

plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False
})

def save_figure(fig, path):
    """Save and close a Matplotlib figure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def price_distribution(frame, report_dir):
    """Plot the central 99% of nightly listing prices."""
    upper = frame["price"].quantile(0.99)
    values = frame.loc[frame["price"] <= upper, "price"]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axvline(values.median(), linestyle="--", linewidth=1.5,
                   label=f"Median: ${values.median():,.0f}", color="black")
    ax.hist(values, bins=50, color="cadetblue")
    ax.set_title("NYC Airbnb nightly-price distribution")
    ax.set_xlabel("Nightly price (USD)")
    ax.set_ylabel("Listings")
    ax.legend()
    ax.text(
        0.99, 0.96,
        f"Shown up to the 99th percentile (${upper:,.0f})",
        transform=ax.transAxes,
        ha="right", va="top", fontsize=9,
    )
    save_figure(fig, report_dir / "price_distribution.png")

def borough_prices(frame, report_dir):
    """Plot borough price distributions within the 99th percentile."""
    upper = frame["price"].quantile(0.99)
    grouped = (
        frame.loc[frame["price"].between(0, upper)]
        .groupby("neighbourhood_group_cleansed")["price"]
    )
    order = grouped.median().sort_values().index
    prices = [grouped.get_group(borough) for borough in order]

    medians = grouped.median().reindex(order)
    cmap = plt.get_cmap("Blues")
    norm = plt.Normalize(medians.min(), medians.max())

    fig, ax = plt.subplots(figsize=(8, 5))
    violins = ax.violinplot(
        prices,
        showmedians=False,
        showextrema=False,
        widths=0.8,
    )

    for body, median in zip(violins["bodies"], medians):
        plt.setp(body, facecolor=cmap(norm(median)), alpha=0.85)

    plt.setp(violins["bodies"], edgecolor="steelblue", linewidth=1)

    quartiles = grouped.quantile([0.25, 0.5, 0.75]).unstack().reindex(order)
    x = range(1, len(order) + 1)

    ax.vlines(
        x, quartiles[0.25], quartiles[0.75],
        color="black", linewidth=4, zorder=3,
        label="Interquartile range (25–75%)",
    )
    ax.scatter(
        x, quartiles[0.5],
        color="white", edgecolor="black", s=35, zorder=4,
        label="Median",
    )
    ax.legend()
    
    fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=ax,
    label="Median nightly price (USD)",
    )

    ax.set(
        xticks=range(1, len(order) + 1),
        xticklabels=[
            f"{borough}\n(${len(values):,}$)"
            for borough, values in zip(order, prices)
        ],
        title="Nightly prices by borough (up to 99th percentile)",
        xlabel="Borough",
        ylabel="Nightly price (USD)",
        ylim=(0, upper * 1.05),
    )
    save_figure(fig, report_dir / "median_price_by_borough.png")

def room_type_prices(frame, report_dir):
    """Compare nightly prices across room types without letting extreme tails dominate."""
    upper = frame["price"].quantile(0.99)
    clipped = frame.loc[frame["price"] <= upper, ["room_type", "price"]].dropna()
    order = (
        clipped.groupby("room_type")["price"]
        .median()
        .sort_values()
        .index
        .tolist()
    )
    groups = [clipped.loc[clipped["room_type"] == room, "price"] for room in order]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.boxplot(groups, tick_labels=order, showfliers=False)
    ax.set_title("Nightly price by room type")
    ax.set_xlabel("Room type")
    ax.set_ylabel("Nightly price (USD)")
    ax.tick_params(axis="x", rotation=20)
    ax.text(
        0.99, 0.96,
        "Prices above the 99th percentile omitted from this view",
        transform=ax.transAxes,
        ha="right", va="top", fontsize=9,
    )
    save_figure(fig, report_dir / "price_by_room_type.png")


def neighbourhood_prices(frame, report_dir, min_listings=100):
    """Show neighbourhood medians only where the sample is large enough to be useful."""
    summary = (
        frame.groupby("neighbourhood_cleansed")["price"]
        .agg(["median", "count"])
    )
    summary = summary.loc[summary["count"] >= min_listings]
    summary = summary.sort_values("median", ascending=False).head(15)
    summary = summary.sort_values("median")

    if summary.empty:
        print(
            "Skipping neighbourhood figure: no neighbourhood has at least "
            f"{min_listings} listings."
        )
        return

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(summary.index, summary["median"], color="cadetblue")
    ax.set_title(
        f"Highest median nightly prices by neighbourhood\n"
        f"(minimum {min_listings} listings)"
    )
    ax.set_xlabel("Median nightly price (USD)")
    ax.set_ylabel("Neighbourhood")
    for bar, count in zip(bars, summary["count"]):
        ax.text(
            bar.get_width(),
            bar.get_y() + bar.get_height() / 2,
            f"${count:,}$",
            va="center",
            fontsize=8,
        )
    save_figure(fig, report_dir / "neighbourhood_median_prices.png")


def predicted_vs_actual(holdout, report_dir):
    """Compare observed and predicted prices on the reserved test set."""
    actual = holdout["price"].to_numpy()
    predicted = holdout["prediction"].to_numpy()

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(actual, predicted, s=12, alpha=0.35, color="cadetblue")
    min_limit = min(actual.min(), predicted.min())
    max_limit = max(actual.max(), predicted.max())
    ax.plot([min_limit, max_limit], [min_limit, max_limit], linestyle="--", linewidth=1.5, color="black")
    ax.set_xscale("symlog")
    ax.set_yscale("symlog")
    ax.set_title("Predicted vs actual nightly price")
    ax.set_xlabel("Actual nightly price (USD)")
    ax.set_ylabel("Predicted nightly price (USD)")
    save_figure(fig, report_dir / "predicted_vs_actual.png")


def log_residual_distribution(holdout, report_dir):
    """Plot relative prediction error on the log-price scale."""
    actual = holdout["price"].to_numpy()
    predicted = holdout["prediction"].to_numpy()
    residual = np.log1p(actual) - np.log1p(predicted)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axvline(0, linestyle="--", linewidth=1.5, color="black")
    ax.hist(residual, bins=50, color="cadetblue")
    ax.set_title("Distribution of log-price prediction errors")
    ax.set_xlabel("log(1 + actual) - log(1 + prediction)")
    save_figure(fig, report_dir / "log_residual_distribution.png")


def validate_columns(frame, required, label):
    missing = sorted(set(required).difference(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def generate_figures(data_path=DEFAULT_DATA, holdout_path=DEFAULT_HOLDOUT,
                     report_dir=DEFAULT_REPORTS, min_neighbourhood_listings=100):
    """Generate dataset and model-diagnostic figures."""
    data_path = Path(data_path)
    holdout_path = Path(holdout_path)
    report_dir = Path(report_dir)

    if not data_path.exists():
        raise FileNotFoundError(
            f"Processed data not found: {data_path}\n"
            "Run `python clean.py` first."
        )
    if not holdout_path.exists():
        raise FileNotFoundError(
            f"Holdout predictions not found: {holdout_path}\n"
            "Run `python train.py` first."
        )

    frame = pd.read_csv(data_path, low_memory=False)
    holdout = pd.read_csv(holdout_path, low_memory=False)

    validate_columns(
        frame,
        {"price", "neighbourhood_group_cleansed",
         "neighbourhood_cleansed", "room_type"},
        "Processed listings data",
    )
    validate_columns(
        holdout,
        {"price", "prediction"},
        "Holdout predictions",
    )

    price_distribution(frame, report_dir)
    borough_prices(frame, report_dir)
    room_type_prices(frame, report_dir)
    neighbourhood_prices(frame, report_dir, min_neighbourhood_listings)
    predicted_vs_actual(holdout, report_dir)
    log_residual_distribution(holdout, report_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--holdout", type=Path, default=DEFAULT_HOLDOUT)
    parser.add_argument("--reports", type=Path, default=DEFAULT_REPORTS)
    parser.add_argument(
        "--min-neighbourhood-listings",
        type=int,
        default=100,
        help="Minimum listings required before a neighbourhood appears in the median-price chart.",
    )
    args = parser.parse_args()
    generate_figures(
        data_path=args.data,
        holdout_path=args.holdout,
        report_dir=args.reports,
        min_neighbourhood_listings=args.min_neighbourhood_listings,
    )


if __name__ == "__main__":
    main()
