

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load our data CSV file."""
    return pd.read_csv(csv_path)


def clean_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Clean up columns in dataset"""
    cleaned = frame.copy()

    numeric_columns = [
        "demand_count",
        "demand_pct",
        "median_days_open",
        "salary_premium_pct",
        "repost_rate_pct",
        "scarcity_score",
    ]

    # make numbers real
    for column in numeric_columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    # fix date text
    cleaned["snapshot_date"] = pd.to_datetime(cleaned["snapshot_date"], errors="coerce")
    cleaned["category"] = cleaned["category"].astype(str).str.strip().str.lower()
    cleaned["skill_name"] = cleaned["skill_name"].astype(str).str.strip()

    return cleaned.dropna(subset=["snapshot_date", "category", "skill_name", "scarcity_score"])


def question_one_top_category(frame: pd.DataFrame) -> pd.DataFrame:
    """find top category in dataset"""
    summary = (
        # group by category
        frame.groupby("category", as_index=False)
        .agg(
            avg_scarcity_score=("scarcity_score", "mean"),
            avg_demand_count=("demand_count", "mean"),
            skill_count=("skill_name", "count"),
        )
        .sort_values("avg_scarcity_score", ascending=False)
        .reset_index(drop=True)
    )
    return summary


def question_two_rust_by_category(frame: pd.DataFrame) ->pd.DataFrame:
    """Find Rust by category."""
    # keep Rust rows only
    rust_only = frame.loc[frame["skill_name"].str.casefold() == "rust"].copy()
    summary = (
        # group Rust rows
        rust_only.groupby("category", as_index=False)
        .agg(
          avg_scarcity_score=("scarcity_score", "mean"),
            avg_demand_count=("demand_count", "mean"),
            snapshot_count=("snapshot_date", "count"),
        )
         .sort_values("avg_scarcity_score", ascending=False)
        .reset_index(drop=True)
    )
    return summary


def rust_trend_by_date(frame: pd.DataFrame) -> pd.DataFrame:
    """Make Rust trend."""
    # Rust rows for chart
    rust_only = frame.loc[frame["skill_name"].str.casefold() == "rust"].copy()
    trend = (
        # daily average
        rust_only.groupby("snapshot_date", as_index=False)
        .agg(avg_scarcity_score=("scarcity_score", "mean"), avg_demand_count=("demand_count", "mean"))
        .sort_values("snapshot_date")
        .reset_index(drop=True)
    )
    return trend


def make_rust_graph(trend: pd.DataFrame, output_path: Path) -> None:
    """Save chart."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-darkgrid")
    fig, ax = plt.subplots(figsize=(9, 5))

    # draw line
    ax.plot(trend["snapshot_date"], trend["avg_scarcity_score"], marker="o", linewidth=2.5, color="#1f77b4")
    ax.set_title("Rust Scarcity Trend by Snapshot Date")
    ax.set_xlabel("Snapshot Date")
    ax.set_ylabel("Average Scarcity Score")
    ax.set_ylim(bottom=0)
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def print_question_one_answer(summary: pd.DataFrame) -> None:
    """Print Q1."""
    top_row = summary.iloc[0]
    print("Q1: top category by scarcity")
    print(f"{top_row['category']} is highest with {top_row['avg_scarcity_score']:.2f}")
    print("Top 3:")
    for _, row in summary.head(3).iterrows():
        print(f"- {row['category']}: {row['avg_scarcity_score']:.2f}")
    print()


def print_question_two_answer(summary: pd.DataFrame) -> None:
    """Print Q2."""
    top_row = summary.iloc[0]
    print("Q2: Rust by category")
    print(f"Rust is highest in {top_row['category']} with {top_row['avg_scarcity_score']:.2f}")
    for _, row in summary.iterrows():
        print(f"- {row['category']}: {row['avg_scarcity_score']:.2f}")
    print()


def print_trend_summary(trend: pd.DataFrame) -> None:
    """Print trend."""
    first_row = trend.iloc[0]
    last_row = trend.iloc[-1]
    print("Rust trend:")
    print(f"start {first_row['avg_scarcity_score']:.2f} on {first_row['snapshot_date'].date()}")
    print(f"end {last_row['avg_scarcity_score']:.2f} on {last_row['snapshot_date'].date()}")
    print(f"saved graph to output/rust_scarcity_trend.png")


def main() -> None:
    """Run script."""
    base_path = Path(__file__).parent
    data_file = base_path / "skill-scarcity-index.csv"
    output_dir = base_path / "output"
    plot_file = output_dir / "rust_scarcity_trend.png"

    raw_data = load_dataset(data_file)
    cleaned_data = clean_dataset(raw_data)

    q1_summary = question_one_top_category(cleaned_data)
    q2_summary = question_two_rust_by_category(cleaned_data)
    rust_trend = rust_trend_by_date(cleaned_data)

    make_rust_graph(rust_trend, plot_file)

    print(f"rows: {len(raw_data)} total, {len(cleaned_data)} used")
    print()
    print_question_one_answer(q1_summary)
    print_question_two_answer(q2_summary)
    print_trend_summary(rust_trend)


if __name__ == "__main__":
    main()
