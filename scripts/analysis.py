from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    import pandas as pd
except ImportError as error:  # pragma: no cover
    raise SystemExit(
        "ERROR: pandas is required for scripts/analysis.py. Install it in your environment first."
    ) from error


REQUIRED_COLUMNS = [
    "row_id",
    "original_thai",
    "original_english",
    "llm_translated_english",
    "meaning_fidelity",
    "naturalness",
    "overall_score",
    "severity",
    "notes",
]

SEVERITY_ORDER = ["critical", "major", "minor", "none"]


def _validate_columns(df: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in results CSV: {missing}")


def _severity_distribution(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    counts = df["severity"].value_counts().reindex(SEVERITY_ORDER, fill_value=0)
    percentages = (counts / len(df) * 100.0) if len(df) else counts.astype(float)
    return counts, percentages


def _build_review_rows(df: pd.DataFrame) -> pd.DataFrame:
    review = df[df["severity"] != "none"].copy()
    if review.empty:
        return review
    return review.sort_values(
        by=["meaning_fidelity", "naturalness", "row_id"],
        ascending=[True, True, True],
    )


def _fidelity_naturalness_crosstab(df: pd.DataFrame) -> pd.DataFrame:
    table = pd.crosstab(df["meaning_fidelity"], df["naturalness"])
    return table.reindex(index=range(1, 6), columns=range(1, 6), fill_value=0)


def _print_section(title: str) -> None:
    print(f"\n=== {title} ===")


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze run_eval results.csv quality patterns")
    parser.add_argument(
        "--results",
        default="results/results.csv",
        help="Path to results CSV",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="How many worst non-clean rows to print",
    )
    parser.add_argument(
        "--export-review",
        default=None,
        help="Optional CSV path to export all non-clean rows",
    )
    args = parser.parse_args()

    results_path = Path(args.results)
    if not results_path.exists():
        raise ValueError(f"Results file not found: {results_path}")

    df = pd.read_csv(results_path)
    _validate_columns(df)

    _print_section("Severity Distribution (Headline)")
    counts, percentages = _severity_distribution(df)
    summary = pd.DataFrame({"count": counts, "percent": percentages.round(2)})
    print(summary.to_string())

    _print_section("Health Metrics")
    critical_major_rate = df["severity"].isin(["critical", "major"]).mean()
    mean_overall = df["overall_score"].mean()
    fluent_but_wrong = ((df["meaning_fidelity"] <= 2) & (df["naturalness"] >= 4)).sum()
    print(f"rows: {len(df)}")
    print(f"critical/major rate: {critical_major_rate:.1%}")
    print(f"mean overall_score: {mean_overall:.2f}")
    print(f"fluent-but-wrong count (meaning<=2 & naturalness>=4): {fluent_but_wrong}")

    _print_section("Meaning vs Naturalness Crosstab")
    print(_fidelity_naturalness_crosstab(df).to_string())

    _print_section("Worst Non-Clean Rows")
    review = _build_review_rows(df)
    if review.empty:
        print("No non-clean rows (severity != none).")
    else:
        review_columns = [
            "row_id",
            "meaning_fidelity",
            "naturalness",
            "severity",
            "original_english",
            "llm_translated_english",
            "notes",
        ]
        top_k = review.head(max(args.top_k, 0))
        print(top_k[review_columns].to_string(index=False))
        if args.export_review:
            export_path = Path(args.export_review)
            export_path.parent.mkdir(parents=True, exist_ok=True)
            review.to_csv(export_path, index=False)
            print(f"\nExported full non-clean review set: {export_path}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, pd.errors.ParserError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
