"""
CivicPulse — cleaning, feature engineering, and ward priority scoring.

On a GPU-enabled machine (NVIDIA GPU on Google Cloud / GKE node pool),
run this unmodified with:

    python3 -m cudf.pandas clean_and_score.py --in complaints.csv

`cudf.pandas` transparently swaps pandas' execution engine for RAPIDS cuDF
(GPU dataframes) with zero code changes — this is what "acceleration" means
in this project: the same analysis code, running on GPU instead of CPU.

Without a GPU, the exact same script runs on plain pandas (CPU), just slower.
That's the point being demonstrated: identical code, hardware-dependent speed.
"""
import argparse
import time

import numpy as np
import pandas as pd

URGENT_KEYWORDS = ["flooded", "collapsed", "accident", "sewage", "contaminated",
                    "unsafe", "falling", "burst", "blocking"]

CATEGORY_BASE_SEVERITY = {
    "waterlogging_drainage": 0.85,
    "sewage_leak": 0.9,
    "pothole_road": 0.55,
    "tree_fall_risk": 0.8,
    "garbage_overflow": 0.4,
    "streetlight_outage": 0.35,
    "water_supply": 0.5,
}


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates(subset=["complaint_id"])
    df = df.dropna(subset=["ward", "category", "lat", "lon"])
    df["reported_at"] = pd.to_datetime(df["reported_at"])
    df["days_open"] = df["days_open"].clip(lower=0, upper=60)
    return df


def score(df: pd.DataFrame) -> pd.DataFrame:
    df["base_severity"] = df["category"].map(CATEGORY_BASE_SEVERITY).fillna(0.5)

    desc_lower = df["description"].str.lower()
    hit_count = None
    for kw in URGENT_KEYWORDS:
        hit = desc_lower.str.contains(kw, regex=False).astype("int32")
        hit_count = hit if hit_count is None else hit_count + hit
    df["keyword_boost"] = (hit_count / 3.0).clip(upper=1.0)

    df["unresolved_penalty"] = np.where(df["resolved"], 0.0,
                                         (df["days_open"] / 30).clip(upper=1.0))

    df["priority_score"] = (
        (0.45 * df["base_severity"] +
         0.25 * df["keyword_boost"] +
         0.20 * df["unresolved_penalty"] +
         0.10 * df["ward_density_weight"]) * 100
    ).round(1)
    return df


def aggregate_by_ward(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["is_unresolved"] = (~df["resolved"]).astype("int32")
    df["is_waterlogging"] = (df["category"] == "waterlogging_drainage").astype("int32")

    agg = (
        df.groupby("ward")
        .agg(
            open_complaints=("is_unresolved", "sum"),
            total_complaints=("complaint_id", "count"),
            avg_priority=("priority_score", "mean"),
            max_priority=("priority_score", "max"),
            avg_days_open=("days_open", "mean"),
            waterlogging_share=("is_waterlogging", "mean"),
        )
        .reset_index()
    )
    agg["ward_risk_index"] = (
        0.5 * agg["avg_priority"] +
        0.3 * (agg["open_complaints"] / agg["open_complaints"].max() * 100) +
        0.2 * (agg["waterlogging_share"] * 100)
    ).round(1)
    return agg.sort_values("ward_risk_index", ascending=False).reset_index(drop=True)


def run_pipeline(path: str):
    t0 = time.perf_counter()
    df = pd.read_csv(path)
    t_load = time.perf_counter()

    df = clean(df)
    t_clean = time.perf_counter()

    df = score(df)
    t_score = time.perf_counter()

    ward_ranking = aggregate_by_ward(df)
    t_agg = time.perf_counter()

    timings = {
        "load_s": round(t_load - t0, 3),
        "clean_s": round(t_clean - t_load, 3),
        "score_s": round(t_score - t_clean, 3),
        "aggregate_s": round(t_agg - t_score, 3),
        "total_s": round(t_agg - t0, 3),
        "rows": len(df),
    }
    return df, ward_ranking, timings


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_path", required=True)
    args = parser.parse_args()

    df, ranking, timings = run_pipeline(args.in_path)
    print("Timings:", timings)
    print("\nTop 5 ward priority ranking:")
    print(ranking.head(5).to_string(index=False))
