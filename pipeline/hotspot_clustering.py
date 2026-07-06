"""
CivicPulse — geographic hotspot detection.

Groups complaints into spatial clusters so a ward engineer sees *places*,
not a spreadsheet of thousands of individual tickets.

CPU version uses scikit-learn KMeans. On a GPU node, swap the import for
cuML's drop-in KMeans (identical API):

    # CPU
    from sklearn.cluster import KMeans

    # GPU (RAPIDS cuML) — same fit/predict interface, runs on the GPU
    from cuml.cluster import KMeans
"""
import time

import numpy as np
import pandas as pd

try:
    from sklearn.cluster import KMeans
    _BACKEND = "sklearn (CPU)"
except ImportError:
    KMeans = None
    _BACKEND = "none"


def find_hotspots(df: pd.DataFrame, n_clusters: int = 12):
    t0 = time.perf_counter()
    coords = df[["lat", "lon"]].to_numpy()
    weights = df["priority_score"].to_numpy()

    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    labels = km.fit_predict(coords)
    df = df.copy()
    df["hotspot_id"] = labels

    hotspots = (
        df.groupby("hotspot_id")
        .agg(
            complaint_count=("complaint_id", "count"),
            avg_priority=("priority_score", "mean"),
            center_lat=("lat", "mean"),
            center_lon=("lon", "mean"),
            dominant_ward=("ward", lambda s: s.mode().iloc[0]),
            dominant_category=("category", lambda s: s.mode().iloc[0]),
        )
        .reset_index()
        .sort_values("avg_priority", ascending=False)
    )
    elapsed = round(time.perf_counter() - t0, 3)
    return hotspots, {"backend": _BACKEND, "seconds": elapsed, "rows": len(df)}


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from clean_and_score import run_pipeline

    df, ranking, timings = run_pipeline("../data/complaints_300k.csv")
    hotspots, clustering_timings = find_hotspots(df)
    print("Clustering timing:", clustering_timings)
    print(hotspots.head(6).to_string(index=False))
