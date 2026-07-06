"""
CivicPulse — complaint integrity & anomaly detection.

Why this exists: a ward priority score built purely from complaint volume is
gameable. A small number of devices filing a burst of near-identical,
high-severity complaints can artificially push a ward up the dispatch queue —
pulling a real crew away from a ward with genuine need. This is a
data-integrity problem before it's a data-analysis problem, and it's exactly
the kind of thing a cybersecurity background flags that a pure-analytics
build usually misses.

Three independent, deliberately simple signals, each cheap to compute at
scale and each catching a different part of a coordinated-submission pattern:

  1. Device reuse       — organic citizen complaints come from effectively
     unique devices/sessions. A device filing many complaints is either a
     very unlucky citizen or a script. Flag devices above a raw-count
     threshold (not a ward-relative share, which dilutes on large wards).
  2. Duplicate text      — near-identical description text reused many times
     is not how people write complaints in their own words.
  3. Burst timing        — for any device that also trips signal 1, check
     whether its complaints arrived in rapid, near-regular succession
     (small, low-variance inter-arrival gaps) — the signature of a script,
     not a person filing complaints over days/weeks.

A complaint is flagged only when at least 2 of these 3 independent signals
agree, to keep the false-positive rate low.
"""
import numpy as np
import pandas as pd

DEVICE_COUNT_THRESHOLD = 8     # a device filing >8 complaints total is not organic
DUPLICATE_TEXT_THRESHOLD = 5   # exact same description reused >5x anywhere


def _device_reuse_flag(df: pd.DataFrame) -> pd.Series:
    device_counts = df["device_id"].value_counts()
    suspicious_devices = set(device_counts[device_counts > DEVICE_COUNT_THRESHOLD].index)
    return df["device_id"].isin(suspicious_devices)


def _duplicate_text_flag(df: pd.DataFrame) -> pd.Series:
    norm = df["description"].str.lower().str.strip()
    dup_counts = norm.groupby(norm).transform("count")
    return dup_counts > DUPLICATE_TEXT_THRESHOLD


def _burst_timing_flag(df: pd.DataFrame, device_flag: pd.Series) -> pd.Series:
    """Only worth computing for devices already flagged by reuse — checks
    whether their submissions arrived in tight, regular bursts."""
    df = df.copy()
    df["reported_at"] = pd.to_datetime(df["reported_at"])
    flags = pd.Series(False, index=df.index)

    flagged_devices = df.loc[device_flag, "device_id"].unique()
    for device in flagged_devices:
        sub = df[df["device_id"] == device].sort_values("reported_at")
        if len(sub) < 3:
            continue
        gaps = sub["reported_at"].diff().dt.total_seconds().dropna()
        if gaps.mean() < 600 and (gaps.std() / max(gaps.mean(), 1)) < 0.6:
            flags.loc[sub.index] = True
    return flags


def score_integrity(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["flag_device_reuse"] = _device_reuse_flag(df)
    df["flag_duplicate_text"] = _duplicate_text_flag(df)
    df["flag_burst_timing"] = _burst_timing_flag(df, df["flag_device_reuse"])

    flag_count = (
        df["flag_device_reuse"].astype(int)
        + df["flag_duplicate_text"].astype(int)
        + df["flag_burst_timing"].astype(int)
    )
    df["trust_score"] = (1 - flag_count / 3).round(2)
    df["flagged_spam"] = flag_count >= 2
    return df


def integrity_report(scored_df: pd.DataFrame, ward_ranking_raw: pd.DataFrame,
                      ward_ranking_adjusted: pd.DataFrame) -> pd.DataFrame:
    """Per ward: how many complaints were flagged, and how the ward's rank
    shifts once flagged complaints are excluded from the risk index."""
    flagged_by_ward = (
        scored_df.groupby("ward")["flagged_spam"].sum().rename("flagged_count")
    )
    raw = ward_ranking_raw.set_index("ward")[["ward_risk_index"]].rename(
        columns={"ward_risk_index": "risk_index_raw"})
    adj = ward_ranking_adjusted.set_index("ward")[["ward_risk_index"]].rename(
        columns={"ward_risk_index": "risk_index_adjusted"})

    report = raw.join(adj, how="outer").join(flagged_by_ward, how="left").fillna(0)
    report["rank_raw"] = report["risk_index_raw"].rank(ascending=False, method="min")
    report["rank_adjusted"] = report["risk_index_adjusted"].rank(ascending=False, method="min")
    report["rank_shift"] = report["rank_raw"] - report["rank_adjusted"]
    return report.sort_values("flagged_count", ascending=False).reset_index()


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from clean_and_score import run_pipeline, aggregate_by_ward

    df, ranking_raw, timings = run_pipeline("../data/complaints_300k.csv")
    scored = score_integrity(df)

    n_flagged = int(scored["flagged_spam"].sum())
    print(f"Flagged {n_flagged:,} of {len(scored):,} complaints as likely "
          f"gamed/spam ({n_flagged / len(scored) * 100:.2f}%).")

    true_spam = df.get("is_synthetic_spam")
    if true_spam is not None:
        caught = scored.loc[scored["is_synthetic_spam"], "flagged_spam"].mean()
        print(f"Of the {int(true_spam.sum())} known-injected spam complaints, "
              f"{caught*100:.1f}% were correctly flagged.")
        false_positive_rate = scored.loc[~scored["is_synthetic_spam"], "flagged_spam"].mean()
        print(f"False-positive rate on genuine complaints: {false_positive_rate*100:.3f}%")

    clean_df = scored[~scored["flagged_spam"]]
    ranking_adjusted = aggregate_by_ward(clean_df)

    report = integrity_report(scored, ranking_raw, ranking_adjusted)
    print("\nIntegrity report (top rows by flagged count):")
    print(report.head(6).to_string(index=False))
