"""
CivicPulse Vadodara — Synthetic complaint data generator.

Mimics what VMC (Vadodara Municipal Corporation) actually receives through its
citizen complaint app / helpline / social media during monsoon season:
potholes, drainage/waterlogging, garbage overflow, streetlight outages,
sewage leaks, tree-fall, water supply issues.

Usage:
    python3 generate_complaints.py --rows 500000 --out complaints.csv
"""
import argparse
import random
import uuid
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

# Real Vadodara localities/wards, each with an approximate lat/lon centroid
# and a rough population-density weight (higher = denser, more complaint volume)
WARDS = {
    "Alkapuri":        (22.3126, 73.1755, 0.8),
    "Sayajigunj":      (22.3130, 73.1900, 0.9),
    "Fatehgunj":       (22.3193, 73.1868, 0.85),
    "Karelibaug":      (22.3239, 73.2059, 1.0),
    "Manjalpur":       (22.2762, 73.1912, 1.0),
    "Gotri":           (22.3131, 73.1477, 0.7),
    "Akota":           (22.3072, 73.1668, 0.75),
    "Vasna":           (22.2848, 73.1725, 0.9),
    "Tarsali":         (22.2716, 73.1758, 0.95),
    "Nizampura":       (22.3311, 73.1811, 0.85),
    "Waghodia Road":   (22.3245, 73.2254, 0.9),
    "Sama":            (22.3396, 73.1968, 0.65),
    "Harni":           (22.3390, 73.2151, 0.7),
    "Chhani":          (22.3467, 73.1690, 0.75),
    "Makarpura":       (22.2612, 73.1990, 1.0),
}

CATEGORIES = {
    "waterlogging_drainage": [
        "road completely flooded after rain, sewage water backing up",
        "drain overflow, water entering ground floor houses",
        "manhole cover missing, waterlogging for 3 days",
        "stormwater drain choked with garbage, street underwater",
    ],
    "pothole_road": [
        "large pothole causing accidents on main road",
        "road surface collapsed near junction",
        "deep crater on service road, two-wheelers falling",
    ],
    "garbage_overflow": [
        "garbage not collected for a week, overflowing bin",
        "dumping ground smell unbearable, flies everywhere",
        "waste truck skipped our lane again",
    ],
    "streetlight_outage": [
        "streetlight not working, area unsafe at night",
        "entire lane dark for 10 days",
    ],
    "sewage_leak": [
        "sewage pipe burst, contaminated water on road",
        "raw sewage flowing into residential lane",
    ],
    "tree_fall_risk": [
        "tree leaning dangerously after storm, risk of falling",
        "fallen tree blocking road since yesterday",
    ],
    "water_supply": [
        "no water supply for 2 days",
        "low pressure, contaminated tap water reported",
    ],
}

# how urgent each category tends to be (base severity, 0-1)
CATEGORY_BASE_SEVERITY = {
    "waterlogging_drainage": 0.85,
    "sewage_leak": 0.9,
    "pothole_road": 0.55,
    "tree_fall_risk": 0.8,
    "garbage_overflow": 0.4,
    "streetlight_outage": 0.35,
    "water_supply": 0.5,
}

URGENT_KEYWORDS = ["flooded", "collapsed", "accident", "sewage", "contaminated",
                    "unsafe", "falling", "burst", "blocking"]


def make_row(now, monsoon_boost):
    ward = random.choice(list(WARDS.keys()))
    lat0, lon0, density = WARDS[ward]
    category = random.choices(
        list(CATEGORIES.keys()),
        weights=[3.5 if monsoon_boost and c in ("waterlogging_drainage", "sewage_leak")
                 else 1.0 for c in CATEGORIES],
    )[0]
    desc = random.choice(CATEGORIES[category])

    days_ago = int(np.random.exponential(scale=4))
    days_ago = min(days_ago, 30)
    reported_at = now - timedelta(days=days_ago, hours=random.randint(0, 23))

    resolved = random.random() < max(0.05, 0.5 - (days_ago * 0.01))
    days_open = days_ago if not resolved else random.randint(0, days_ago)

    return {
        "complaint_id": str(uuid.uuid4())[:8],
        "ward": ward,
        "category": category,
        "description": desc,
        "lat": round(lat0 + np.random.normal(0, 0.008), 6),
        "lon": round(lon0 + np.random.normal(0, 0.008), 6),
        "reported_at": reported_at.isoformat(),
        "days_open": days_open,
        "resolved": resolved,
        "ward_density_weight": density,
        "has_photo": random.random() < 0.6,
        "device_id": "dev_" + str(uuid.uuid4())[:6],
        "submitter_ip_hash": "ip_" + str(uuid.uuid4())[:8],
        "is_synthetic_spam": False,
    }


def inject_spam_campaign(df: pd.DataFrame, target_ward: str, n_fake: int,
                          now: datetime, seed: int = 7) -> pd.DataFrame:
    """
    Simulates a coordinated complaint-gaming attempt: a handful of devices
    burst-file near-identical, high-severity complaints for one ward inside a
    tight time window, to falsely push it to the top of the priority queue
    (e.g. a contractor trying to get their street prioritized ahead of others,
    or a prank/political campaign against a ward officer).

    This is the exact pattern anomaly_detection.py is built to catch:
      - a small pool of devices/IPs
      - near-duplicate description text
      - abnormally tight submission timing
      - clustered at (almost) the same coordinates
    """
    random.seed(seed)
    lat0, lon0, _ = WARDS[target_ward]
    burst_start = now - timedelta(hours=6)
    spam_desc = "sewage flooding contaminated water unsafe accident emergency"
    fake_devices = [f"dev_spam{n}" for n in range(4)]   # only 4 devices behind n_fake complaints
    fake_ips = [f"ip_spam{n}" for n in range(3)]

    rows = []
    for i in range(n_fake):
        rows.append({
            "complaint_id": str(uuid.uuid4())[:8],
            "ward": target_ward,
            "category": "sewage_leak",
            "description": spam_desc,
            "lat": round(lat0 + np.random.normal(0, 0.0006), 6),   # nearly identical location
            "lon": round(lon0 + np.random.normal(0, 0.0006), 6),
            "reported_at": (burst_start + timedelta(seconds=i * 45)).isoformat(),  # every 45s
            "days_open": 0,
            "resolved": False,
            "ward_density_weight": WARDS[target_ward][2],
            "has_photo": False,
            "device_id": random.choice(fake_devices),
            "submitter_ip_hash": random.choice(fake_ips),
            "is_synthetic_spam": True,
        })
    return pd.concat([df, pd.DataFrame(rows)], ignore_index=True)


def generate(n_rows: int, monsoon_boost: bool = True, seed: int = 42,
             inject_spam: bool = True, spam_ward: str = "Gotri",
             n_spam: int = 400) -> pd.DataFrame:
    random.seed(seed)
    np.random.seed(seed)
    now = datetime(2026, 7, 4)
    rows = [make_row(now, monsoon_boost) for _ in range(n_rows)]
    df = pd.DataFrame(rows)
    if inject_spam:
        df = inject_spam_campaign(df, spam_ward, n_spam, now)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=200_000)
    parser.add_argument("--out", type=str, default="complaints.csv")
    args = parser.parse_args()

    df = generate(args.rows)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} rows to {args.out}")
