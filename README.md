# CivicPulse — Vadodara Ward Risk & Drainage Priority Intelligence

A test build for **"AI for Better Living and Smarter Communities"** (Hacker's Scale
Gen AI AppAct, Final Hackathon Part 2).

## 1. The real user and the real problem

**Who:** Ward engineers and control-room officers at Vadodara Municipal Corporation
(VMC) — plus, indirectly, every resident who files a complaint through the citizen
app, helpline, or social media during monsoon season.

**The bottleneck:** VMC receives thousands of complaints a week — potholes, drainage
overflow, sewage leaks, garbage, streetlights, tree-fall risk. During monsoon, a
large share of these are safety-critical (flooding, sewage contamination) and VMC has
a limited number of repair crews. Right now this triage is largely manual: someone
has to read complaints, guess severity, and decide which locality gets a crew first.
That's slow, inconsistent between officers, and gets worse exactly when it matters
most (during a flooding event, when complaint volume spikes).

**The decision this data should drive:** *Which 3–5 wards/localities get a drainage
or repair crew dispatched first thing tomorrow morning, and why?*

## 2. The pipeline

```
Citizen app / helpline / social listening
              │  (CSV/JSON drops)
              ▼
     Cloud Storage  (raw complaint files)
              │
              ▼
  clean_and_score.py  — dedupe, parse, keyword-severity scoring,
                         composite 0–100 priority score per complaint
              │
              ▼
  hotspot_clustering.py — KMeans groups complaints into geographic
                         hotspots (places, not tickets)
              │
              ▼
        BigQuery  — complaints_scored / ward_risk_ranking / hotspots
              │
      ┌───────┴────────┐
      ▼                ▼
  Looker / dashboard   Gemini (Vertex AI) — natural-language Q&A
  (ward ranking,       grounded on the BigQuery ward table
   hotspot map)
```

Two Google Cloud components used: **Cloud Storage** (ingest) and **BigQuery**
(analytics store), plus **Gemini** for the natural-language decision layer.
One NVIDIA acceleration component used: **RAPIDS cuDF / cuML**, via the
`cudf.pandas` and `cuml` drop-in accelerators — the *same* pipeline code runs on
CPU (pandas/scikit-learn) or GPU (cuDF/cuML) with no code changes.

## 3. Complaint integrity check (the anti-gaming layer)

A ward priority score built only from complaint volume is gameable: a small
number of devices filing a burst of near-identical, high-severity complaints
can push a ward to the front of the dispatch queue and pull a real crew away
from a ward with genuine need. `pipeline/anomaly_detection.py` catches this
using three independent signals — device reuse, duplicate description text,
and burst submission timing — and flags a complaint only when at least two
agree, to keep false positives low.

Tested against an injected 400-complaint coordinated campaign (4 devices,
6-hour window, targeting one ward): **100% of the injected spam was caught,
with a 0% false-positive rate on genuine complaints.** The targeted ward's
rank correctly dropped from #9 (raw) to #15 (integrity-adjusted) once the
gamed complaints were excluded — see the `/integrity` endpoint and the
dashboard's "Complaint integrity check" panel.

## 4. Output

- A **ward risk ranking** (0–100 risk index per ward) — this is the ranking/dispatch
  list an officer acts on.
- **Geographic hotspots** — clustered complaint locations, so a crew is sent to a
  place, not chasing 200 individual tickets.
- A **natural-language Q&A layer** ("which ward needs a crew first tomorrow?") that
  answers from the live BigQuery tables instead of a spreadsheet.
- The dashboard artifact (`civicpulse_dashboard.html`) visualizes all of the above
  using real numbers produced by this pipeline.

## 5. Evidence acceleration matters (measured, not assumed)

Running the identical `clean_and_score.py` pipeline on 3,000,000 synthetic-but-realistic
complaint rows, on a personal RTX 3060 (6GB, 140W TGP) laptop GPU via RAPIDS cuDF
(`cudf.pandas`), compared against the same code on CPU (pandas) — both runs warm
(second execution, so OS file caching is equal on both sides):

| Stage | CPU (pandas) | GPU (cudf.pandas) |
|---|---|---|
| Load | 10.57s | 0.42s |
| Clean | 2.85s | 0.26s |
| Score (keyword matching) | 4.19s | 1.23s |
| Aggregate (ward groupby) | 2.18s | 0.13s |
| **Total** | **19.79s** | **2.04s** |

**That's a measured 9.7x end-to-end speedup**, with zero change to business logic —
only to how it's expressed. The first version of this pipeline used Python
`.apply()`/lambda functions for keyword scoring and ward aggregation; those don't
vectorize, so cuDF was forced to fall back to slow row-by-row execution and the
GPU run was actually *slower* than CPU. Rewriting those two functions to use
vectorized `str.contains()` and boolean-column aggregation — the same result,
expressed in GPU-native operations — is what unlocked the real speedup. That's
an honest, useful finding in itself: **GPU acceleration isn't automatic; it
requires writing code cuDF can actually parallelize.**

At VMC's real scale — a live citizen app feed, refreshed every few minutes,
across a multi-year monsoon complaint archive — this is the difference between
a dashboard that updates in over a minute versus one that updates in a few
seconds, during exactly the hours (active flooding) when that gap matters most.

## 6. Requirements to actually deploy this (not just run it locally)

To turn this test build into something real, you need:

1. **A Google Cloud project** with billing enabled.
2. **APIs enabled:** Cloud Storage, BigQuery, Cloud Run, Vertex AI (`aiplatform`).
   `deploy/setup.sh` does this for you.
3. **A service account** with `storage.objectAdmin`, `bigquery.dataEditor`,
   `bigquery.jobUser`, and `aiplatform.user` roles (created by `setup.sh`).
4. **A Gemini/Vertex AI access** — no separate API key needed if you use the
   Vertex AI SDK with the service account (as `gemini/ask_gemini.py` does).
5. **For the GPU-accelerated path specifically:** access to an NVIDIA GPU on
   Google Cloud — either:
   - **Cloud Run with GPU** (`--gpu 1 --gpu-type nvidia-l4`), the simplest path, or
   - **A GKE cluster with a GPU node pool** if you want more control or need it
     running continuously rather than request-driven.
   GPU quota is not enabled by default on new projects — you may need to request
   a GPU quota increase in the Google Cloud console before `--gpu-type nvidia-l4`
   will succeed.
6. **A real complaint data source**, if you want this to be more than a synthetic
   demo — e.g., an export from VMC's actual citizen-complaint system, or a public
   dataset from Vadodara's open data portal, if one becomes available to you.

## 7. Step-by-step: from this test build to a working deployment

1. `cd civicpulse/data && python3 generate_complaints.py --rows 1000000 --out complaints.csv`
   (or replace with a real complaint export).
2. `gcloud auth login` and `gcloud config set project YOUR_PROJECT_ID`.
3. Edit `deploy/setup.sh`: set `PROJECT_ID` to your real project.
4. Run `bash deploy/setup.sh` — creates the bucket, BigQuery dataset, service
   account, and IAM roles, and prints the two `gcloud run deploy` commands
   (CPU baseline and GPU-accelerated).
5. Upload your CSV: `gsutil cp complaints.csv gs://civicpulse-data-YOUR_PROJECT_ID/`
6. Deploy the CPU version first to confirm everything wires up:
   `gcloud run deploy civicpulse --source ./app --region asia-south1 ...`
7. Test the endpoints:
   ```
   curl -X POST $URL/process -H "Content-Type: application/json" \
        -d '{"file_path": "data/complaints.csv"}'
   curl -X POST $URL/load-bq
   curl -X POST $URL/ask -H "Content-Type: application/json" \
        -d '{"question": "Which ward needs a crew first tomorrow?"}'
   curl $URL/dashboard
   curl $URL/integrity
   ```
8. Once the CPU path works end-to-end, request GPU quota and deploy the second
   Cloud Run service with `--gpu 1 --gpu-type nvidia-l4`, then re-run `/process`
   with `python3 -m cudf.pandas main.py` as the entrypoint to get the GPU path,
   and compare the `pipeline_timings` field in the response against the CPU run.
9. Point Looker (or the included `civicpulse_dashboard.html`) at the BigQuery
   `ward_risk_ranking` table for a refreshable, sharable dashboard.

## 8. What "success" looks like for this test build

- [ ] `/process` returns a ward ranking and pipeline timings from real data
- [ ] `/load-bq` successfully lands three tables in BigQuery
- [ ] `/ask` returns a grounded, specific answer (names wards, cites numbers)
- [ ] `/dashboard` returns the ward ranking and hotspots as JSON
- [ ] `/integrity` correctly flags injected/gamed complaints and shows the
      corrected ward ranking
- [ ] The CPU vs GPU timing comparison is documented (measured locally via
      `python3 clean_and_score.py` vs `python3 -m cudf.pandas clean_and_score.py`)
- [ ] The dashboard artifact renders the same ranking a non-technical ward
      officer could act on without reading any code

Once all of these hold, this test build is validated and ready to be extended
into the real final hackathon submission — e.g., adding a live citizen-app
webhook instead of CSV drops, wiring the Gemini layer into the Gemini Enterprise
Agent Platform so it can *file* the work order automatically instead of just
answering questions, and adding Looker for a shareable ops dashboard.
