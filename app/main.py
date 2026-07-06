"""
CivicPulse — API layer.
 
Endpoints:
  POST /process     run clean+score+cluster pipeline on an uploaded CSV,
                     returns ward ranking, hotspots, and pipeline timings
                     (this is where cudf.pandas acceleration shows up)
  POST /load-bq      push scored data + ward ranking into BigQuery
  POST /ask          natural-language question over ward data, via Gemini
  GET  /dashboard    ward ranking + hotspots for the frontend
"""
import os
import sys
 
from flask import Flask, jsonify, request, send_from_directory
 
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bigquery"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "gemini"))
 
from clean_and_score import run_pipeline, aggregate_by_ward   # noqa: E402
from hotspot_clustering import find_hotspots                  # noqa: E402
from anomaly_detection import score_integrity, integrity_report  # noqa: E402
import schema_and_load as bq                                  # noqa: E402
from ask_gemini import ask_gemini                              # noqa: E402
 
app = Flask(__name__)
 
_STATE = {}  # in-memory cache for THIS instance only — Cloud Run can
             # recycle/restart the container between requests, wiping this.
             # BigQuery is the real system of record; _ensure_state() below
             # rehydrates _STATE from BigQuery whenever it's empty.
 
_PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
 
 
def _ensure_state():
    """If this container's in-memory _STATE is empty (fresh instance,
    post-restart, etc.), try to rehydrate ward_ranking/hotspots/df from
    BigQuery, which /process writes to on every successful run.
    Returns True if state is available (either already cached or just
    loaded from BigQuery), False if there's genuinely no data yet."""
    if "ward_ranking" in _STATE:
        return True
    try:
        client = bq.get_client()
        _STATE["ward_ranking"] = bq.read_ward_ranking(client)
        _STATE["hotspots"] = bq.read_hotspots(client)
        _STATE["df"] = bq.read_complaints(client)
        return True
    except Exception as e:
        print(f"[_ensure_state] could not rehydrate from BigQuery: {e}")
        return False
 
@app.route("/", methods=["GET"])
def dashboard_ui():
    """Serves the static visual dashboard as the landing page — this is
    what the 'Working Prototype Deployed Link' should point to."""
    return send_from_directory(_PROJECT_ROOT, "civicpulse_dashboard.html")
 
@app.route("/process", methods=["POST"])
def process():
    file_path = request.json.get("file_path", "data/complaints_300k.csv")

    if not os.path.isabs(file_path):
        file_path = os.path.join(_PROJECT_ROOT, file_path)

    if not os.path.exists(file_path):
        return jsonify({"error": f"file not found: {file_path}"}), 404

    df, ward_ranking, timings = run_pipeline(file_path)
    hotspots, cluster_timings = find_hotspots(df)
 
    _STATE["df"] = df
    _STATE["ward_ranking"] = ward_ranking
    _STATE["hotspots"] = hotspots
 
    bq_status = "not attempted"
    try:
        bq.load_all(df, ward_ranking, hotspots)
        bq_status = "ok"
    except Exception as e:
        # Don't fail the whole /process call if BigQuery write fails —
        # the dashboard can still use this instance's in-memory _STATE.
        # But log it clearly since it means state won't survive a restart.
        bq_status = f"failed: {e}"
        print(f"[/process] BigQuery write failed: {e}")
 
    return jsonify({
        "message": "processed",
        "pipeline_timings": timings,
        "clustering_timings": cluster_timings,
        "top_wards": ward_ranking.head(5).to_dict("records"),
        "bigquery_write": bq_status,
        "acceleration_note": (
            "This code runs unmodified under `python3 -m cudf.pandas` on a "
            "GPU node — same logic, GPU dataframe execution."
        ),
    })
 
 
@app.route("/integrity", methods=["GET"])
def integrity():
    """Detect gamed/spam complaints and show how much they would have
    distorted the ward ranking if trusted at face value."""
    if not _ensure_state():
        return jsonify({"error": "run /process first"}), 400
 
    scored = score_integrity(_STATE["df"])
    clean_df = scored[~scored["flagged_spam"]]
    ranking_adjusted = aggregate_by_ward(clean_df)
    report = integrity_report(scored, _STATE["ward_ranking"], ranking_adjusted)
 
    _STATE["ward_ranking_adjusted"] = ranking_adjusted
 
    return jsonify({
        "flagged_complaints": int(scored["flagged_spam"].sum()),
        "total_complaints": len(scored),
        "flagged_pct": round(scored["flagged_spam"].mean() * 100, 3),
        "ward_integrity_report": report.to_dict("records"),
    })
 
 
@app.route("/load-bq", methods=["POST"])
def load_bq():
    if "df" not in _STATE:
        return jsonify({"error": "run /process first"}), 400
    try:
        results = bq.load_all(_STATE["df"], _STATE["ward_ranking"], _STATE["hotspots"])
        return jsonify({"message": results})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
 
 
@app.route("/ask", methods=["POST"])
def ask():
    question = request.json.get("question")
    if not _ensure_state():
        return jsonify({"error": "run /process first"}), 400
 
    context = _STATE["ward_ranking"].head(10).to_csv(index=False)
    answer = ask_gemini(question, context)
    return jsonify({"question": question, "answer": answer})
 
 
@app.route("/dashboard", methods=["GET"])
def dashboard():
    if not _ensure_state():
        return jsonify({"error": "run /process first"}), 400
    return jsonify({
        "ward_ranking": _STATE["ward_ranking"].to_dict("records"),
        "hotspots": _STATE["hotspots"].to_dict("records"),
    })
 
 
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
 