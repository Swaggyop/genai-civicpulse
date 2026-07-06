"""
CivicPulse — load cleaned, scored complaint data and ward rankings into BigQuery.
 
BigQuery is the "system of record" the dashboard and Gemini Q&A layer both
query against — cheap to store years of complaint history, and fast to
aggregate even as volume grows into the tens of millions of rows.
 
Requires: pip install google-cloud-bigquery --break-system-packages
Auth: gcloud auth application-default login  (or a service-account key)
"""
import os
 
from google.cloud import bigquery
 
PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT", "genai-civicpulse-hackathon")
DATASET_ID = os.environ.get("BQ_DATASET", "civicpulse")
COMPLAINTS_TABLE = "complaints_scored"
WARD_TABLE = "ward_risk_ranking"
HOTSPOT_TABLE = "hotspots"
 
 
def get_client():
    return bigquery.Client(project=PROJECT_ID)
 
 
def ensure_dataset(client):
    ds_ref = bigquery.Dataset(f"{PROJECT_ID}.{DATASET_ID}")
    ds_ref.location = "asia-south1"  # Mumbai region, closest to Vadodara
    client.create_dataset(ds_ref, exists_ok=True)
 
 
def load_dataframe(client, df, table_name, write_disposition="WRITE_TRUNCATE"):
    table_ref = f"{PROJECT_ID}.{DATASET_ID}.{table_name}"
    job_config = bigquery.LoadJobConfig(
        write_disposition=write_disposition,
        autodetect=True,
    )
    job = client.load_table_from_dataframe(df, table_ref, job_config=job_config)
    job.result()
    return f"Loaded {len(df):,} rows into {table_ref}"
 
 
def load_all(complaints_df, ward_ranking_df, hotspots_df):
    client = get_client()
    ensure_dataset(client)
    results = [
        load_dataframe(client, complaints_df, COMPLAINTS_TABLE),
        load_dataframe(client, ward_ranking_df, WARD_TABLE),
        load_dataframe(client, hotspots_df, HOTSPOT_TABLE),
    ]
    return results
 
 
WARD_QUERY_TEMPLATE = f"""
SELECT ward, open_complaints, total_complaints, avg_priority,
       ward_risk_index, waterlogging_share
FROM `{{project}}.{{dataset}}.{WARD_TABLE}`
ORDER BY ward_risk_index DESC
LIMIT {{limit}}
"""
 
 
def read_dataframe(client, table_name):
    """Read an entire table back into a DataFrame. Used to rehydrate
    in-memory state after Cloud Run recycles/restarts the container."""
    table_ref = f"{PROJECT_ID}.{DATASET_ID}.{table_name}"
    return client.list_rows(table_ref).to_dataframe()
 
 
def read_ward_ranking(client=None):
    client = client or get_client()
    return read_dataframe(client, WARD_TABLE)
 
 
def read_hotspots(client=None):
    client = client or get_client()
    return read_dataframe(client, HOTSPOT_TABLE)
 
 
def read_complaints(client=None):
    client = client or get_client()
    return read_dataframe(client, COMPLAINTS_TABLE)
 
 
if __name__ == "__main__":
    print("This module is imported by app/main.py — see README for the")
    print("gcloud setup steps required before running a real load.")
 