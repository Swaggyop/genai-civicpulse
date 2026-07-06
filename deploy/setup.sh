#!/bin/bash
# CivicPulse — Google Cloud setup and deployment
set -e

PROJECT_ID="your-project-id"
REGION="asia-south1"          # Mumbai — lowest latency to Vadodara
BUCKET="civicpulse-data-${PROJECT_ID}"
DATASET="civicpulse"

echo "1) Enabling required APIs..."
gcloud config set project "$PROJECT_ID"
gcloud services enable \
  storage.googleapis.com \
  bigquery.googleapis.com \
  run.googleapis.com \
  aiplatform.googleapis.com \
  container.googleapis.com

echo "2) Creating Cloud Storage bucket for raw complaint CSV/JSON drops..."
gsutil mb -p "$PROJECT_ID" -l "$REGION" "gs://${BUCKET}" || true

echo "3) Creating BigQuery dataset..."
bq --location="$REGION" mk --dataset "${PROJECT_ID}:${DATASET}" || true

echo "4) Service account for the app..."
gcloud iam service-accounts create civicpulse-sa \
  --display-name="CivicPulse Service Account" || true

for ROLE in roles/storage.objectAdmin roles/bigquery.dataEditor roles/bigquery.jobUser roles/aiplatform.user; do
  gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member="serviceAccount:civicpulse-sa@${PROJECT_ID}.iam.gserviceaccount.com" \
    --role="$ROLE"
done

echo "5) Deploy to Cloud Run WITHOUT GPU (baseline / CPU pandas path)..."
echo "   gcloud run deploy civicpulse \\"
echo "     --source ./app --region $REGION --platform managed \\"
echo "     --allow-unauthenticated \\"
echo "     --service-account civicpulse-sa@${PROJECT_ID}.iam.gserviceaccount.com \\"
echo "     --set-env-vars GOOGLE_CLOUD_PROJECT=$PROJECT_ID,BQ_DATASET=$DATASET"

echo ""
echo "6) Deploy to Cloud Run WITH an NVIDIA GPU (accelerated path):"
echo "   gcloud run deploy civicpulse-gpu \\"
echo "     --source ./app --region $REGION --platform managed \\"
echo "     --gpu 1 --gpu-type nvidia-l4 \\"
echo "     --allow-unauthenticated \\"
echo "     --service-account civicpulse-sa@${PROJECT_ID}.iam.gserviceaccount.com \\"
echo "     --set-env-vars GOOGLE_CLOUD_PROJECT=$PROJECT_ID,BQ_DATASET=$DATASET"

echo ""
echo "Setup complete. See README.md for the full checklist and GKE alternative."
