  # CivicPulse — GPU-ready container
# Base image includes CUDA runtime so RAPIDS cuDF/cuML can use the GPU
# when this is deployed on a Cloud Run GPU instance or a GKE GPU node pool.
# CivicPulse — GPU-ready container
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

WORKDIR /srv

RUN apt-get update && apt-get install -y \
    python3.10 python3-pip \
    && rm -rf /var/lib/apt/lists/*

COPY app/requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

RUN pip3 install --no-cache-dir \
    --extra-index-url=https://pypi.nvidia.com \
    cudf-cu12 cuml-cu12 || echo "RAPIDS install skipped (no matching wheel) — CPU fallback active"

COPY . .

WORKDIR /srv/app

EXPOSE 8080
CMD ["gunicorn", "--bind", "0.0.0.0:8080", "--workers", "1", "--timeout", "120", "main:app"]