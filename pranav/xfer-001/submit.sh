#!/bin/sh
# Submit QAB-XFER-001 to a Nebius serverless job (one L40S, on demand).
# Needs a signed-in nebius CLI, NEBIUS_PROJECT_ID and NEBIUS_SUBNET_ID.
# Extra job.py arguments go in JOB_ARGS, e.g. JOB_ARGS="--splits X --seeds 3 --arms control".
set -e
cd "$(dirname "$0")"
: "${NEBIUS_PROJECT_ID:?set NEBIUS_PROJECT_ID}" "${NEBIUS_SUBNET_ID:?set NEBIUS_SUBNET_ID}"
NAME="${NAME:-qab-xfer-001}"
LIMIT="${LIMIT:-15300}"
J=$(shasum -a 256 xfer/job.py | cut -d' ' -f1)
S=$(shasum -a 256 xfer/splits.py | cut -d' ' -f1)
C=$(shasum -a 256 xfer/control.py | cut -d' ' -f1)
RUN="mkdir -p /w/xfer && cp /tmp/x_init.py /w/xfer/__init__.py && cp /tmp/x_splits.py /w/xfer/splits.py && cp /tmp/x_control.py /w/xfer/control.py && cp /tmp/x_job.py /w/xfer/job.py && cd /w && echo '$J  xfer/job.py' | sha256sum -c - && echo '$S  xfer/splits.py' | sha256sum -c - && echo '$C  xfer/control.py' | sha256sum -c - && exec timeout ${LIMIT}s uv run --no-project --python 3.12 --with numpy==1.26.4 --with torch==2.9.1 --with transformers==5.27.1 --with accelerate==1.12.0 --with peft --with bitsandbytes --with jinja2 python -u xfer/job.py ${JOB_ARGS}"
nebius ai job create \
  --name "$NAME" \
  --parent-id "$NEBIUS_PROJECT_ID" \
  --image ghcr.io/astral-sh/uv@sha256:9aa60c50016c0485636ab9a830246a6ef3399aa4a8bab3d17ef4a2358fba2ca7 \
  --env HF_HUB_DISABLE_PROGRESS_BARS=1 --env HF_HUB_DOWNLOAD_TIMEOUT=120 --env UV_HTTP_TIMEOUT=180 \
  --env TOKENIZERS_PARALLELISM=false --env HF_HUB_DISABLE_TELEMETRY=1 --env HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
  --container-command sh --args "-c \"$RUN\"" \
  --platform gpu-l40s-d --preset 1gpu-16vcpu-96gb --disk-size 250Gi \
  --subnet-id "$NEBIUS_SUBNET_ID" \
  --on-demand \
  --inject-file xfer/__init__.py:/tmp/x_init.py \
  --inject-file xfer/splits.py:/tmp/x_splits.py \
  --inject-file xfer/control.py:/tmp/x_control.py \
  --inject-file xfer/job.py:/tmp/x_job.py \
  --timeout "${TIMEOUT:-4h20m}"
