#!/usr/bin/env bash
# gpuq VM entrypoint script
# Injected via --metadata-from-file=startup-script at VM creation time.
# Environment variables are passed via instance metadata.
set -euo pipefail

LOG_FILE="/tmp/gpuq-startup.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "[gpuq] Startup script beginning at $(date -u)"

# ── 1. Read job parameters from instance metadata ──────────────────────────
METADATA_URL="http://metadata.google.internal/computeMetadata/v1/instance/attributes"
curl_meta() {
    curl -sf -H "Metadata-Flavor: Google" "${METADATA_URL}/$1"
}

JOB_ID=$(curl_meta job-id)
BUCKET=$(curl_meta bucket)
IMAGE=$(curl_meta docker-image)
COMMAND_B64=$(curl_meta command-b64)
REMOTE_CODE_DIR=$(curl_meta code-dir)
GCS_CHECKPOINT_MOUNT="/mnt/checkpoints"
GCS_JOB_CHECKPOINT_DIR="${GCS_CHECKPOINT_MOUNT}/${JOB_ID}"

# Export for use in Python subprocesses
export JOB_ID BUCKET IMAGE COMMAND_B64 REMOTE_CODE_DIR

echo "[gpuq] Job ID: ${JOB_ID}"
echo "[gpuq] Bucket: ${BUCKET}"
echo "[gpuq] Image: ${IMAGE}"

# ── 2. Update status helper functions ──────────────────────────────────────
update_status() {
    local status="$1"
    local exit_code="${2:-}"
    local error_msg="${3:-}"
    local now
    now=$(date -u +"%Y-%m-%dT%H:%M:%SZ")

    local tmp_json="/tmp/job-${JOB_ID}.json"
    gsutil cp "gs://${BUCKET}/jobs/${JOB_ID}/job.json" "${tmp_json}" 2>/dev/null || true

    if [[ -f "${tmp_json}" ]]; then
        python3 > "${tmp_json}.new" << 'PYEOF'
import json
import sys
import os

tmp_json = os.environ['tmp_json']
status = os.environ['status']
exit_code = os.environ.get('exit_code', '')
error_msg = os.environ.get('error_msg', '')
now = os.environ['now']

with open(tmp_json) as f:
    d = json.load(f)

d['status'] = status
d['updated_at'] = now

if status == 'RUNNING':
    d['started_at'] = now
if status in ('COMPLETED', 'FAILED', 'CANCELLED'):
    d['completed_at'] = now
if exit_code:
    d['exit_code'] = int(exit_code)
if error_msg:
    d['error_message'] = error_msg

print(json.dumps(d, indent=2))
PYEOF
        mv "${tmp_json}.new" "${tmp_json}"
        gsutil -q cp "${tmp_json}" "gs://${BUCKET}/jobs/${JOB_ID}/job.json"
    fi
}

upload_startup_log() {
    gsutil -q cp "${LOG_FILE}" \
        "gs://${BUCKET}/jobs/${JOB_ID}/logs/startup.log" || true
}

get_gcp_zone() {
    curl -sf -H "Metadata-Flavor: Google" \
        "http://metadata.google.internal/computeMetadata/v1/instance/zone" \
        | awk -F/ '{print $NF}'
}

get_vm_name() {
    curl -sf -H "Metadata-Flavor: Google" \
        "http://metadata.google.internal/computeMetadata/v1/instance/name"
}

get_project() {
    curl -sf -H "Metadata-Flavor: Google" \
        "http://metadata.google.internal/computeMetadata/v1/project/project-id"
}

self_delete_vm() {
    local ZONE PROJECT VM_NAME
    ZONE=$(get_gcp_zone)
    VM_NAME=$(get_vm_name)
    PROJECT=$(get_project)
    nohup gcloud compute instances delete "${VM_NAME}" \
        --zone="${ZONE}" --project="${PROJECT}" --quiet &
}

# Trap for cleanup on any error
cleanup_on_error() {
    local exit_code=$?
    echo "[gpuq] Script failed with exit code ${exit_code}"
    update_status "FAILED" "${exit_code}" "Startup script error"
    upload_startup_log
    echo "[gpuq] ERROR: Script failed but NOT self-deleting (DEBUG MODE)"
    # self_delete_vm  # DISABLED for debugging
    exit ${exit_code}
}
trap cleanup_on_error ERR

# Export for Python subprocess
export tmp_json="/tmp/job-${JOB_ID}.json"
export status="STARTING"
export exit_code=""
export error_msg=""
export now=$(date -u +"%Y-%m-%dT%H:%M:%SZ")

update_status "STARTING"

# ── 3. Install dependencies ────────────────────────────────────────────────
echo "[gpuq] Installing system packages..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq

# Add gcsfuse repository
echo "[gpuq] Adding gcsfuse repository..."
DISTRO=$(lsb_release -cs)
echo "deb https://packages.cloud.google.com/apt gcsfuse-${DISTRO} main" | \
    tee /etc/apt/sources.list.d/gcsfuse.list > /dev/null
curl -fsSL https://packages.cloud.google.com/apt/doc/apt-key.gpg | apt-key add - 2>/dev/null || true
apt-get update -qq

apt-get install -y -qq \
    docker.io \
    gcsfuse \
    rsync \
    curl \
    gnupg \
    lsb-release \
    python3 \
    python3-pip \
    git

# gcloud is pre-installed on GCP VMs, but check just in case
if ! command -v gcloud &>/dev/null; then
    curl -fsSL https://packages.cloud.google.com/apt/doc/apt-key.gpg \
        | gpg --dearmor -o /usr/share/keyrings/cloud.google.gpg
    echo "deb [signed-by=/usr/share/keyrings/cloud.google.gpg] \
        https://packages.cloud.google.com/apt cloud-sdk main" \
        > /etc/apt/sources.list.d/google-cloud-sdk.list
    apt-get update -qq && apt-get install -y -qq google-cloud-cli
fi

# Check for GPU
GPU_COUNT=$(curl_meta gpu-count 2>/dev/null || echo "0")
export GPU_COUNT
if [[ "${GPU_COUNT}" -gt 0 ]]; then
    echo "[gpuq] GPU VM detected (${GPU_COUNT} GPUs), verifying NVIDIA drivers..."
    if ! command -v nvidia-smi &>/dev/null; then
        echo "[gpuq] WARNING: nvidia-smi not found. Using Deep Learning VM image is recommended."
    else
        nvidia-smi
    fi
fi

# ── 4. Create SSH user for rsync ───────────────────────────────────────────
echo "[gpuq] Creating gpuq_runner user..."
useradd -m -s /bin/bash gpuq_runner || true
mkdir -p /home/gpuq_runner/.ssh
chmod 700 /home/gpuq_runner/.ssh

echo "[gpuq] Setting up SSH key for gpuq_runner..."
SSH_PUB_KEY_B64=$(curl_meta ssh-pubkey-b64)
echo "[gpuq] SSH key (base64, first 50 chars): ${SSH_PUB_KEY_B64:0:50}"

if [[ -z "${SSH_PUB_KEY_B64}" ]]; then
    echo "[gpuq] ERROR: SSH key base64 is empty!"
else
    SSH_PUB_KEY=$(echo "${SSH_PUB_KEY_B64}" | base64 -d)
    if [[ -z "${SSH_PUB_KEY}" ]]; then
        echo "[gpuq] ERROR: Failed to decode SSH key!"
    else
        echo "[gpuq] SSH key decoded successfully (length: ${#SSH_PUB_KEY})"
        echo "${SSH_PUB_KEY}" > /home/gpuq_runner/.ssh/authorized_keys
        chmod 600 /home/gpuq_runner/.ssh/authorized_keys
        chown -R gpuq_runner:gpuq_runner /home/gpuq_runner/.ssh
        echo "[gpuq] SSH key written to /home/gpuq_runner/.ssh/authorized_keys"
    fi
fi

mkdir -p "${REMOTE_CODE_DIR}"
chown gpuq_runner:gpuq_runner "${REMOTE_CODE_DIR}"

# ── 5. Mount GCS checkpoint bucket via gcsfuse ─────────────────────────────
echo "[gpuq] Mounting GCS bucket for checkpoints..."
mkdir -p "${GCS_CHECKPOINT_MOUNT}"
gcsfuse \
    --implicit-dirs \
    --key-file="" \
    --stat-cache-ttl=10s \
    --type-cache-ttl=10s \
    "${BUCKET}" "${GCS_CHECKPOINT_MOUNT}"

mkdir -p "${GCS_JOB_CHECKPOINT_DIR}"

export status="SYNCING"
update_status "SYNCING"
upload_startup_log

# ── 6. Wait for rsync to complete ──────────────────────────────────────────
echo "[gpuq] Waiting for rsync-ready signal from local machine..."
RSYNC_READY_PATH="gs://${BUCKET}/jobs/${JOB_ID}/rsync-ready"
WAIT_TIMEOUT=600
WAIT_START=$(date +%s)

while true; do
    if gsutil -q stat "${RSYNC_READY_PATH}" 2>/dev/null; then
        echo "[gpuq] rsync-ready signal received."
        break
    fi
    now=$(date +%s)
    elapsed=$((now - WAIT_START))
    if [[ ${elapsed} -gt ${WAIT_TIMEOUT} ]]; then
        echo "[gpuq] Timed out waiting for rsync-ready after ${WAIT_TIMEOUT}s"
        exit 1
    fi
    echo "[gpuq] Still waiting for rsync... (${elapsed}s elapsed)"
    sleep 5
done

upload_startup_log

# ── 7. Configure Docker authentication ─────────────────────────────────────
echo "[gpuq] Configuring Docker authentication..."
gcloud auth configure-docker --quiet 2>/dev/null || true
gcloud auth configure-docker us-docker.pkg.dev --quiet 2>/dev/null || true

# ── 8. Pull the Docker image ───────────────────────────────────────────────
echo "[gpuq] Pulling Docker image: ${IMAGE}"
docker pull "${IMAGE}"

# ── 9. Decode and run the command ──────────────────────────────────────────
echo "[gpuq] Decoding command..."
COMMAND_JSON=$(echo "${COMMAND_B64}" | base64 -d)
echo "[gpuq] Command: ${COMMAND_JSON}"

export status="RUNNING"
update_status "RUNNING"
upload_startup_log

# ── 10. Run Docker container ───────────────────────────────────────────────
echo "[gpuq] Starting Docker container..."
CONTAINER_LOG="/tmp/container.log"

# Build docker run command
DOCKER_ARGS=(
    docker run
    --rm
    --name "gpuq-container"
    -v "${REMOTE_CODE_DIR}:/workspace"
    -v "${GCS_JOB_CHECKPOINT_DIR}:/checkpoints"
    -w "/workspace"
    -e "JOB_ID=${JOB_ID}"
    -e "CHECKPOINT_DIR=/checkpoints"
    -e "GPUQ_BUCKET=${BUCKET}"
)

if [[ "${GPU_COUNT}" -gt 0 ]]; then
    DOCKER_ARGS+=(--gpus all)
fi

DOCKER_ARGS+=("${IMAGE}")

# Parse command from JSON and append
python3 > /tmp/cmd_args.txt << 'PYEOF'
import json, base64, os
cmd_b64 = os.environ['COMMAND_B64']
cmd_json = base64.b64decode(cmd_b64).decode()
cmd = json.loads(cmd_json)
for arg in cmd:
    print(arg)
PYEOF

readarray -t CMD < /tmp/cmd_args.txt
DOCKER_ARGS+=("${CMD[@]}")

# Run container with log tee
"${DOCKER_ARGS[@]}" 2>&1 | tee "${CONTAINER_LOG}" &
DOCKER_PID=$!

# Background: upload container log every 10 seconds
(
    while kill -0 "${DOCKER_PID}" 2>/dev/null; do
        gsutil -q cp "${CONTAINER_LOG}" \
            "gs://${BUCKET}/jobs/${JOB_ID}/logs/container.log" || true
        sleep 10
    done
) &
LOG_UPLOADER_PID=$!

# Wait for docker to finish
wait "${DOCKER_PID}"
DOCKER_EXIT=$?

# Final log upload
kill "${LOG_UPLOADER_PID}" 2>/dev/null || true
wait "${LOG_UPLOADER_PID}" 2>/dev/null || true
gsutil -q cp "${CONTAINER_LOG}" \
    "gs://${BUCKET}/jobs/${JOB_ID}/logs/container.log" || true
upload_startup_log

# Fix permissions on checkpoint files (Docker runs as root, may create files with restrictive perms)
if [[ -d "${GCS_JOB_CHECKPOINT_DIR}" ]]; then
    echo "[gpuq] Fixing permissions on checkpoint files..."
    chmod -R 755 "${GCS_JOB_CHECKPOINT_DIR}" 2>/dev/null || true

    # Explicitly upload checkpoint files to GCS (gcsfuse may not flush in time)
    echo "[gpuq] Uploading checkpoint files to GCS..."
    find "${GCS_JOB_CHECKPOINT_DIR}" -type f | while read -r file; do
        gsutil -q cp "${file}" "gs://${BUCKET}/checkpoints/${JOB_ID}/" 2>/dev/null || true
    done
fi

# Flush filesystem cache to ensure gcsfuse writes are persisted
echo "[gpuq] Flushing filesystem cache..."
sync
sleep 3

# ── 11. Update final status ────────────────────────────────────────────────
export exit_code="${DOCKER_EXIT}"
if [[ ${DOCKER_EXIT} -eq 0 ]]; then
    echo "[gpuq] Job completed successfully."
    export status="COMPLETED"
    update_status "COMPLETED" "0"
else
    echo "[gpuq] Job failed with exit code ${DOCKER_EXIT}."
    export status="FAILED"
    export error_msg="Container exited with code ${DOCKER_EXIT}"
    update_status "FAILED" "${DOCKER_EXIT}" "Container exited with code ${DOCKER_EXIT}"
fi

# ── 12. Self-delete VM ─────────────────────────────────────────────────────
echo "[gpuq] SKIPPING self-delete (DEBUG MODE - VM will remain for inspection)..."
# self_delete_vm  # DISABLED for debugging

echo "[gpuq] Done."
