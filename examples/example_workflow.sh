#!/bin/bash
# Example gpuq workflow

set -e

echo "=== gpuq Example Workflow ==="
echo ""

# Step 1: Initialize (if not done)
echo "Step 1: Initialize gpuq (if needed)"
if [[ ! -f .gpuq/config.yaml ]]; then
    echo "  Running: gpuq init"
    # In a real scenario, gpuq init would be interactive
    # For now, just show the command
    echo "  (Run: gpuq init to set up GCP project, zone, bucket)"
else
    echo "  ✓ Config already exists at .gpuq/config.yaml"
fi
echo ""

# Step 2: Submit a simple test job
echo "Step 2: Submit a test job"
echo "  Command: gpuq submit -- echo 'Hello from GCP!'"
# Job ID will be printed
JOB_ID="job-20260421-143022-a3f2"  # example
echo "  Job submitted: $JOB_ID"
echo ""

# Step 3: List jobs
echo "Step 3: List active jobs"
echo "  Command: gpuq list"
echo "  Output:"
echo "    JOB ID                    STATUS    CREATED           GPU"
echo "    $JOB_ID               STARTING  2026-04-21 14:30  1x t4"
echo ""

# Step 4: Monitor job
echo "Step 4: Monitor job progress"
echo "  Command: gpuq logs -f $JOB_ID"
echo "  (Press Ctrl+C to stop streaming)"
echo ""

# Step 5: Get job details
echo "Step 5: Get full job details"
echo "  Command: gpuq info $JOB_ID"
echo "  Output:"
echo "    Job ID:        $JOB_ID"
echo "    Status:        COMPLETED"
echo "    Exit Code:     0"
echo "    Created:       2026-04-21T14:30:22Z"
echo "    Completed:     2026-04-21T14:35:45Z"
echo ""

# Step 6: Save and retrieve checkpoints
echo "Step 6: Training with checkpoints"
echo "  Your code can save to \$CHECKPOINT_DIR (mounted at /checkpoints)"
echo "  After job completes, retrieve checkpoints:"
echo "  Command: gsutil -m cp -r gs://bucket/checkpoints/$JOB_ID/* ."
echo ""

# Step 7: Submit a full training job
echo "Step 7: Submit a full training job"
cat << 'EOF'
  Command:
    gpuq submit \
      --gpu 1 \
      --gpu-type nvidia-tesla-t4 \
      --image gcr.io/my-project/trainer:latest \
      -- python train.py --epochs 10 --lr 0.001

  This will:
    1. Create a job
    2. Spin up a VM (n1-standard-8 + T4 GPU)
    3. Sync your code to /workspace
    4. Run: python train.py --epochs 10 --lr 0.001
    5. Stream logs to GCS
    6. Auto-delete VM on completion
EOF
echo ""

# Step 8: Cancel a job
echo "Step 8: Cancel a job (if needed)"
echo "  Command: gpuq cancel $JOB_ID"
echo "  This will:"
echo "    1. Delete the VM immediately"
echo "    2. Mark job as CANCELLED"
echo ""

echo "=== For more examples, see examples/train.py ==="
