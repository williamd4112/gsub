#!/bin/bash
# Quick start script for PyTorch MNIST training on gpuq
#
# This script demonstrates the entire workflow:
# 1. Initialize gpuq
# 2. Submit a training job
# 3. Monitor progress
# 4. Download results

set -e

echo "==============================================="
echo "PyTorch MNIST Training on gpuq"
echo "==============================================="
echo ""

# Color codes
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Step 1: Check if gpuq is installed
echo -e "${BLUE}Step 1: Checking gpuq installation${NC}"
if ! command -v gpuq &> /dev/null; then
    echo "❌ gpuq not found. Installing..."
    pip install -e ..
    echo "✓ gpuq installed"
else
    echo "✓ gpuq found"
fi
echo ""

# Step 2: Check if config exists
echo -e "${BLUE}Step 2: Checking gpuq configuration${NC}"
if [ ! -f .gpuq/config.yaml ]; then
    echo "ℹ Config not found. Running gpuq init..."
    gpuq init
else
    echo "✓ Config found at .gpuq/config.yaml"
    echo "  Project: $(grep project .gpuq/config.yaml | awk '{print $2}')"
    echo "  Zone: $(grep zone .gpuq/config.yaml | awk '{print $2}')"
    echo "  Bucket: $(grep bucket .gpuq/config.yaml | awk '{print $2}')"
fi
echo ""

# Step 3: Check for training script
echo -e "${BLUE}Step 3: Checking training script${NC}"
if [ ! -f train_mnist.py ]; then
    echo "ℹ Copying train_mnist.py to current directory..."
    cp examples/train_mnist.py .
    echo "✓ train_mnist.py ready"
else
    echo "✓ train_mnist.py found"
fi
echo ""

# Step 4: Test locally (optional)
echo -e "${BLUE}Step 4: Local test (optional)${NC}"
read -p "Run local test first? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Running local test (CPU, will take ~2 min)..."
    python train_mnist.py --epochs 1
    echo "✓ Local test passed"
else
    echo "⊘ Skipping local test"
fi
echo ""

# Step 5: Submit job
echo -e "${BLUE}Step 5: Submitting job to GCP${NC}"
echo "Submitting training job..."
echo ""

JOB_OUTPUT=$(gpuq submit \
    --gpu 1 \
    --gpu-type nvidia-tesla-t4 \
    --machine-type n1-standard-8 \
    --image pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel \
    -- python train_mnist.py 2>&1)

# Extract job ID (look for pattern in output)
JOB_ID=$(echo "$JOB_OUTPUT" | grep -o 'job-[a-zA-Z0-9-]*' | head -1)

if [ -z "$JOB_ID" ]; then
    echo "❌ Failed to submit job"
    echo "$JOB_OUTPUT"
    exit 1
fi

echo "$JOB_OUTPUT"
echo ""
echo -e "${GREEN}✓ Job submitted: $JOB_ID${NC}"
echo ""

# Step 6: Monitor
echo -e "${BLUE}Step 6: Monitoring job${NC}"
echo "Job status:"
gpuq info $JOB_ID
echo ""

echo "Streaming logs (Ctrl+C to stop, job will continue):"
echo "Command: gpuq logs -f $JOB_ID"
echo ""
read -p "Stream logs now? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    gpuq logs -f $JOB_ID || true
else
    echo "You can stream logs later with: gpuq logs -f $JOB_ID"
fi
echo ""

# Step 7: Show next steps
echo -e "${BLUE}Step 7: Next steps${NC}"
echo "While the job is running:"
echo "  • Check status: gpuq list"
echo "  • Monitor logs: gpuq logs -f $JOB_ID"
echo "  • Get details: gpuq info $JOB_ID"
echo "  • Cancel job: gpuq cancel $JOB_ID"
echo ""
echo "After job completes (status = COMPLETED):"
echo "  • Download checkpoint:"
echo "    gsutil cp gs://\$(grep bucket .gpuq/config.yaml | awk '{print \$2}')/checkpoints/$JOB_ID/best_model.pt ."
echo ""
echo -e "${GREEN}Tutorial complete!${NC}"
echo "For more details, see pytorch_tutorial.md"
