# PyTorch Training on gpuq — Complete Tutorial

This tutorial shows how to run a simple PyTorch CNN on MNIST using gpuq and a single GPU.

## What We'll Do

1. Build a Docker image with PyTorch
2. Create a simple CNN training script
3. Initialize gpuq
4. Submit the training job to GCP
5. Monitor training in real-time
6. Retrieve results

**Total training time**: ~3-5 minutes on Tesla T4 GPU
**Cost**: ~$0.01 (n1-standard-8 + T4 GPU for 5 min)

---

## Step 1: Setup gpuq (5 Minutes)

```bash
cd gpuq
pip install -e .
gpuq init
```

This setup process:
- ✅ Auto-detects your GCP project ID
- ✅ Auto-generates bucket name (from dir name + username)
- ✅ Creates project-local config (.gpuq/config.yaml)
- ✅ Generates global SSH keys (~/.gpuq/id_rsa)

**That's it! No manual configuration needed.**

Verify setup:
```bash
cat .gpuq/config.yaml    # Should show your project config
gpuq --help              # Should work
```

---

## Step 2: Docker Image

### Option A: Use Pre-built PyTorch Image (Recommended)

We'll use PyTorch's official image (already has CUDA 12.1):

```bash
# PyTorch's official image
IMAGE="pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel"
```

It's already set as default in your config!

### Option B: Build Custom Image (Optional)

If you want to pre-install extra packages:

```bash
# Build custom image
docker build -t gcr.io/YOUR_PROJECT/pytorch-mnist:v1 -f examples/Dockerfile.pytorch .

# Push to Google Container Registry
gcloud auth configure-docker
docker push gcr.io/YOUR_PROJECT/pytorch-mnist:v1

# Use it
gpuq submit --image gcr.io/YOUR_PROJECT/pytorch-mnist:v1 -- python train_mnist.py
```

**For this tutorial, we'll use the official PyTorch image (no build needed).**

---

## Step 3: Create Training Script

Create a file `train_mnist.py` in your working directory:

```python
#!/usr/bin/env python3
"""
Simple CNN training on MNIST using PyTorch.
Demonstrates:
- GPU usage (auto-detect CUDA)
- Checkpoint saving to /checkpoints
- Progress logging
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import time
from pathlib import Path


class SimpleCNN(nn.Module):
    """Simple CNN for MNIST classification."""
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5)
        self.fc1 = nn.Linear(64 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, 10)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(-1, 64 * 4 * 4)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


def train_epoch(model, device, train_loader, optimizer, criterion):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, predicted = torch.max(output.data, 1)
        correct += (predicted == target).sum().item()
        total += target.size(0)

        if (batch_idx + 1) % 100 == 0:
            print(f"  Batch {batch_idx + 1}/469 | Loss: {loss.item():.4f}")

    avg_loss = total_loss / len(train_loader)
    accuracy = 100 * correct / total
    return avg_loss, accuracy


def validate(model, device, val_loader, criterion):
    """Validate the model."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)

            total_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            correct += (predicted == target).sum().item()
            total += target.size(0)

    avg_loss = total_loss / len(val_loader)
    accuracy = 100 * correct / total
    return avg_loss, accuracy


def main():
    # Config
    batch_size = 128
    epochs = 3
    learning_rate = 0.001
    seed = 42

    # Environment
    job_id = os.environ.get("JOB_ID", "local-test")
    checkpoint_dir = os.environ.get("CHECKPOINT_DIR", "./checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{job_id}] Using device: {device}")
    if device.type == "cuda":
        print(f"       GPU: {torch.cuda.get_device_name(0)}")
        print(f"       CUDA: {torch.version.cuda}")

    # Reproducibility
    torch.manual_seed(seed)

    # Data
    print(f"\n[{job_id}] Loading MNIST dataset...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST("./data", train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST("./data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    print(f"       Train samples: {len(train_dataset)}")
    print(f"       Test samples: {len(test_dataset)}")

    # Model
    print(f"\n[{job_id}] Creating model...")
    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    print(f"       Model: SimpleCNN")
    print(f"       Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Training
    print(f"\n[{job_id}] Starting training...")
    start_time = time.time()

    best_val_acc = 0

    for epoch in range(epochs):
        epoch_start = time.time()

        # Train
        train_loss, train_acc = train_epoch(model, device, train_loader, optimizer, criterion)

        # Validate
        val_loss, val_acc = validate(model, device, test_loader, criterion)

        epoch_time = time.time() - epoch_start

        print(f"\nEpoch {epoch + 1}/{epochs} ({epoch_time:.1f}s)")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")

        # Save checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint_path = os.path.join(checkpoint_dir, f"best_model.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }, checkpoint_path)
            print(f"  Checkpoint saved: {checkpoint_path}")

    # Summary
    total_time = time.time() - start_time
    print(f"\n[{job_id}] Training complete!")
    print(f"       Total time: {total_time:.1f}s")
    print(f"       Best val accuracy: {best_val_acc:.2f}%")
    print(f"       Checkpoints saved to: {checkpoint_dir}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
```

Save this as `train_mnist.py` in your working directory.

---

## Step 4: Test Locally (Optional)

Before submitting to GCP, test locally:

```bash
python train_mnist.py
```

This should download MNIST and train for 3 epochs (~1-2 min on CPU, ~30s on GPU).

---

## Step 5: Submit to GCP

### Simple Submission (Everything Already Configured)

```bash
# Uses defaults from .gpuq/config.yaml
gpuq submit --gpu 1 -- python train_mnist.py
```

Or with options:

```bash
gpuq submit \
  --gpu 1 \
  --gpu-type nvidia-tesla-t4 \
  --machine-type n1-standard-8 \
  -- python train_mnist.py
```

This outputs:
```
Submitting job job-20260421-153500-x7f2...
Creating VM gpuq-job-20260421-153500-x7f2 (n1-standard-8, 1x nvidia-tesla-t4)...
Waiting for VM to be ready for SSH...
VM IP: 35.192.x.x. Waiting for SSH...
Syncing /Users/you/project to VM...
Signaling rsync complete...
Job job-20260421-153500-x7f2 submitted successfully.
  VM:     gpuq-job-20260421-153500-x7f2
  Image:  pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel
  GPUs:   1x nvidia-tesla-t4
  Logs:   gpuq logs job-20260421-153500-x7f2
  Info:   gpuq info job-20260421-153500-x7f2
```

**Save the job ID**: `job-20260421-153500-x7f2`

---

## Step 6: Monitor the Job

### Check Status

```bash
gpuq list
```

Output:
```
JOB ID                         STATUS       CREATED              GPU                 IMAGE
─────────────────────────────────────────────────────────────────────────────────────────
job-20260421-153500-x7f2       STARTING     2026-04-21 15:35     1x t4              pytorch:2.1.0-...
```

### Stream Logs in Real-Time

```bash
gpuq logs -f job-20260421-153500-x7f2
```

Output (live):
```
[gpuq] Startup script beginning at Tue Apr 21 15:35:22 UTC 2026
[gpuq] Job ID: job-20260421-153500-x7f2
[gpuq] Bucket: my-gpuq-bucket
[gpuq] Image: pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel
[gpuq] Installing system packages...
[gpuq] Creating gpuq_runner user...
[gpuq] Mounting GCS bucket for checkpoints...
[gpuq] Waiting for rsync-ready signal from local machine...
[gpuq] rsync-ready signal received.
[gpuq] Configuring Docker authentication...
[gpuq] Pulling Docker image: pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel
[gpuq] Starting Docker container...
[job-20260421-153500-x7f2] Using device: cuda
       GPU: NVIDIA Tesla T4
       CUDA: 12.1

[job-20260421-153500-x7f2] Loading MNIST dataset...
       Train samples: 60000
       Test samples: 10000

[job-20260421-153500-x7f2] Creating model...
       Model: SimpleCNN
       Parameters: 100,490

[job-20260421-153500-x7f2] Starting training...
  Batch 100/469 | Loss: 0.0856
  Batch 200/469 | Loss: 0.0621
  Batch 300/469 | Loss: 0.0734
  Batch 400/469 | Loss: 0.0523

Epoch 1/3 (42.3s)
  Train Loss: 0.1234 | Train Acc: 96.25%
  Val Loss:   0.0856 | Val Acc:   97.12%
  Checkpoint saved: /checkpoints/best_model.pt

  Batch 100/469 | Loss: 0.0512
  Batch 200/469 | Loss: 0.0634
  ...
```

Press `Ctrl+C` to stop streaming (job continues running).

### Check Job Info Anytime

```bash
gpuq info job-20260421-153500-x7f2
```

Output:
```
  Job ID:        job-20260421-153500-x7f2
  Status:        RUNNING
  Created:       2026-04-21T15:35:22Z
  Started:       2026-04-21T15:36:15Z
  Completed:     —
  Exit Code:     —
  Image:         pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel
  Command:       python train_mnist.py
  GPUs:          1x nvidia-tesla-t4
  Machine Type:  n1-standard-8
  VM Name:       gpuq-job-20260421-153500-x7f2
  Zone:          us-central1-a
  Submitted By:  user@macbook
```

---

## Step 7: After Job Completes

### Check Final Status

```bash
gpuq list
```

Output:
```
JOB ID                         STATUS       CREATED              GPU
─────────────────────────────────────────────────────────────────────────
job-20260421-153500-x7f2       COMPLETED    2026-04-21 15:35     1x t4
```

### View Final Logs

```bash
gpuq logs job-20260421-153500-x7f2
```

Scroll to the end to see final output:
```
[job-20260421-153500-x7f2] Training complete!
       Total time: 152.4s
       Best val accuracy: 98.45%
       Checkpoints saved to: /checkpoints
```

### Download Checkpoints

The trained model was saved to GCS at:
```
gs://my-gpuq-bucket/checkpoints/job-20260421-153500-x7f2/best_model.pt
```

Download it:
```bash
# Download to current directory
gsutil cp gs://my-gpuq-bucket/checkpoints/job-20260421-153500-x7f2/best_model.pt .

# Or download all checkpoints
gsutil -m cp -r gs://my-gpuq-bucket/checkpoints/job-20260421-153500-x7f2/* ./checkpoints/
```

Load and use in your code:
```python
import torch

# Load checkpoint
checkpoint = torch.load("best_model.pt")
model.load_state_dict(checkpoint["model_state_dict"])

# Access training info
print(f"Trained for {checkpoint['epoch'] + 1} epochs")
print(f"Best validation accuracy: {checkpoint['val_acc']:.2f}%")
```

---

## Step 8: Cleanup

The VM **automatically deleted itself** after the job completed (cost = 0 for idle time).

To verify no VMs are running:
```bash
gcloud compute instances list --filter="status=RUNNING"
```

Should be empty (or show only other instances).

---

## Complete Workflow Summary

```bash
# 1. One-time setup
gpuq init

# 2. Create training script (train_mnist.py)
# ... (see Step 3 above)

# 3. Submit job
JOB_ID=$(gpuq submit \
  --gpu 1 \
  --image pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel \
  -- python train_mnist.py | grep "submitted successfully" | awk '{print $2}')

# 4. Monitor
gpuq logs -f $JOB_ID

# 5. Check status
gpuq list

# 6. After completion
gpuq info $JOB_ID
gsutil cp gs://my-gpuq-bucket/checkpoints/$JOB_ID/* ./
```

---

## Cost Breakdown

| Item | Cost | Notes |
|------|------|-------|
| n1-standard-8 VM (5 min) | ~$0.006 | Compute Engine pricing |
| Tesla T4 GPU (5 min) | ~$0.006 | GPU accelerator pricing |
| GCS logs (~50 MB) | <$0.001 | 50 MB × $0.02/GB |
| GCS checkpoint (~1 MB) | <$0.001 | Small model file |
| **Total** | **~$0.01** | Per job (training + storage) |

---

## Tips & Tricks

### 1. Use Different GPU Types

Tesla T4 (cheap, great for training):
```bash
gpuq submit --gpu 1 --gpu-type nvidia-tesla-t4 -- python train_mnist.py
```

Tesla V100 (faster, more expensive):
```bash
gpuq submit --gpu 1 --gpu-type nvidia-tesla-v100 -- python train_mnist.py
```

A100 (fastest, very expensive):
```bash
gpuq submit --gpu 1 --gpu-type nvidia-a100-80gb -- python train_mnist.py
```

### 2. Multi-GPU Training

```bash
gpuq submit --gpu 2 -- python train_mnist_distributed.py
```

(Requires your code to support `torch.nn.DataParallel` or `DistributedDataParallel`)

### 3. Custom Docker Image

If you want pre-installed packages:

```dockerfile
FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel

RUN pip install --no-cache-dir \
    tensorboard \
    wandb \
    pytorch-lightning

WORKDIR /workspace
```

Build and push:
```bash
docker build -t gcr.io/YOUR_PROJECT/pytorch-custom:v1 .
gcloud auth configure-docker
docker push gcr.io/YOUR_PROJECT/pytorch-custom:v1

# Use it
gpuq submit --image gcr.io/YOUR_PROJECT/pytorch-custom:v1 -- python train.py
```

### 4. Resume Training from Checkpoint

```python
# Load checkpoint from previous run
checkpoint = torch.load("/checkpoints/best_model.pt")
model.load_state_dict(checkpoint["model_state_dict"])
optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
start_epoch = checkpoint["epoch"] + 1

# Continue training from epoch N
for epoch in range(start_epoch, epochs):
    ...
```

### 5. Hyperparameter Sweeps

```bash
for lr in 0.001 0.01 0.1; do
  for batch_size in 32 64 128; do
    gpuq submit -- python train.py --lr $lr --batch-size $batch_size
  done
done

# Check all jobs
gpuq list --all
```

### 6. Integration with Weights & Biases

Log to W&B for tracking experiments:

```python
import wandb

wandb.init(project="mnist-training", name=os.environ["JOB_ID"])
wandb.log({"train_loss": train_loss, "val_accuracy": val_acc})
```

---

## Troubleshooting

### Issue: "Job stuck in SYNCING"
**Cause**: rsync timeout (large repo, slow connection)
**Fix**:
```bash
# Cancel and try with smaller directory
gpuq cancel <job-id>
gpuq submit --source-dir ./data -- python train.py
```

### Issue: "Docker pull timeout"
**Cause**: Image too large or slow network
**Fix**:
```bash
# Use lighter image or build custom one with just needed packages
gpuq submit --image pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime -- python train.py
```
(Use `-runtime` instead of `-devel` to save ~2 GB)

### Issue: "CUDA out of memory"
**Cause**: GPU memory insufficient (batch size too large)
**Fix**:
```bash
# Reduce batch size
gpuq submit -- python train.py --batch-size 32
```

### Issue: "VM failed to start"
**Cause**: Quota exceeded, region unavailable, etc.
**Fix**:
```bash
# Check startup logs
gpuq logs --startup <job-id>

# Try different zone
gpuq init  # Change zone to us-west1-b or us-east1-c
```

---

## Next Steps

1. **Run the tutorial**: Follow steps 1-7 above
2. **Customize**: Modify `train_mnist.py` for your own data/model
3. **Scale up**: Try multi-GPU training or hyperparameter sweeps
4. **Integrate**: Add W&B, Tensorboard, or other tracking
5. **Automate**: Wrap in a shell script or Python loop for multiple runs

Enjoy GPU training on GCP! 🚀
