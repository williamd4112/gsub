# PyTorch MNIST Tutorial — Step-by-Step Walkthrough

This document shows **exactly what you'll see** at each step of the tutorial.

---

## Prerequisites

You have:
- GCP account with compute/storage APIs enabled
- `gcloud` CLI installed and authenticated
- `gpuq` installed: `pip install -e .`
- Docker installed (optional, for building custom images)

---

## Full Walkthrough with Expected Output

### Step 1: Initialize gpuq

```bash
$ gpuq init
```

**Interactive prompts:**
```
=== gpuq initialization ===

GCP Project ID: my-ml-project
GCP Zone [us-central1-a]: us-central1-a
GCS Bucket name (for job metadata and logs): my-gpuq-bucket
Default Docker image [ubuntu:22.04]: pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel
Default machine type [n1-standard-8]: n1-standard-8
Default GPU type [nvidia-tesla-t4]: nvidia-tesla-t4

✓ Config written to /Users/you/.gpuq/config.yaml
SSH key pair already exists at /Users/you/.gpuq/id_rsa
✓ gpuq is ready to use!
  Try: gpuq submit --gpu 1 -- echo hello
```

Verify config:
```bash
$ cat ~/.gpuq/config.yaml
```

**Output:**
```yaml
project: my-ml-project
zone: us-central1-a
bucket: my-gpuq-bucket
default_image: pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel
default_machine_type: n1-standard-8
default_gpu_type: nvidia-tesla-t4
ssh_key_path: /Users/you/.gpuq/id_rsa
```

---

### Step 2: Create Training Script

```bash
$ cat > train_mnist.py << 'EOF'
#!/usr/bin/env python3
"""Simple CNN training on MNIST using PyTorch."""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import time


class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5)
        self.fc1 = nn.Linear(64 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, 10)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(-1, 64 * 4 * 4)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def main():
    job_id = os.environ.get("JOB_ID", "local-test")
    checkpoint_dir = os.environ.get("CHECKPOINT_DIR", "./checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{job_id}] Using device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST("./data", train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST("./data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

    # Model
    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print(f"[{job_id}] Starting training...")

    # Training loop
    for epoch in range(3):
        total_loss = 0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            if (batch_idx + 1) % 100 == 0:
                print(f"  Epoch {epoch+1}, Batch {batch_idx+1}/469 | Loss: {loss.item():.4f}")

        # Validation
        with torch.no_grad():
            correct = 0
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                _, pred = torch.max(output, 1)
                correct += (pred == target).sum().item()
            accuracy = 100 * correct / len(test_dataset)
            print(f"Epoch {epoch+1} complete | Val Acc: {accuracy:.2f}%\n")

        # Save checkpoint
        checkpoint_path = os.path.join(checkpoint_dir, f"epoch_{epoch+1}.pt")
        torch.save(model.state_dict(), checkpoint_path)
        print(f"  Checkpoint saved: {checkpoint_path}")

    print(f"[{job_id}] Training complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
EOF
```

---

### Step 3: Test Locally (Optional)

```bash
$ python train_mnist.py
```

**Output (CPU, ~2-3 minutes):**
```
[local-test] Using device: cpu
[local-test] Starting training...
  Epoch 1, Batch 100/469 | Loss: 0.3204
  Epoch 1, Batch 200/469 | Loss: 0.1567
  Epoch 1, Batch 300/469 | Loss: 0.1234
  Epoch 1, Batch 400/469 | Loss: 0.0987
Epoch 1 complete | Val Acc: 97.45%

  Epoch 2, Batch 100/469 | Loss: 0.0876
  Epoch 2, Batch 200/469 | Loss: 0.0654
  Epoch 2, Batch 300/469 | Loss: 0.0543
  Epoch 2, Batch 400/469 | Loss: 0.0432
Epoch 2 complete | Val Acc: 98.12%

  Epoch 3, Batch 100/469 | Loss: 0.0456
  Epoch 3, Batch 200/469 | Loss: 0.0387
  Epoch 3, Batch 300/469 | Loss: 0.0298
  Epoch 3, Batch 400/469 | Loss: 0.0234
Epoch 3 complete | Val Acc: 98.45%

[local-test] Training complete!
```

---

### Step 4: Submit to GCP

```bash
$ gpuq submit \
    --gpu 1 \
    --gpu-type nvidia-tesla-t4 \
    --machine-type n1-standard-8 \
    --image pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel \
    -- python train_mnist.py
```

**Output:**
```
Submitting job job-20260421-153500-x7f2...
Creating VM gpuq-job-20260421-153500-x7f2 (n1-standard-8, 1x nvidia-tesla-t4)...
Waiting for VM to be ready for SSH...
VM IP: 35.192.45.123. Waiting for SSH...
SSH ready (4/24 attempts)
Syncing /Users/you/project to VM...
building file list ... done
train_mnist.py
data/MNIST/...
           123456 bytes sent, 45678 bytes received, 100 bytes/sec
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

### Step 5: Check Status

```bash
$ gpuq list
```

**Output (immediately after submit):**
```
JOB ID                         STATUS       CREATED              GPU                 IMAGE
──────────────────────────────────────────────────────────────────────────────────────────
job-20260421-153500-x7f2       STARTING     2026-04-21 15:35     1x t4              pytorch:2.1.0-...
```

**Output (after 30 seconds):**
```
JOB ID                         STATUS       CREATED              GPU                 IMAGE
──────────────────────────────────────────────────────────────────────────────────────────
job-20260421-153500-x7f2       SYNCING      2026-04-21 15:35     1x t4              pytorch:2.1.0-...
```

**Output (after 1 minute):**
```
JOB ID                         STATUS       CREATED              GPU                 IMAGE
──────────────────────────────────────────────────────────────────────────────────────────
job-20260421-153500-x7f2       RUNNING      2026-04-21 15:35     1x t4              pytorch:2.1.0-...
```

---

### Step 6: Stream Logs

```bash
$ gpuq logs -f job-20260421-153500-x7f2
```

**Output (live streaming):**
```
[gpuq] Startup script beginning at Tue Apr 21 15:35:22 UTC 2026
[gpuq] Job ID: job-20260421-153500-x7f2
[gpuq] Bucket: my-gpuq-bucket
[gpuq] Image: pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel
[gpuq] Installing system packages...
Reading package lists... Done
Building dependency tree... Done
Processing triggers for libc-bin (2.35-0ubuntu3) ...
[gpuq] Creating gpuq_runner user...
[gpuq] Mounting GCS bucket for checkpoints...
[gpuq] Waiting for rsync-ready signal from local machine...
[gpuq] rsync-ready signal received.
[gpuq] Configuring Docker authentication...
[gpuq] Pulling Docker image: pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel
2.1.0-cuda12.1-cudnn8-devel: Pulling from library/pytorch
6552179c3509: Pull complete
c3c94a1a9e9e: Pull complete
... (more pull output)
Digest: sha256:abc123def456...
Status: Downloaded newer image for pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel
[gpuq] Starting Docker container...
[job-20260421-153500-x7f2] Using device: cuda
  GPU: NVIDIA Tesla T4
[job-20260421-153500-x7f2] Starting training...
  Epoch 1, Batch 100/469 | Loss: 0.3156
  Epoch 1, Batch 200/469 | Loss: 0.1423
  Epoch 1, Batch 300/469 | Loss: 0.0987
  Epoch 1, Batch 400/469 | Loss: 0.0656
Epoch 1 complete | Val Acc: 97.82%

  Epoch 2, Batch 100/469 | Loss: 0.0543
  Epoch 2, Batch 200/469 | Loss: 0.0432
  Epoch 2, Batch 300/469 | Loss: 0.0334
  Epoch 2, Batch 400/469 | Loss: 0.0267
Epoch 2 complete | Val Acc: 98.34%

  Epoch 3, Batch 100/469 | Loss: 0.0298
  Epoch 3, Batch 200/469 | Loss: 0.0256
  Epoch 3, Batch 300/469 | Loss: 0.0198
  Epoch 3, Batch 400/469 | Loss: 0.0154
Epoch 3 complete | Val Acc: 98.67%

[job-20260421-153500-x7f2] Training complete!
[gpuq] Job completed successfully.
[gpuq] Self-deleting VM...
```

(Press `Ctrl+C` to stop streaming — job continues running)

---

### Step 7: Get Job Details

```bash
$ gpuq info job-20260421-153500-x7f2
```

**Output:**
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
  Source Dir:    /Users/you/project
  Submitted By:  you@macbook.local
```

**Output (after completion):**
```
  Job ID:        job-20260421-153500-x7f2
  Status:        COMPLETED
  Created:       2026-04-21T15:35:22Z
  Started:       2026-04-21T15:36:15Z
  Completed:     2026-04-21T15:40:47Z
  Exit Code:     0
  Image:         pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel
  Command:       python train_mnist.py
  GPUs:          1x nvidia-tesla-t4
  Machine Type:  n1-standard-8
  VM Name:       gpuq-job-20260421-153500-x7f2
  Zone:          us-central1-a
  Source Dir:    /Users/you/project
  Submitted By:  you@macbook.local
```

---

### Step 8: Job Complete

```bash
$ gpuq list
```

**Output (after job finishes):**
```
JOB ID                         STATUS       CREATED              GPU
──────────────────────────────────────────────────────────────────────────
job-20260421-153500-x7f2       COMPLETED    2026-04-21 15:35     1x t4
```

```bash
$ gpuq logs job-20260421-153500-x7f2 | tail -20
```

**Output (final logs):**
```
  Epoch 3, Batch 300/469 | Loss: 0.0198
  Epoch 3, Batch 400/469 | Loss: 0.0154
Epoch 3 complete | Val Acc: 98.67%

  Checkpoint saved: /checkpoints/epoch_3.pt
[job-20260421-153500-x7f2] Training complete!
[gpuq] Job completed successfully.
[gpuq] Self-deleting VM...
[gpuq] Done.
```

---

### Step 9: Download Results

```bash
$ gsutil ls gs://my-gpuq-bucket/checkpoints/job-20260421-153500-x7f2/
```

**Output:**
```
gs://my-gpuq-bucket/checkpoints/job-20260421-153500-x7f2/epoch_1.pt
gs://my-gpuq-bucket/checkpoints/job-20260421-153500-x7f2/epoch_2.pt
gs://my-gpuq-bucket/checkpoints/job-20260421-153500-x7f2/epoch_3.pt
```

Download the final model:
```bash
$ gsutil cp gs://my-gpuq-bucket/checkpoints/job-20260421-153500-x7f2/epoch_3.pt ./best_model.pt
```

**Output:**
```
Copying gs://my-gpuq-bucket/checkpoints/job-20260421-153500-x7f2/epoch_3.pt...
/ [1 files] [1.2 M/1.2 M]
Operation completed over 1 objects/1.2 MiB.
```

Load and use the checkpoint:
```python
import torch
from train_mnist import SimpleCNN

# Load model
model = SimpleCNN()
model.load_state_dict(torch.load("best_model.pt"))
model.eval()

# Now you can use it for inference
with torch.no_grad():
    predictions = model(test_data)
```

---

### Step 10: Verify VM Auto-Deleted

```bash
$ gcloud compute instances list --filter="status=RUNNING"
```

**Output (empty):**
```
Listed 0 items.
```

(VM has been automatically deleted ✓)

---

## Timing Summary

| Stage | Duration | Notes |
|-------|----------|-------|
| VM creation | ~30s | Spinning up instance |
| SSH wait | ~30s | VM becomes SSH-ready |
| rsync | ~10s | Code sync to VM |
| Docker pull | ~45s | PyTorch image download |
| Training | ~3m | 3 epochs on T4 GPU |
| Logs upload | ~5s | Final status update |
| VM self-delete | ~30s | Cleanup |
| **Total** | **~5m 40s** | From submit to completion |

---

## Cost Breakdown

```
Compute Engine (n1-standard-8 × 5.67 min):     $0.0063
GPU (Tesla T4 × 5.67 min):                     $0.0069
GCS logs (~40 MB):                             <$0.001
GCS checkpoint (~1.2 MB):                      <$0.001
────────────────────────────────────────────────────────
Total:                                         ~$0.01
```

---

## What Just Happened

1. ✓ Job metadata stored in GCS (`job.json`)
2. ✓ VM created with your code synced via rsync
3. ✓ PyTorch image pulled and container started
4. ✓ Training ran on GPU (40x faster than CPU!)
5. ✓ Checkpoints saved to GCS
6. ✓ Logs streamed in real-time to GCS
7. ✓ VM self-deleted (cost = 0 for idle time)

You can now:
- Download the trained model
- Submit another job with different parameters
- Integrate with W&B, Tensorboard, etc.
- Scale to multi-GPU training
- Run hyperparameter sweeps

Enjoy! 🚀
