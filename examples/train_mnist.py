#!/usr/bin/env python3
"""
Simple CNN training on MNIST using PyTorch.

Demonstrates:
- GPU usage (auto-detect CUDA)
- Checkpoint saving to /checkpoints (local and GCS)
- Real-time checkpoint upload to GCS (resilience for spot instances)
- Progress logging

Dependencies:
  - torch, torchvision (included in pytorch Docker image)
  - google-cloud-storage (for GCS uploads)

Build custom Docker image with all dependencies:
  docker build -f Dockerfile.mnist -t myrepo/pytorch-gcs:latest .
  docker push myrepo/pytorch-gcs:latest

Usage:
  # Local testing (CPU)
  python train_mnist.py

  # On gpuq (GPU)
  gpuq submit --gpu 1 -- python train_mnist.py

  # With custom image that has GCS support
  gpuq submit --gpu 1 --image myrepo/pytorch-gcs:latest -- python train_mnist.py

  # With parameters
  gpuq submit --gpu 1 -- python train_mnist.py --epochs 5 --batch-size 64

  # On spot machines (checkpoints auto-uploaded to GCS during training)
  gpuq submit --gpu 1 --use-spot -- python train_mnist.py
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import time
import threading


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


def upload_checkpoint_to_gcs(checkpoint_path, job_id):
    """Upload checkpoint to GCS for spot instance preemption resilience.

    Only uploads if running in gpuq environment (GPUQ_BUCKET env var set).
    Runs in background thread to avoid blocking training.
    """
    bucket = os.environ.get("GPUQ_BUCKET")
    if not bucket:
        return  # Not running in gpuq, skip GCS upload

    def _upload():
        try:
            from google.cloud import storage

            client = storage.Client()
            bucket_obj = client.bucket(bucket)

            # Extract filename from path
            filename = os.path.basename(checkpoint_path)
            blob = bucket_obj.blob(f"checkpoints/{job_id}/{filename}")

            # Upload file
            blob.upload_from_filename(checkpoint_path)
        except ImportError:
            print(f"  ⚠ Warning: google-cloud-storage not available for GCS upload", file=sys.stderr)
        except Exception as e:
            print(f"  ⚠ Warning: Could not upload to GCS: {e}", file=sys.stderr)

    # Upload in background thread (non-blocking)
    thread = threading.Thread(target=_upload, daemon=True)
    thread.start()


def main():
    parser = argparse.ArgumentParser(description="Train CNN on MNIST")
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs (default: 3)")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size (default: 128)")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate (default: 0.001)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args()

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
    torch.manual_seed(args.seed)

    # Data
    print(f"\n[{job_id}] Loading MNIST dataset...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST("./data", train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST("./data", train=False, download=True, transform=transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2 if device.type == "cuda" else 0
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2 if device.type == "cuda" else 0
    )

    print(f"       Train samples: {len(train_dataset)}")
    print(f"       Test samples: {len(test_dataset)}")
    print(f"       Batch size: {args.batch_size}")

    # Model
    print(f"\n[{job_id}] Creating model...")
    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"       Model: SimpleCNN")
    print(f"       Parameters: {total_params:,}")
    print(f"       Learning rate: {args.lr}")

    # Training
    print(f"\n[{job_id}] Starting training ({args.epochs} epochs)...\n")
    start_time = time.time()

    best_val_acc = 0

    for epoch in range(args.epochs):
        epoch_start = time.time()

        # Train
        train_loss, train_acc = train_epoch(model, device, train_loader, optimizer, criterion)

        # Validate
        val_loss, val_acc = validate(model, device, test_loader, criterion)

        epoch_time = time.time() - epoch_start

        print(f"\nEpoch {epoch + 1}/{args.epochs} ({epoch_time:.1f}s)")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")

        # Save checkpoint every epoch
        checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch + 1}.pt")
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        }, checkpoint_path)
        # Ensure file is readable by gcsfuse
        os.chmod(checkpoint_path, 0o644)
        print(f"  ✓ Checkpoint saved: {checkpoint_path}")
        # Upload to GCS immediately (for spot instance resilience)
        upload_checkpoint_to_gcs(checkpoint_path, job_id)

        # Also track best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_checkpoint_path = os.path.join(checkpoint_dir, "best_model.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }, best_checkpoint_path)
            os.chmod(best_checkpoint_path, 0o644)
            print(f"  ✓ Best model updated: {best_checkpoint_path}")
            upload_checkpoint_to_gcs(best_checkpoint_path, job_id)

    # Summary
    total_time = time.time() - start_time
    print(f"\n[{job_id}] Training complete!")
    print(f"       Total time: {total_time:.1f}s")
    print(f"       Best validation accuracy: {best_val_acc:.2f}%")
    print(f"       Checkpoints saved to: {checkpoint_dir}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
