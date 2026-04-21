#!/usr/bin/env python3
"""
Example training script for gpuq.

Environment variables set by gpuq:
  JOB_ID: unique job identifier
  CHECKPOINT_DIR: /checkpoints (mounted from GCS)
  GPUQ_BUCKET: GCS bucket name

Mounts:
  /workspace: current directory (your code)
  /checkpoints: gs://bucket/checkpoints/job-id/
"""

import os
import sys
import argparse
import time


def main():
    parser = argparse.ArgumentParser(description="Example training script")
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--save-checkpoint", action="store_true", help="Save checkpoint")
    args = parser.parse_args()

    # Read environment variables set by gpuq
    job_id = os.environ.get("JOB_ID", "local")
    checkpoint_dir = os.environ.get("CHECKPOINT_DIR", "./checkpoints")
    bucket = os.environ.get("GPUQ_BUCKET", "unknown")

    print(f"[{job_id}] Training script started")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Job ID: {job_id}")
    print(f"  Checkpoint dir: {checkpoint_dir}")
    print(f"  GCS bucket: {bucket}")

    # Simulate training
    for epoch in range(args.epochs):
        print(f"\n[Epoch {epoch + 1}/{args.epochs}]")

        # Simulate batches
        for batch in range(10):
            print(f"  Batch {batch + 1}/10... ", end="", flush=True)
            time.sleep(0.5)  # Simulate training step
            print(f"loss=0.{(epoch * 10 + batch + 1) % 10}")

        # Save checkpoint
        if args.save_checkpoint:
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint_path = os.path.join(checkpoint_dir, f"epoch_{epoch + 1}.txt")
            with open(checkpoint_path, "w") as f:
                f.write(f"Epoch {epoch + 1} checkpoint\n")
            print(f"  Checkpoint saved to {checkpoint_path}")

    print(f"\n[{job_id}] Training complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
