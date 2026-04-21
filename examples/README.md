# MNIST Training Example with gpuq

This example demonstrates training a simple CNN on MNIST with GPU acceleration and real-time checkpoint uploads to GCS for spot instance resilience.

## Quick Start (Basic PyTorch Image)

```bash
# From the examples directory
cd gpuq/examples

# Train with GPU (checkpoints saved to /checkpoints)
gpuq submit --gpu 1 --image pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel -- python train_mnist.py
```

**Note:** The basic PyTorch image doesn't have `google-cloud-storage`, so during-training GCS uploads will show warnings but checkpoints ARE still uploaded at the end by the VM entrypoint script.

## With Real-Time GCS Uploads (Recommended for Spot Instances)

For true during-training checkpoint uploads (critical for spot instance preemption resilience), build a custom Docker image with GCS support:

### Step 1: Build the image

```bash
# From the examples directory
cd gpuq/examples

docker build -f Dockerfile.mnist -t YOUR_REPO/pytorch-mnist-gcs:latest .
docker push YOUR_REPO/pytorch-mnist-gcs:latest
```

Alternatively, use Google Cloud Build:

```bash
gcloud builds submit . \
  --config=cloudbuild.yaml \
  --substitutions=_IMAGE_NAME=pytorch-mnist-gcs
```

### Step 2: Train with the custom image

```bash
gpuq submit --gpu 1 --image YOUR_REPO/pytorch-mnist-gcs:latest -- python train_mnist.py --epochs 3
```

The training will now upload checkpoints to GCS during training:
- `checkpoint_epoch_1.pt` after epoch 1
- `checkpoint_epoch_2.pt` after epoch 2
- etc.

You can monitor checkpoints appearing in real-time:

```bash
watch -n 5 gsutil ls gs://YOUR_BUCKET/checkpoints/job-*/
```

### Step 3: Resume from checkpoint (if preempted)

```python
# In your training script
checkpoint = torch.load("/checkpoints/checkpoint_epoch_2.pt")
model.load_state_dict(checkpoint["model_state_dict"])
# Resume from epoch 2...
```

## Parameters

```bash
gpuq submit --gpu 1 -- python train_mnist.py \
  --epochs 5 \
  --batch-size 64 \
  --lr 0.001 \
  --seed 42
```

## Files

- `train_mnist.py` — Training script with real-time GCS upload support
- `Dockerfile.mnist` — Custom image with `google-cloud-storage` installed
- `requirements-training.txt` — Python dependencies

## Architecture

```
Local Machine          GCP VM                          GCS
─────────────────────────────────────────────────────────────────
gpuq submit
  │                    boot + install deps
  │                    ↓
  ├─ rsync code  ───→  /workspace/
  │                    ↓
  │                    python train_mnist.py
  │                    ├─ epoch 1: save checkpoint ──→ gs://bucket/checkpoints/job-id/
  │                    ├─ epoch 2: save checkpoint ──→ gs://bucket/checkpoints/job-id/
  │                    └─ epoch 3: save checkpoint ──→ gs://bucket/checkpoints/job-id/
  │                    ↓
  │                    exit(0)
  │                    ↓
  │                    gsutil upload remaining logs
  │                    ↓
  │                    self-delete VM
  │
  └─ done
```

## Spot Instance Preemption Resilience

If your spot instance is preempted during training:

1. ✅ All checkpoints up to that point are already in GCS
2. ✅ You can check which epoch completed: `gsutil ls gs://bucket/checkpoints/job-id/`
3. ✅ Resume from the latest checkpoint in a new training job

```bash
# In your training script
latest_checkpoint = "checkpoint_epoch_2.pt"  # Determine from GCS
checkpoint = torch.load(f"/checkpoints/{latest_checkpoint}")
model.load_state_dict(checkpoint["model_state_dict"])
optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
start_epoch = checkpoint["epoch"] + 1
```

## Monitoring

### View checkpoints as training progresses

```bash
watch -n 5 'gsutil ls -lh gs://gpuq-examples/checkpoints/job-*/; echo ""'
```

### View training logs

```bash
gpuq logs job-ID
```

### View all job metadata

```bash
gpuq info job-ID
```

## Example Output

```
Epoch 1/3 (8.0s)
  Train Loss: 0.2392 | Train Acc: 92.72%
  Val Loss:   0.0397 | Val Acc:   98.64%
  ✓ Checkpoint saved: /checkpoints/checkpoint_epoch_1.pt
  ✓ Best model updated: /checkpoints/best_model.pt

Epoch 2/3 (7.4s)
  Train Loss: 0.0753 | Train Acc: 97.84%
  Val Loss:   0.0314 | Val Acc:   98.91%
  ✓ Checkpoint saved: /checkpoints/checkpoint_epoch_2.pt
  ✓ Best model updated: /checkpoints/best_model.pt

Epoch 3/3 (7.2s)
  Train Loss: 0.0553 | Train Acc: 98.44%
  Val Loss:   0.0287 | Val Acc:   99.06%
  ✓ Checkpoint saved: /checkpoints/checkpoint_epoch_3.pt
  ✓ Best model updated: /checkpoints/best_model.pt

[job-id] Training complete!
       Total time: 24.4s
       Best validation accuracy: 99.06%
       Checkpoints saved to: /checkpoints
```

## Next Steps

- Adapt `train_mnist.py` for your own dataset and model
- Use the `upload_checkpoint_to_gcs()` function in your training scripts
- Test with spot instances for production resilience
