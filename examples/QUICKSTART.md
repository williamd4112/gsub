# PyTorch Training on gpuq - Quick Start

Train a PyTorch CNN on MNIST using gpuq. Total time: 10 minutes.

---

## Step 1: Setup (5 Minutes)

```bash
cd gpuq
pip install -e .
gpuq init
```

The init command:
- ✅ Detects your GCP project (auto-detected)
- ✅ Generates bucket name (auto-named)
- ✅ Creates SSH keys (global, shared)
- ✅ Creates project config (.gpuq/config.yaml)

**That's it! No manual steps.**

---

## Step 2: Test (1 Minute)

```bash
# Verify it works
gpuq submit -- echo "Hello from GCP!"

# Check status
gpuq list

# View logs
gpuq logs job-20260421-153500-x7f2  # Replace with your job ID
```

---

## Step 3: Train MNIST (3 Minutes)

```bash
# Copy training script
cp examples/train_mnist.py .

# Submit to GCP with GPU
gpuq submit --gpu 1 -- python train_mnist.py

# Monitor live (press Ctrl+C to stop)
gpuq logs -f job-20260421-153500-x7f2
```

Expected output:
```
[job-20260421-153500-x7f2] Using device: cuda
  GPU: NVIDIA Tesla T4

[job-20260421-153500-x7f2] Starting training...
  Epoch 1, Batch 100/469 | Loss: 0.3156
  Epoch 1, Batch 200/469 | Loss: 0.1423
  ...
Epoch 1 complete | Val Acc: 97.82%
```

---

## Step 4: Download Results (1 Minute)

After job completes:

```bash
# Verify completion
gpuq info job-20260421-153500-x7f2
# Look for: Status: COMPLETED

# Download trained model
gsutil cp gs://YOUR_BUCKET/checkpoints/job-20260421-153500-x7f2/epoch_3.pt .

# Use it
python3 << 'PYTHON'
import torch
from train_mnist import SimpleCNN

model = SimpleCNN()
model.load_state_dict(torch.load("epoch_3.pt"))
print(f"Model loaded! Ready to use.")
PYTHON
```

---

## 🎯 That's All!

You've successfully:
1. Set up gpuq on GCP ✅
2. Trained a PyTorch model on GPU ✅
3. Downloaded the results ✅

**Total time: 10 minutes**
**Cost: ~$0.01**

---

## 📚 Learn More

- **Commands**: See `REFERENCE.md`
- **Full tutorial**: See `pytorch_tutorial.md`
- **Troubleshooting**: See `TROUBLESHOOT.md`

---

## 🚀 Next Steps

### Try Different GPUs
```bash
# Faster but more expensive
gpuq submit --gpu 1 --gpu-type nvidia-tesla-v100 -- python train_mnist.py
```

### Modify Training
```bash
# Edit the script
cp train_mnist.py my_train.py
nano my_train.py

# Run your version
gpuq submit --gpu 1 -- python my_train.py
```

### Hyperparameter Sweep
```bash
for lr in 0.001 0.01 0.1; do
  gpuq submit --gpu 1 -- python train_mnist.py --lr $lr
done
gpuq list --all  # Monitor all
```

---

Enjoy GPU training! 🎉
