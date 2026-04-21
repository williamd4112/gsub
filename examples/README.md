# PyTorch Training Examples

Complete examples of training PyTorch models on gpuq.

---

## 🚀 Quick Start (10 Minutes)

```bash
# Before running examples, setup gpuq from root directory:
cd ..
pip install -e .
gpuq init

# Then run examples
```

---

## 📋 Choose Your Path

### Path 1: Super Fast (10 min) ⚡
**For**: "Just get it running NOW"

Read: **QUICKSTART.md**
```bash
1. bash setup.sh
2. Copy training script
3. Submit with GPU
4. Download results
```

### Path 2: Learn Everything (30 min) 📚
**For**: "I want to understand it all"

Read: **pytorch_tutorial.md**
- Complete step-by-step
- Explanations and tips
- Expected output
- Troubleshooting

---

## 📁 Files in This Directory

| File | Purpose |
|------|---------|
| **QUICKSTART.md** | 10-minute super fast tutorial |
| **pytorch_tutorial.md** | Complete detailed guide |
| **train_mnist.py** | Ready-to-run training script |
| **Dockerfile.pytorch** | Custom Docker image template |
| **requirements.txt** | Python package list |
| **README.md** | You are here |

---

## 🎯 What's in Each File

### train_mnist.py
**A complete, self-contained PyTorch training script**

Features:
- Downloads MNIST automatically
- Defines simple CNN model
- Trains for 3 epochs
- Saves checkpoints to `/checkpoints` (GCS mounted)
- Outputs progress and accuracy
- Runs in ~3 min on Tesla T4 GPU

Usage:
```bash
# Local CPU testing
python train_mnist.py

# On gpuq with GPU
gpuq submit --gpu 1 -- python train_mnist.py

# With custom parameters
gpuq submit --gpu 1 -- python train_mnist.py --epochs 5 --batch-size 64
```

### Dockerfile.pytorch
**Custom Docker image with PyTorch + extras**

Use if you want packages pre-installed:
```bash
# Build
docker build -t gcr.io/YOUR_PROJECT/pytorch-mnist:v1 -f Dockerfile.pytorch .

# Push
gcloud auth configure-docker
docker push gcr.io/YOUR_PROJECT/pytorch-mnist:v1

# Use
gpuq submit --image gcr.io/YOUR_PROJECT/pytorch-mnist:v1 -- python train_mnist.py
```

---

## 💡 Typical Workflow

```bash
# 1. Run example from gpuq root
cd ..
bash setup.sh
cp examples/train_mnist.py .

# 2. Test locally (optional)
python train_mnist.py

# 3. Submit to GCP with GPU
gpuq submit --gpu 1 -- python train_mnist.py

# 4. Monitor live
gpuq logs -f job-id

# 5. Download results
gsutil cp gs://bucket/checkpoints/job-id/* .

# 6. Use trained model
python -c "
import torch
from train_mnist import SimpleCNN
model = SimpleCNN()
model.load_state_dict(torch.load('epoch_3.pt'))
print('Ready!')
"
```

---

## 🎓 Learning Path

1. **Start here**: `QUICKSTART.md` (10 min)
2. **Want more detail?**: `pytorch_tutorial.md` (30 min)
3. **Want to modify?**: Edit `train_mnist.py`
4. **Want custom image?**: Use `Dockerfile.pytorch`

---

## 🚀 Customization

### Different GPU
```bash
gpuq submit --gpu 1 --gpu-type nvidia-tesla-v100 -- python train_mnist.py
```

### Different hyperparameters
```bash
gpuq submit --gpu 1 -- python train_mnist.py --lr 0.01 --epochs 10
```

### Your own code
```bash
# Copy example as template
cp train_mnist.py my_train.py

# Modify for your data/model
nano my_train.py

# Run it
gpuq submit --gpu 1 -- python my_train.py
```

### Hyperparameter sweep
```bash
for lr in 0.001 0.01 0.1; do
  gpuq submit --gpu 1 -- python train_mnist.py --lr $lr
done
gpuq list --all  # Monitor all jobs
```

---

## 📊 Expected Results

After training:
- **Epoch 1**: ~97% accuracy
- **Epoch 2**: ~98% accuracy
- **Epoch 3**: ~98.5% accuracy
- **Time**: ~3 minutes on T4 GPU
- **Cost**: ~$0.01
- **Checkpoint**: ~1.2 MB

---

## 🆘 Troubleshooting

### "Job stuck in STARTING"
VM takes up to 2 min to boot. Wait longer.

### "CUDA out of memory"
Reduce batch size:
```bash
gpuq submit --gpu 1 -- python train_mnist.py --batch-size 32
```

### "Docker pull timeout"
Use smaller/faster image:
```bash
# Use runtime instead of devel
gpuq submit --image pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime -- python train_mnist.py
```

### "Can't download checkpoint"
Check job completed:
```bash
gpuq info job-id  # Status should be COMPLETED
```

More help: See main `README.md` troubleshooting section.

---

## 📚 Next Steps

- **Try QUICKSTART.md** — 10 min to first trained model
- **Read pytorch_tutorial.md** — Full details and tips
- **Modify train_mnist.py** — Use with your own data
- **Read main README.md** — Full gpuq documentation
- **Read CLAUDE.md** — Development guide

---

**Ready?** Start with: `QUICKSTART.md` 🚀
