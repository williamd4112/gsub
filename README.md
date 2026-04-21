# gpuq - Slurm-like GPU Job Manager for GCP

Submit ML training jobs to Google Cloud Platform in seconds. Simple, fast, cheap.

---

## 🚀 Quick Start (10 Minutes)

```bash
# 1. Install gpuq into your project (one-time)
pip install -e .

# 2. Initialize project (auto-detects GCP project, generates bucket name)
gpuq init

# 3. Test (1 minute)
gpuq submit -- echo "Hello from GCP!"

# 4. Train MNIST on GPU (3 minutes)
cp examples/train_mnist.py .
gpuq submit --gpu 1 -- python train_mnist.py

# 5. Monitor
gpuq logs -f job-id  # Press Ctrl+C to stop

# 6. Download results
gsutil cp gs://YOUR_BUCKET/checkpoints/job-id/* .
```

Done! You've trained a model on GPU for ~$0.01. ✅

---

## 📋 What is gpuq?

A lightweight Slurm-equivalent for GCP that:
- Submits jobs in seconds (Slurm-like CLI)
- Creates VMs automatically (serverless)
- Syncs your code via rsync (fast)
- Stores results in GCS (durable)
- Auto-deletes VMs (no idle cost)
- Streams logs in real-time

**Key Commands:**
```bash
gpuq submit --gpu 1 -- python train.py    # Submit
gpuq list                                   # List jobs
gpuq logs -f job-id                        # Stream logs
gpuq cancel job-id                         # Cancel job
gsutil cp gs://bucket/checkpoints/* .      # Download
```

---

## 💰 Cost

Per training job (3 epochs on T4):
- **Total: ~$0.01**
  - Compute: $0.006
  - GPU: $0.006
  - Storage: <$0.001

No charge when idle (VMs auto-delete).

---

## 📦 Setup

Each project manages its own gpuq configuration and bucket:

```bash
# 1. Install gpuq into your project
pip install -e .

# 2. Initialize (one per project)
gpuq init
```

The init command:
- ✅ Auto-detects your GCP project ID
- ✅ Auto-generates bucket name (from project dir + username)
- ✅ Generates SSH keys in ~/.gpuq/ (shared across projects)
- ✅ Creates local .gpuq/config.yaml (project-scoped)

**That's it!** No manual configuration beyond init.

---

## 🎯 Common Workflows

### Simple Training
```bash
gpuq submit --gpu 1 -- python train.py
```

### Monitor Live
```bash
gpuq logs -f job-id
```

### Different GPU
```bash
# V100 (2-3x faster, 7x cost)
gpuq submit --gpu 1 --gpu-type nvidia-tesla-v100 -- python train.py

# A100 (10x faster, 11x cost)
gpuq submit --gpu 1 --gpu-type nvidia-a100-80gb -- python train.py
```

### Hyperparameter Sweep
```bash
for lr in 0.001 0.01 0.1; do
  gpuq submit --gpu 1 -- python train.py --lr $lr
done
gpuq list --all  # Monitor all
```

### Multi-GPU Training
```bash
gpuq submit --gpu 2 -- python train_distributed.py
```

### Check Job Details
```bash
gpuq info job-id
```

---

## 📖 Examples

See `examples/` directory:

- **examples/QUICKSTART.md** — 10-minute PyTorch tutorial (fastest)
- **examples/pytorch_tutorial.md** — Complete guide with explanations
- **examples/train_mnist.py** — Ready-to-run training script
- **examples/Dockerfile.pytorch** — Custom Docker image template

---

## 📚 Reference

### CLI Commands
```bash
# Submit
gpuq submit --gpu 1 --gpu-type nvidia-tesla-t4 -- python train.py

# List
gpuq list              # Active jobs
gpuq list --all        # All jobs
gpuq list --limit 50   # Show 50

# Details
gpuq info job-id
gpuq logs job-id       # Download logs
gpuq logs -f job-id    # Stream logs
gpuq logs --startup job-id  # Startup logs (debugging)

# Cancel
gpuq cancel job-id

# Download
gsutil cp gs://bucket/checkpoints/job-id/* .
gsutil ls gs://bucket/checkpoints/job-id/
```

### Configuration
View or edit your project's config:
```bash
cat .gpuq/config.yaml
nano .gpuq/config.yaml
```

Each project has its own config in `.gpuq/config.yaml`.

### GPU Types (hourly pricing)
```bash
--gpu-type nvidia-tesla-t4      # $0.35/h (cheap, default)
--gpu-type nvidia-tesla-v100    # $2.48/h (faster)
--gpu-type nvidia-a100-80gb     # $4.00/h (very fast)
--gpu-type nvidia-l4            # $0.70/h (newest)
```

### Machine Types (hourly pricing)
```bash
--machine-type n1-standard-4    # 4 vCPU, 15 GB RAM
--machine-type n1-standard-8    # 8 vCPU, 30 GB RAM (default)
--machine-type n1-standard-16   # 16 vCPU, 60 GB RAM
--machine-type n1-standard-32   # 32 vCPU, 120 GB RAM
```

---

## 🔧 Troubleshooting

### "Job stuck in STARTING"
VM takes up to 2 min to start. Wait longer or check quota:
```bash
gcloud compute project-info describe --project=YOUR_PROJECT
```

### "Job stuck in SYNCING"
rsync timeout on large files:
```bash
gpuq cancel job-id
gpuq submit --source-dir ./src -- python train.py
```

### "CUDA out of memory"
Reduce batch size:
```bash
gpuq submit --gpu 1 -- python train.py --batch-size 32
```

### "Can't download checkpoint"
Verify job completed:
```bash
gpuq info job-id  # Status should be COMPLETED

# List files in GCS
gsutil ls gs://bucket/checkpoints/job-id/

# Check bucket in config
cat ~/.gpuq/config.yaml
```

### "Docker pull timeout"
Use smaller image:
```bash
gpuq submit --image pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime -- python train.py
```

### "API not enabled"
```bash
gcloud services enable compute.googleapis.com storage-api.googleapis.com
```

See more troubleshooting in `CLAUDE.md`.

---

## 🏗️ How It Works

```
User's Machine              GCP VM              GCS Storage
──────────────              ──────              ────────────
gpuq submit ──┐
              │ Creates VM
              │                      ✓ job.json (PENDING)
              │
              │ Waits for SSH
              │◄────────────────────ack
              │
Syncs code ───┼──→ /workspace
              │
Signals ready │                      ✓ rsync-ready
              │
              │ Container runs       ✓ job.json (RUNNING)
              │ (Docker)
              │                      ✓ logs streamed
              │
              │ Container exits      ✓ checkpoint saved
              │                      ✓ job.json (COMPLETED)
              │ VM self-deletes
              │
gpuq logs ────┼──→ Poll GCS every 2s
gpuq info ────┼──→ Read job.json
```

**Job Lifecycle:**
1. `PENDING` → User submits job
2. `STARTING` → VM creation begins
3. `SYNCING` → Waiting for code rsync
4. `RUNNING` → Container executing
5. `COMPLETED/FAILED` → Done

---

## 📂 Project Structure

```
gpuq/
├── README.md             ← You are here
├── CLAUDE.md             ← Development guide
│
├── gpuq/                 ← Source code
│   ├── cli.py            # Click CLI
│   ├── commands/         # CLI subcommands
│   ├── core/             # Core logic
│   └── vm/               # Startup script
│
├── examples/
│   ├── train_mnist.py    ← Ready-to-run training
│   ├── QUICKSTART.md     ← 10-min tutorial (fastest)
│   ├── pytorch_tutorial.md ← Detailed guide
│   ├── README.md         ← Examples index
│   └── ...
│
└── setup.py, pyproject.toml
```

---

## ✅ Prerequisites

- GCP account with billing enabled
- `gcloud` CLI installed (with default project set: `gcloud config set project YOUR_PROJECT`)
- Python 3.9+

---

## 🚀 Next Steps

1. Run: `pip install -e .`
2. Run: `gpuq init`
3. Read examples: `examples/QUICKSTART.md`
4. Try: `gpuq submit --gpu 1 -- python train.py`

---

## 📖 More Information

- **For examples:** See `examples/` directory
- **For development:** See `CLAUDE.md`
- **For help:** Run `gpuq --help`

---

**Ready?** Start with: `pip install -e . && gpuq init` 🎉
