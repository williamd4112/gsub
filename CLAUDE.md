# Development Guide

Information for developers and contributors.

---

## Project Overview

**gpuq** is a Slurm-like CLI for running GPU-accelerated ML jobs on Google Cloud Platform.

**Key Design:**
- Serverless: One VM per job, auto-deletes (no idle cost)
- Code sync: rsync over SSH (fast, secure)
- State: JSON files in GCS (simple, durable)
- Logs: Streamed from GCS (real-time)

---

## Architecture

### Core Components

```
gpuq/
├── cli.py                    # Click CLI entrypoint
├── config.py                 # Config loading (~/.gpuq/config.yaml)
├── commands/
│   ├── submit.py             # Create VM, sync code, run job
│   ├── list.py               # Query all jobs from GCS
│   ├── logs.py               # Download or stream logs
│   ├── info.py               # Show job details
│   ├── cancel.py             # Delete VM and mark cancelled
│   └── init.py               # Create config and SSH keys
├── core/
│   ├── job.py                # Job dataclass and JobStatus enum
│   ├── gcp.py                # Wrapper around gcloud commands
│   ├── storage.py            # GCS read/write operations
│   └── sync.py               # rsync wrapper
└── vm/
    └── entrypoint.sh         # Startup script (most critical)
```

### Job Lifecycle

```
PENDING → STARTING → SYNCING → RUNNING → COMPLETED/FAILED
  ↓                                           ↓
Local:                                       VM:
1. Create job.json                     1. Boot and install packages
2. Create GCP VM                       2. Mount GCS bucket
3. Wait for SSH                        3. Wait for rsync signal
4. rsync code                          4. Pull Docker image
5. Signal VM (rsync-ready)             5. Run container
                                       6. Save results
                                       7. Update status
                                       8. Self-delete
```

---

## Key Files

### Most Critical
- **`gpuq/vm/entrypoint.sh`** — VM startup script. Everything happens here. Handles errors, status updates, logs.
- **`gpuq/commands/submit.py`** — Orchestrates entire submission. VM creation, SSH wait, rsync, signaling.
- **`gpuq/core/storage.py`** — GCS operations. All state management lives here.

### Supporting
- **`gpuq/core/job.py`** — Job model. Used by all other modules.
- **`gpuq/core/gcp.py`** — gcloud command wrappers.
- **`gpuq/cli.py`** — CLI entrypoint. Routes to subcommands.

---

## Development Setup

```bash
# Install in development mode
pip install -e .

# Initialize config for this project
gpuq init

# Install dev dependencies (if any)
# None currently, but could add: pytest, black, flake8, mypy

# Test
gpuq --help
gpuq submit -- echo "test"
```

---

## Project Structure & Config

```
my_project/
├── .gpuq/
│   └── config.yaml              # Project-local config (created by gpuq init)
├── code/
└── ...

~/.gpuq/
├── id_rsa                       # Global SSH keys (shared across projects)
└── id_rsa.pub
```

## GCS Layout (Important)

```
gs://bucket-name/
├── jobs/
│   └── job-20260421-153500-x7f2/
│       ├── job.json              # Job metadata + status
│       ├── rsync-ready           # Sentinel: code synced
│       └── logs/
│           ├── startup.log       # VM setup logs
│           └── container.log     # Docker container output
└── checkpoints/
    └── job-20260421-153500-x7f2/ # User's checkpoint mount
```

---

## Key Design Decisions

### Project-Local Config
Each project manages its own `.gpuq/config.yaml`:
- Bucket scope is per-project (not shared)
- Job isolation and management
- No cross-project interference
- SSH keys are global (~/.gpuq) and shared for convenience

### Why GCS?
- Zero infrastructure (no database)
- Cheap storage ($0.02/GB)
- Globally accessible
- Durable and queryable

### Why rsync?
- Fast direct transfer
- Native filtering (.git, __pycache__)
- No extra upload/download
- Works from anywhere

### Why sentinel files?
- Decouple VM setup from code sync
- VM can prepare while rsync runs
- Simple polling model

### Why Docker?
- Pre-installed dependencies (no apt-get at runtime)
- Reproducible environments
- Easy to scale

### Why auto-delete?
- No idle costs
- No leftover resources
- Simple lifecycle

---

## Testing

Currently no automated tests. Manual testing process:

```bash
# Test submission
gpuq submit -- echo "test"

# Test with GPU
gpuq submit --gpu 1 -- python -c "import torch; print(torch.cuda.get_device_name())"

# Test checkpoint saving
gpuq submit --gpu 1 -- python examples/train_mnist.py --epochs 1

# Test log streaming
gpuq logs -f job-id

# Test cancellation
gpuq cancel job-id
```

To add tests, use pytest:
```bash
# Structure:
tests/
├── test_job.py
├── test_gcp.py
├── test_storage.py
└── test_commands.py
```

---

## Adding Features

### New CLI Command
1. Create `gpuq/commands/mycommand.py`
2. Add to `gpuq/cli.py`: `cli.add_command(mycommand)`
3. Run: `gpuq mycommand --help`

### New Job Status
1. Add to `JobStatus` enum in `gpuq/core/job.py`
2. Update startup script if needed

### New GPU Type
1. Add to `GPU_TYPE_TO_MACHINE_TYPE` in `gpuq/commands/submit.py`
2. Test with a job

---

## Common Issues & Fixes

### VM Creation Fails
Check: `gcloud compute instances list`

### SSH Times Out
Check: VM external IP with `gcloud compute instances describe VM_NAME`

### Logs Not Appearing
Logs take ~30s to appear. Check startup logs with `gpuq logs --startup job-id`

### Rsync Fails
Check network. Try smaller directory: `--source-dir ./src`

---

## Performance Profile

```
Startup:     30s (VM creation)
SSH ready:   30s (VM boot)
Rsync:       ~10s (code sync, varies with size)
Pull:        45s (Docker image download, varies)
Training:    User code time
Cleanup:     30s (VM deletion)

Total overhead: ~2 min
```

---

## Security Model

- **SSH keys**: Ed25519 keypair, public key via GCP metadata
- **GCS access**: VM uses default service account (cloud-platform scope)
- **Code privacy**: Code sent over SSH (not exposed in metadata)
- **VM isolation**: Each job gets dedicated VM, auto-deleted
- **No secrets**: Config is local (~/.gpuq)

---

## Limitations

- **Single zone only** (could add multi-zone scheduling)
- **Sequential submission** (could parallelize via shell loop)
- **No job dependencies** (users can wrap in orchestrator)
- **GCS eventual consistency** (acceptable for logs)
- **No job tagging/filtering** (could add to job.json)

---

## Future Enhancements

1. **Job dependencies**: `--after job-id` flag
2. **Job arrays**: Batch submit with parameter sweep
3. **Spot VMs**: Cost optimization
4. **Status webhooks**: Slack/email notifications
5. **Web dashboard**: View jobs from browser
6. **Persistent pools**: Warm VM pool instead of serverless
7. **Multi-zone**: Distribute jobs across zones

---

## Contributing

1. Fork repository
2. Create feature branch: `git checkout -b feature-name`
3. Make changes
4. Test locally
5. Create pull request

---

## Code Style

- Python: PEP 8 (no strict enforcement currently)
- Shell: Bash 4+
- Comments: Explain why, not what

---

## Debugging

Enable verbose output:
```bash
# View startup script execution
gpuq logs --startup job-id

# View container logs
gpuq logs job-id

# Check job metadata
gpuq info job-id

# Check GCS directly
gsutil ls -r gs://bucket/jobs/job-id/
```

View GCP resources:
```bash
# List VMs
gcloud compute instances list --filter="name:gpuq*"

# Describe VM
gcloud compute instances describe vm-name --zone=us-central1-a

# SSH into running VM (if needed)
gcloud compute ssh gpuq_runner@vm-name --zone=us-central1-a
```

---

## Questions?

See examples in `examples/` directory or read the main `README.md`.
