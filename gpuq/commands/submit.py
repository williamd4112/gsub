import click
import os
import base64
import json
import time
import datetime
import subprocess
from pathlib import Path
from ..config import Config, SSH_KEY_PATH
from ..core.job import Job, JobStatus
from ..core.gcp import GCPClient
from ..core.storage import JobStore
from ..core.sync import rsync_to_vm


GPU_TYPE_TO_MACHINE_TYPE = {
    "nvidia-tesla-t4":   "n1-standard-8",
    "nvidia-tesla-v100": "n1-standard-16",
    "nvidia-a100-80gb":  "a2-highgpu-1g",
    "nvidia-l4":         "g2-standard-8",
}


def _generate_ssh_keypair(key_path: Path) -> None:
    """Generate an ed25519 SSH keypair."""
    key_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ssh-keygen", "-t", "ed25519", "-f", str(key_path), "-N", ""],
        check=True
    )
    click.echo(f"Generated SSH key pair at {key_path}")


def _stream_startup_logs(store, job_id: str, timeout_secs: int = 600) -> None:
    """Stream startup logs from GCS until job reaches terminal state or timeout."""
    import sys
    start_time = time.time()
    offset = 0

    while time.time() - start_time < timeout_secs:
        try:
            # Read log file
            blob = store.bucket.blob(f"jobs/{job_id}/logs/startup.log")
            if blob.exists():
                content = blob.download_as_text()
                if len(content) > offset:
                    # Print new content
                    new_content = content[offset:]
                    sys.stdout.write(new_content)
                    sys.stdout.flush()
                    offset = len(content)

            # Check job status
            job = store.load(job_id)
            if job and job.status in (
                JobStatus.RUNNING,
                JobStatus.COMPLETED,
                JobStatus.FAILED,
                JobStatus.CANCELLED,
            ):
                # Print final log content
                blob = store.bucket.blob(f"jobs/{job_id}/logs/startup.log")
                if blob.exists():
                    content = blob.download_as_text()
                    if len(content) > offset:
                        sys.stdout.write(content[offset:])
                        sys.stdout.flush()
                break
        except Exception:
            pass

        time.sleep(2)


@click.command()
@click.option("--gpu", default=1, type=int, help="Number of GPUs")
@click.option("--gpu-type", default=None, help="GPU type (overrides config)")
@click.option("--machine-type", default=None, help="GCE machine type (overrides auto-select)")
@click.option("--image", default=None, help="Docker image (overrides config default)")
@click.option("--source-dir", default=".", help="Local source directory to sync")
@click.argument("command", nargs=-1, required=True)
@click.pass_context
def submit(ctx, gpu, gpu_type, machine_type, image, source_dir, command):
    """Submit a new job."""
    config: Config = ctx.obj["config"]
    if not config:
        click.echo("ERROR: Config not loaded. Run: gpuq init", err=True)
        raise SystemExit(1)

    # Resolve parameters
    gpu_type = gpu_type or config.default_gpu_type
    machine_type = machine_type or GPU_TYPE_TO_MACHINE_TYPE.get(
        gpu_type, config.default_machine_type
    )
    image = image or config.default_image
    source_dir = str(Path(source_dir).resolve())

    # Build Job object
    job_id = Job.generate_id()
    vm_name = Job.vm_name_from_id(job_id)
    remote_code_dir = "/home/gpuq_runner/code"

    job = Job(
        id=job_id,
        status=JobStatus.PENDING,
        created_at=datetime.datetime.utcnow().isoformat() + "Z",
        updated_at=datetime.datetime.utcnow().isoformat() + "Z",
        gpu_count=gpu,
        gpu_type=gpu_type,
        machine_type=machine_type,
        image=image,
        command=list(command),
        zone=config.zone,
        vm_name=vm_name,
        project=config.project,
        bucket=config.bucket,
        source_dir=source_dir,
        submitted_by=f"{os.environ.get('USER', 'unknown')}@{os.uname().nodename}",
    )

    store = JobStore(config.bucket, project=config.project)
    gcp = GCPClient(config.project, config.zone)

    # Save job as PENDING
    click.echo(f"Submitting job {job_id}...")
    store.save(job)

    # Ensure SSH keypair exists
    ssh_key_path = Path(config.ssh_key_path)
    ssh_pub_key_path = ssh_key_path.with_suffix(".pub")
    if not ssh_key_path.exists():
        _generate_ssh_keypair(ssh_key_path)

    ssh_pub_key = ssh_pub_key_path.read_text().strip()

    # Encode command and SSH key as base64 for safe metadata passing
    command_b64 = base64.b64encode(
        json.dumps(list(command)).encode()
    ).decode()

    ssh_pubkey_b64 = base64.b64encode(ssh_pub_key.encode()).decode()

    # Build metadata items string
    metadata_items = ",".join([
        f"job-id={job_id}",
        f"bucket={config.bucket}",
        f"docker-image={image}",
        f"command-b64={command_b64}",
        f"code-dir={remote_code_dir}",
        f"gpu-count={gpu}",
        f"ssh-pubkey-b64={ssh_pubkey_b64}",
    ])

    # Path to bundled entrypoint.sh
    script_path = Path(__file__).parent.parent / "vm" / "entrypoint.sh"

    # Create VM
    click.echo(f"Creating VM {vm_name} ({machine_type}, {gpu}x {gpu_type})...")
    try:
        gcp.create_vm(
            vm_name=vm_name,
            machine_type=machine_type,
            gpu_count=gpu,
            gpu_type=gpu_type,
            startup_script_path=str(script_path),
            metadata_items=metadata_items,
        )
    except Exception as e:
        click.echo(f"ERROR: Failed to create VM: {e}", err=True)
        store.update_status(job_id, JobStatus.FAILED, error_message="VM creation failed")
        raise SystemExit(1)

    # Wait for VM to accept SSH
    click.echo("Waiting for VM to be ready for SSH...")
    vm_ip = None
    for attempt in range(24):  # ~2 minutes
        vm_ip = gcp.get_vm_external_ip(vm_name)
        if vm_ip:
            break
        time.sleep(5)

    if not vm_ip:
        click.echo("ERROR: Could not get VM IP after 2 minutes.", err=True)
        store.update_status(job_id, JobStatus.FAILED, error_message="VM IP not available")
        gcp.delete_vm(vm_name)
        raise SystemExit(1)

    # Wait for SSH to be accepting connections
    click.echo(f"VM IP: {vm_ip}. Waiting for SSH (this may take 2-5 minutes)...")
    if not gcp.wait_for_ssh(vm_name, str(ssh_key_path), timeout_secs=300):
        click.echo("ERROR: SSH not available after 5 minutes.", err=True)
        store.update_status(job_id, JobStatus.FAILED, error_message="SSH not available")
        gcp.delete_vm(vm_name)
        raise SystemExit(1)

    # rsync local code to VM
    click.echo(f"Syncing {source_dir} to VM...")
    try:
        rsync_to_vm(
            local_dir=source_dir,
            vm_ip=vm_ip,
            remote_dir=remote_code_dir,
            ssh_key_path=str(ssh_key_path),
        )
    except Exception as e:
        click.echo(f"ERROR: rsync failed: {e}", err=True)
        store.update_status(job_id, JobStatus.FAILED, error_message=f"rsync failed: {e}")
        gcp.delete_vm(vm_name)
        raise SystemExit(1)

    # Write rsync-ready sentinel to GCS
    click.echo("Signaling rsync complete...")
    store.write_rsync_ready(job_id)

    click.echo(f"Job {job_id} submitted successfully.")
    click.echo(f"  VM:     {vm_name}")
    click.echo(f"  Image:  {image}")
    click.echo(f"  GPUs:   {gpu}x {gpu_type}")
    click.echo(f"  Logs:   gpuq logs {job_id}")
    click.echo(f"  Info:   gpuq info {job_id}")

    # Stream startup logs
    click.echo("\n[Startup Script Output]")
    try:
        _stream_startup_logs(store, job_id)
    except Exception as e:
        click.echo(f"Note: Could not stream logs: {e}", err=True)
