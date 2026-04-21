import click
import yaml
import subprocess
from pathlib import Path
from ..config import CONFIG_PATH, SSH_KEY_PATH
from ..core.gcp import GCPClient


def get_gcp_project_and_account():
    """Auto-detect GCP project and account from gcloud default."""
    try:
        project_result = subprocess.run(
            ["gcloud", "config", "get-value", "project"],
            capture_output=True,
            text=True,
            check=True
        )
        project = project_result.stdout.strip()

        account_result = subprocess.run(
            ["gcloud", "config", "get-value", "account"],
            capture_output=True,
            text=True,
            check=True
        )
        account = account_result.stdout.strip()

        if not project:
            raise ValueError("No default project set")
        return project, account
    except Exception:
        return None, None


def generate_bucket_name():
    """Generate bucket name from project and username."""
    try:
        result = subprocess.run(
            ["whoami"],
            capture_output=True,
            text=True,
            check=True
        )
        username = result.stdout.strip()
    except Exception:
        username = "user"

    # Get current directory name as project hint
    project_dir = Path.cwd().name
    bucket = f"gpuq-{project_dir}-{username}".lower()
    return bucket


@click.command()
def init():
    """Initialize gpuq configuration and SSH keys."""
    click.echo("=== gpuq initialization ===\n")

    # Auto-detect project and account
    project, account = get_gcp_project_and_account()
    if project:
        click.echo(f"✓ Detected GCP project: {project}")
        click.echo(f"✓ Using account: {account}")
        verified = click.confirm("Is this the correct GCP project and account?", default=True)
        if not verified:
            click.echo("\nTo use a different GCP config, run:")
            click.echo("  gcloud config set project <PROJECT_ID>")
            click.echo("  gcloud config set account <ACCOUNT_EMAIL>")
            raise click.Abort()
    else:
        click.echo("❌ Could not auto-detect GCP project.")
        click.echo("Set your default project with:")
        click.echo("  gcloud config set project <PROJECT_ID>")
        raise click.Abort()

    zone = click.prompt("GCP Zone", type=str, default="us-central1-a")

    # Auto-generate bucket name
    suggested_bucket = generate_bucket_name()
    bucket = click.prompt(
        f"GCS Bucket name (for job metadata/logs)",
        type=str,
        default=suggested_bucket
    )

    default_image = click.prompt(
        "Default Docker image",
        type=str,
        default="python:3.10"
    )
    default_machine_type = click.prompt(
        "Default machine type",
        type=str,
        default="n1-standard-8"
    )
    default_gpu_type = click.prompt(
        "Default GPU type",
        type=str,
        default="nvidia-tesla-t4"
    )

    # Create local .gpuq config directory
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Write config to .gpuq/config.yaml (project-local)
    config = {
        "project": project,
        "zone": zone,
        "bucket": bucket,
        "default_image": default_image,
        "default_machine_type": default_machine_type,
        "default_gpu_type": default_gpu_type,
        "ssh_key_path": str(SSH_KEY_PATH),
    }
    with open(CONFIG_PATH, "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    click.echo(f"\n✓ Config written to {CONFIG_PATH}")

    # Generate SSH keys in global ~/.gpuq if they don't exist
    if not SSH_KEY_PATH.exists():
        click.echo("\nGenerating global SSH keypair...")
        SSH_KEY_PATH.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["ssh-keygen", "-t", "ed25519", "-f", str(SSH_KEY_PATH), "-N", ""],
            check=True
        )
        click.echo(f"✓ SSH key pair generated at {SSH_KEY_PATH}")
    else:
        click.echo(f"✓ SSH key pair already exists at {SSH_KEY_PATH}")

    # Create GCS bucket
    click.echo(f"\nCreating GCS bucket '{bucket}'...")
    try:
        gcp = GCPClient(project, zone)
        gcp.create_bucket(bucket)
        click.echo(f"✓ GCS bucket is ready: gs://{bucket}")
    except Exception as e:
        click.echo(f"❌ Failed to create bucket: {e}")
        click.echo("   You can create it manually with:")
        click.echo(f"   gcloud storage buckets create gs://{bucket} --project={project}")
        raise

    click.echo("\n✓ gpuq is ready to use!")
    click.echo(f"  Try: gpuq submit --gpu 1 -- echo hello")
