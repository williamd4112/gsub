import click
from ..core.gcp import GCPClient
from ..core.storage import JobStore
from ..core.job import JobStatus


@click.command()
@click.argument("job_id")
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation")
@click.pass_context
def cancel(ctx, job_id, yes):
    """Cancel a running job and delete its VM."""
    config = ctx.obj["config"]
    if not config:
        click.echo("ERROR: Config not loaded. Run: gpuq init", err=True)
        raise SystemExit(1)

    store = JobStore(config.bucket, project=config.project)
    gcp = GCPClient(config.project, config.zone)

    job = store.load(job_id)
    if not job:
        click.echo(f"Job {job_id} not found.", err=True)
        raise SystemExit(1)

    terminal_statuses = {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}
    if job.status in terminal_statuses:
        click.echo(f"Job {job_id} is already in terminal state: {job.status.value}")
        return

    if not yes:
        click.confirm(f"Cancel job {job_id} and delete VM {job.vm_name}?", abort=True)

    click.echo(f"Deleting VM {job.vm_name}...")
    gcp.delete_vm(job.vm_name)

    store.update_status(job_id, JobStatus.CANCELLED)
    click.echo(f"Job {job_id} cancelled.")
