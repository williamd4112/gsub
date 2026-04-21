import click
from ..core.storage import JobStore


@click.command()
@click.argument("job_id")
@click.pass_context
def info(ctx, job_id):
    """Show detailed info about a job."""
    config = ctx.obj["config"]
    if not config:
        click.echo("ERROR: Config not loaded. Run: gpuq init", err=True)
        raise SystemExit(1)

    store = JobStore(config.bucket, project=config.project)
    job = store.load(job_id)

    if not job:
        click.echo(f"Job {job_id} not found.", err=True)
        raise SystemExit(1)

    fields = [
        ("Job ID",       job.id),
        ("Status",       job.status.value),
        ("Created",      job.created_at),
        ("Started",      job.started_at or "—"),
        ("Completed",    job.completed_at or "—"),
        ("Exit Code",    str(job.exit_code) if job.exit_code is not None else "—"),
        ("Image",        job.image),
        ("Command",      " ".join(job.command)),
        ("GPUs",         f"{job.gpu_count}x {job.gpu_type}"),
        ("Machine Type", job.machine_type),
        ("VM Name",      job.vm_name),
        ("Zone",         job.zone),
        ("Source Dir",   job.source_dir),
        ("Submitted By", job.submitted_by),
    ]
    if job.error_message:
        fields.append(("Error", job.error_message))

    max_key = max(len(k) for k, _ in fields)
    for key, val in fields:
        click.echo(f"  {key:<{max_key + 2}}{val}")
