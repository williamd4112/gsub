import click
from ..core.storage import JobStore
from ..core.job import JobStatus


STATUS_COLOR = {
    JobStatus.PENDING:   "yellow",
    JobStatus.STARTING:  "yellow",
    JobStatus.SYNCING:   "cyan",
    JobStatus.RUNNING:   "green",
    JobStatus.COMPLETED: "bright_green",
    JobStatus.FAILED:    "red",
    JobStatus.CANCELLED: "white",
}


@click.command(name="list")
@click.option("--all", "show_all", is_flag=True, help="Show completed/failed jobs too")
@click.option("--limit", default=20, help="Max jobs to show")
@click.pass_context
def list_cmd(ctx, show_all, limit):
    """List jobs."""
    config = ctx.obj["config"]
    if not config:
        click.echo("ERROR: Config not loaded. Run: gpuq init", err=True)
        raise SystemExit(1)

    store = JobStore(config.bucket, project=config.project)
    jobs = store.list_all()

    if not show_all:
        active_statuses = {JobStatus.PENDING, JobStatus.STARTING,
                           JobStatus.SYNCING, JobStatus.RUNNING}
        active_jobs = [j for j in jobs if j.status in active_statuses]
        jobs = active_jobs if active_jobs else jobs[:limit]

    jobs = jobs[:limit]

    if not jobs:
        click.echo("No jobs found.")
        return

    # Header
    fmt = "{:<30} {:<12} {:<20} {:<20} {}"
    click.echo(fmt.format("JOB ID", "STATUS", "CREATED", "GPU", "IMAGE"))
    click.echo("-" * 110)
    for job in jobs:
        color = STATUS_COLOR.get(job.status, "white")
        status_str = click.style(job.status.value, fg=color)
        created = job.created_at[:16].replace("T", " ")
        gpu_str = f"{job.gpu_count}x {job.gpu_type.split('-')[-1]}"
        image_short = job.image.split("/")[-1][:20]
        click.echo(fmt.format(
            job.id, status_str, created, gpu_str, image_short
        ))
