import click
import sys
from google.cloud import storage as gcs


@click.command()
@click.argument("job_id")
@click.option("-f", "--follow", is_flag=True, help="Stream logs in real time")
@click.option("--startup", is_flag=True, help="Show startup script logs instead of container logs")
@click.pass_context
def logs(ctx, job_id, follow, startup):
    """Show logs for a job."""
    config = ctx.obj["config"]
    if not config:
        click.echo("ERROR: Config not loaded. Run: gpuq init", err=True)
        raise SystemExit(1)

    log_name = "startup.log" if startup else "container.log"

    if follow:
        click.echo(f"[gpuq] Streaming {log_name} for {job_id} (Ctrl+C to stop)...")
        try:
            from ..core.storage import JobStore
            store = JobStore(config.bucket, project=config.project)
            for chunk in store.stream_log(job_id, log_name):
                sys.stdout.write(chunk)
                sys.stdout.flush()
        except KeyboardInterrupt:
            click.echo("\n[gpuq] Stream stopped.")
    else:
        client = gcs.Client(project=config.project)
        bucket = client.bucket(config.bucket)
        blob = bucket.blob(f"jobs/{job_id}/logs/{log_name}")
        if not blob.exists():
            click.echo(f"No logs yet for {job_id}.")
            return
        click.echo(blob.download_as_text(), nl=False)
