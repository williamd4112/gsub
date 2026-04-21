import click
from .config import Config
from .commands.submit import submit
from .commands.list import list_cmd
from .commands.cancel import cancel
from .commands.logs import logs
from .commands.info import info
from .commands.init import init


@click.group()
@click.pass_context
def cli(ctx):
    """gpuq: Lightweight GCP experiment job manager."""
    ctx.ensure_object(dict)
    try:
        ctx.obj["config"] = Config.load()
    except FileNotFoundError:
        # Allow 'gpuq init' to run without config
        ctx.obj["config"] = None


cli.add_command(init)
cli.add_command(submit)
cli.add_command(list_cmd, name="list")
cli.add_command(cancel)
cli.add_command(logs)
cli.add_command(info)


def main():
    cli()


if __name__ == "__main__":
    main()
