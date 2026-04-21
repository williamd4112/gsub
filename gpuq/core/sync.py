import subprocess
from typing import Optional, List


def rsync_to_vm(
    local_dir: str,
    vm_ip: str,
    remote_dir: str,
    ssh_key_path: str,
    remote_user: str = "gpuq_runner",
    exclude_patterns: Optional[List[str]] = None,
) -> None:
    """
    rsync local_dir to vm_ip:remote_dir using the provided SSH key.
    Raises subprocess.CalledProcessError on failure.
    """
    if exclude_patterns is None:
        exclude_patterns = [
            ".git/",
            "__pycache__/",
            "*.pyc",
            ".venv/",
            "venv/",
            "node_modules/",
            ".DS_Store",
            ".pytest_cache/",
            ".egg-info/",
            "*.egg",
        ]

    ssh_cmd = (
        f"ssh -i {ssh_key_path} "
        "-o StrictHostKeyChecking=no "
        "-o UserKnownHostsFile=/dev/null "
        "-o ConnectTimeout=10"
    )

    cmd = ["rsync", "-az", "--progress", "-e", ssh_cmd]
    for pattern in exclude_patterns:
        cmd += [f"--exclude={pattern}"]
    cmd += [
        f"{local_dir.rstrip('/')}/",
        f"{remote_user}@{vm_ip}:{remote_dir}/",
    ]
    subprocess.run(cmd, check=True)
