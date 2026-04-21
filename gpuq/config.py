from dataclasses import dataclass
from pathlib import Path
import yaml

# Project-local config (in current directory)
CONFIG_PATH = Path.cwd() / ".gpuq" / "config.yaml"
# Global SSH keys (shared across projects)
SSH_KEY_PATH = Path.home() / ".gpuq" / "id_rsa"


@dataclass
class Config:
    """Configuration for gpuq."""
    project: str
    zone: str
    bucket: str
    default_image: str = "python:3.10"
    default_machine_type: str = "n1-standard-8"
    default_gpu_type: str = "nvidia-tesla-t4"
    ssh_key_path: str = str(SSH_KEY_PATH)

    @classmethod
    def load(cls) -> "Config":
        """Load configuration from ~/.gpuq/config.yaml."""
        if not CONFIG_PATH.exists():
            raise FileNotFoundError(
                f"Config not found at {CONFIG_PATH}. "
                "Run: gpuq init"
            )
        with open(CONFIG_PATH) as f:
            data = yaml.safe_load(f)
        return cls(**data)
