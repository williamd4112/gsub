import uuid
import datetime
from dataclasses import dataclass, asdict
from typing import Optional, List
from enum import Enum


class JobStatus(str, Enum):
    PENDING    = "PENDING"
    STARTING   = "STARTING"
    SYNCING    = "SYNCING"
    RUNNING    = "RUNNING"
    COMPLETED  = "COMPLETED"
    FAILED     = "FAILED"
    CANCELLED  = "CANCELLED"


@dataclass
class Job:
    id: str
    status: JobStatus
    created_at: str
    updated_at: str
    gpu_count: int
    gpu_type: str
    machine_type: str
    image: str
    command: List[str]
    zone: str
    vm_name: str
    project: str
    bucket: str
    source_dir: str
    submitted_by: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    exit_code: Optional[int] = None
    error_message: Optional[str] = None

    @staticmethod
    def generate_id() -> str:
        """Generate a unique job ID."""
        ts = datetime.datetime.utcnow().strftime("%Y%m%d-%H%M%S")
        suffix = uuid.uuid4().hex[:4]
        return f"job-{ts}-{suffix}"

    @staticmethod
    def vm_name_from_id(job_id: str) -> str:
        """Convert job ID to GCP VM name (GCP limits to 63 chars, lowercase, no underscores)."""
        return f"gpuq-{job_id}"

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        d = asdict(self)
        d["status"] = self.status.value
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Job":
        """Create Job from dictionary (e.g., from JSON)."""
        d["status"] = JobStatus(d["status"])
        return cls(**d)
