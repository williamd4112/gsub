import json
import datetime
import time
from typing import List, Optional
from google.cloud import storage as gcs
from .job import Job, JobStatus


class JobStore:
    """Handle all GCS operations for job metadata, logs, and state."""

    def __init__(self, bucket_name: str, project: Optional[str] = None):
        self.client = gcs.Client(project=project)
        self.bucket = self.client.bucket(bucket_name)
        self.bucket_name = bucket_name

    def _job_blob(self, job_id: str):
        """Get GCS blob reference for job.json."""
        return self.bucket.blob(f"jobs/{job_id}/job.json")

    def save(self, job: Job) -> None:
        """Save or update a job's metadata to GCS."""
        job.updated_at = datetime.datetime.utcnow().isoformat() + "Z"
        blob = self._job_blob(job.id)
        blob.upload_from_string(
            json.dumps(job.to_dict(), indent=2),
            content_type="application/json"
        )

    def load(self, job_id: str) -> Optional[Job]:
        """Load a job from GCS, or None if not found."""
        blob = self._job_blob(job_id)
        if not blob.exists():
            return None
        data = json.loads(blob.download_as_text())
        return Job.from_dict(data)

    def list_all(self) -> List[Job]:
        """List all jobs sorted by creation time (newest first)."""
        blobs = self.client.list_blobs(
            self.bucket_name, prefix="jobs/", delimiter="/"
        )
        # Collect job IDs from directory prefixes
        job_ids = []
        for prefix in blobs.prefixes:
            # prefix looks like "jobs/job-20260421-143022-a3f2/"
            parts = prefix.strip("/").split("/")
            if len(parts) == 2:
                job_ids.append(parts[1])

        # Load all jobs
        jobs = []
        for job_id in job_ids:
            job = self.load(job_id)
            if job:
                jobs.append(job)
        # Sort by creation time, newest first
        jobs.sort(key=lambda j: j.created_at, reverse=True)
        return jobs

    def update_status(
        self,
        job_id: str,
        status: JobStatus,
        exit_code: Optional[int] = None,
        error_message: Optional[str] = None,
    ) -> None:
        """Update a job's status and optionally exit code / error message."""
        job = self.load(job_id)
        if not job:
            return
        job.status = status
        if status == JobStatus.RUNNING:
            job.started_at = datetime.datetime.utcnow().isoformat() + "Z"
        if status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
            job.completed_at = datetime.datetime.utcnow().isoformat() + "Z"
        if exit_code is not None:
            job.exit_code = exit_code
        if error_message is not None:
            job.error_message = error_message
        self.save(job)

    def write_rsync_ready(self, job_id: str) -> None:
        """Write the rsync-ready sentinel file to signal VM that code sync is complete."""
        blob = self.bucket.blob(f"jobs/{job_id}/rsync-ready")
        blob.upload_from_string("ready")

    def append_log(self, job_id: str, log_name: str, text: str) -> None:
        """Append text to a log file in GCS."""
        blob = self.bucket.blob(f"jobs/{job_id}/logs/{log_name}")
        try:
            existing = blob.download_as_text()
        except Exception:
            existing = ""
        blob.upload_from_string(existing + text)

    def stream_log(self, job_id: str, log_name: str):
        """
        Generator that yields new log content as it appears in GCS.
        Polls every 2 seconds and yields only bytes beyond previously-seen offset.
        """
        blob = self.bucket.blob(f"jobs/{job_id}/logs/{log_name}")
        offset = 0
        while True:
            try:
                content = blob.download_as_text()
                if len(content) > offset:
                    yield content[offset:]
                    offset = len(content)
            except Exception:
                pass
            time.sleep(2)
