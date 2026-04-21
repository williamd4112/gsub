import subprocess
from typing import List, Optional


class GCPClient:
    """Wrapper for gcloud compute commands."""

    def __init__(self, project: str, zone: str):
        self.project = project
        self.zone = zone

    def _run(self, cmd: List[str], check: bool = True) -> subprocess.CompletedProcess:
        """Run a command and return CompletedProcess."""
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if check and result.returncode != 0:
            error_msg = result.stderr if result.stderr else result.stdout
            raise RuntimeError(f"Command failed: {error_msg}")
        return result

    def create_vm(
        self,
        vm_name: str,
        machine_type: str,
        gpu_count: int,
        gpu_type: str,
        image_family: str = None,
        image_project: str = None,
        startup_script_path: str = None,
        startup_script_content: str = None,
        service_account: Optional[str] = None,
        boot_disk_size_gb: int = 50,
        metadata_items: Optional[str] = None,
    ) -> None:
        """Create a GCP VM with the specified configuration."""
        # Use Deep Learning VM image if GPUs are requested, otherwise use standard Debian
        if image_family is None:
            if gpu_count > 0:
                image_family = "common-cu129-ubuntu-2204-nvidia-580"
                image_project = "deeplearning-platform-release"
            else:
                image_family = "debian-11"
                image_project = "debian-cloud"
        cmd = [
            "gcloud", "compute", "instances", "create", vm_name,
            f"--project={self.project}",
            f"--zone={self.zone}",
            f"--machine-type={machine_type}",
            f"--image-family={image_family}",
            f"--image-project={image_project}",
            f"--boot-disk-size={boot_disk_size_gb}GB",
            "--boot-disk-type=pd-ssd",
            "--scopes=cloud-platform",
            "--maintenance-policy=TERMINATE",
        ]
        if gpu_count > 0:
            cmd += [f"--accelerator=type={gpu_type},count={gpu_count}"]
        if startup_script_path:
            cmd += [f"--metadata-from-file=startup-script={startup_script_path}"]
        elif startup_script_content:
            cmd += [f"--metadata=startup-script={startup_script_content}"]

        # Combine all metadata into a single flag
        all_metadata = "enable-oslogin=False"
        if metadata_items:
            all_metadata += f",{metadata_items}"
        cmd.append(f"--metadata={all_metadata}")

        if service_account:
            cmd += [f"--service-account={service_account}"]
        self._run(cmd)

    def delete_vm(self, vm_name: str) -> None:
        """Delete a GCP VM."""
        cmd = [
            "gcloud", "compute", "instances", "delete", vm_name,
            f"--project={self.project}",
            f"--zone={self.zone}",
            "--quiet",
        ]
        self._run(cmd, check=False)

    def get_vm_external_ip(self, vm_name: str) -> Optional[str]:
        """Get the external IP of a running VM."""
        cmd = [
            "gcloud", "compute", "instances", "describe", vm_name,
            f"--project={self.project}",
            f"--zone={self.zone}",
            "--format=get(networkInterfaces[0].accessConfigs[0].natIP)",
        ]
        result = self._run(cmd, check=False)
        ip = result.stdout.strip()
        return ip if ip else None

    def vm_exists(self, vm_name: str) -> bool:
        """Check if a VM exists."""
        cmd = [
            "gcloud", "compute", "instances", "describe", vm_name,
            f"--project={self.project}",
            f"--zone={self.zone}",
            "--format=get(name)",
        ]
        result = self._run(cmd, check=False)
        return result.returncode == 0

    def wait_for_ssh(self, vm_name: str, ssh_key_path: str, timeout_secs: int = 120) -> bool:
        """Poll until SSH is available on the VM."""
        import time
        import sys
        deadline = time.time() + timeout_secs
        attempt = 0
        while time.time() < deadline:
            ip = self.get_vm_external_ip(vm_name)
            if ip:
                result = subprocess.run(
                    [
                        "ssh", "-i", ssh_key_path,
                        "-o", "StrictHostKeyChecking=no",
                        "-o", "ConnectTimeout=5",
                        "-o", "UserKnownHostsFile=/dev/null",
                        f"gpuq_runner@{ip}",
                        "echo ok",
                    ],
                    capture_output=True, text=True
                )
                if result.returncode == 0:
                    return True
            attempt += 1
            elapsed = int(time.time() - (deadline - timeout_secs))
            sys.stdout.write(f"\r  Attempt {attempt} ({elapsed}s elapsed)...")
            sys.stdout.flush()
            time.sleep(5)
        sys.stdout.write("\n")
        return False

    def create_bucket(self, bucket_name: str) -> bool:
        """Create a GCS bucket. Returns True if created or already exists."""
        cmd = [
            "gcloud", "storage", "buckets", "create",
            f"gs://{bucket_name}",
            f"--project={self.project}",
            "--location=us-central1",
        ]
        result = self._run(cmd, check=False)

        if result.returncode == 0:
            return True

        # Check if error is "already exists"
        if "already exists" in result.stderr.lower():
            return True

        # Otherwise, it's a real error
        raise RuntimeError(f"Failed to create bucket: {result.stderr}")
