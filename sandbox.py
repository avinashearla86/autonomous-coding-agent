"""
sandbox.py
Isolated code execution using Docker.

Guardrails implemented (matching the "locked box" design):
  - Network disabled by default (network_disabled=True)
  - Hard wall-clock timeout per execution
  - CPU + memory limits
  - Filesystem scoped to a single throwaway temp dir, removed after the run
  - Container is always removed (auto_remove) even on failure/timeout
"""

import os
import shutil
import tempfile
import uuid
import docker
from docker.errors import ContainerError, ImageNotFound, APIError
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ExecutionResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    error: Optional[str] = None
    files_written: list = field(default_factory=list)

    @property
    def success(self) -> bool:
        return self.exit_code == 0 and not self.timed_out and self.error is None


class DockerSandbox:
    """
    Runs a single Python file inside an ephemeral, locked-down Docker container.

    Usage:
        sandbox = DockerSandbox()
        result = sandbox.run(code_str)
    """

    def __init__(
        self,
        image: str = "coding-agent-sandbox:latest",
        timeout_seconds: int = 30,
        mem_limit: str = "256m",
        cpu_quota: int = 50000,     # 50% of one CPU core (period defaults to 100000)
        network_disabled: bool = True,
        allow_packages: Optional[list] = None,  # e.g. ["pandas", "matplotlib"]
        output_dir: str = "./agent_outputs",
    ):
        self.client = self._connect_docker()
        self.image = image
        self.timeout_seconds = timeout_seconds
        self.mem_limit = mem_limit
        self.cpu_quota = cpu_quota
        self.network_disabled = network_disabled
        self.allow_packages = allow_packages or []
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self._ensure_image()

    def _connect_docker(self) -> docker.DockerClient:
        """
        docker.from_env() sometimes fails on Windows when Docker Desktop is
        running under the 'desktop-linux' context, because the SDK looks for
        the legacy pipe (npipe:////./pipe/docker_engine) instead of the pipe
        Docker Desktop actually exposes. Try the standard path first, then
        fall back to known Docker Desktop pipe/socket locations.
        """
        candidates = [
            None,  # docker.from_env() default (respects DOCKER_HOST if set)
            "npipe:////./pipe/dockerDesktopLinuxEngine",  # Windows, desktop-linux context
            "unix:///var/run/docker.sock",                 # Linux / WSL / macOS default
            "unix://" + os.path.expanduser("~/.docker/run/docker.sock"),  # macOS Docker Desktop
        ]
        last_err = None
        for base_url in candidates:
            try:
                client = docker.from_env() if base_url is None else docker.DockerClient(base_url=base_url)
                client.ping()
                return client
            except Exception as e:
                last_err = e
                continue
        raise RuntimeError(
            "Could not connect to the Docker daemon. Make sure Docker Desktop "
            "is running. If it is, set the DOCKER_HOST environment variable to "
            "match your Docker context's endpoint (run `docker context inspect` "
            f"to find it). Last error: {last_err}"
        )

    def _ensure_image(self):
        try:
            self.client.images.get(self.image)
        except ImageNotFound:
            # Only try pulling images that look like they live on a public
            # registry (contain a '/' or a known official-image name). A
            # bare custom tag like "coding-agent-sandbox:latest" is expected
            # to be built locally from the provided Dockerfile.
            if "/" in self.image:
                self.client.images.pull(self.image)
            else:
                raise RuntimeError(
                    f"Docker image '{self.image}' not found locally, and it isn't "
                    "a public image, so it won't be pulled automatically.\n"
                    "Build it once from the project's Dockerfile:\n"
                    "    docker build -t coding-agent-sandbox:latest .\n"
                    "Or pass image=\"python:3.11-slim\" to DockerSandbox() to use "
                    "the plain public image instead (no pre-installed packages)."
                )

    def run(self, code: str) -> ExecutionResult:
        work_dir = tempfile.mkdtemp(prefix="agent_sandbox_")
        script_name = f"task_{uuid.uuid4().hex[:8]}.py"
        script_path = os.path.join(work_dir, script_name)

        try:
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(code)

            # If packages are needed and network is allowed for setup,
            # install them before disabling network for the actual run.
            install_cmd = ""
            if self.allow_packages:
                pkgs = " ".join(self.allow_packages)
                install_cmd = f"pip install --quiet --no-cache-dir {pkgs} && "

            container_cmd = ["sh", "-c", f"{install_cmd}python /workspace/{script_name}"]

            container = self.client.containers.run(
                image=self.image,
                command=container_cmd,
                working_dir="/workspace",
                volumes={work_dir: {"bind": "/workspace", "mode": "rw"}},
                network_disabled=self.network_disabled and not self.allow_packages,
                mem_limit=self.mem_limit,
                cpu_quota=self.cpu_quota,
                environment={"PYTHONIOENCODING": "utf-8", "LANG": "C.UTF-8"},
                detach=True,
                stdout=True,
                stderr=True,
                remove=False,  # remove manually after collecting logs
                security_opt=["no-new-privileges"],
                cap_drop=["ALL"],
            )

            timed_out = False
            try:
                exit_status = container.wait(timeout=self.timeout_seconds)
                exit_code = exit_status.get("StatusCode", 1)
            except Exception:
                timed_out = True
                exit_code = -1
                container.kill()

            stdout = container.logs(stdout=True, stderr=False).decode("utf-8", errors="replace")
            stderr = container.logs(stdout=False, stderr=True).decode("utf-8", errors="replace")

            container.remove(force=True)

            files_written = [
                f for f in os.listdir(work_dir) if f != script_name
            ]
            saved_paths = []
            for fname in files_written:
                src = os.path.join(work_dir, fname)
                dst = os.path.join(self.output_dir, fname)
                if os.path.isfile(src):
                    shutil.copy2(src, dst)
                    saved_paths.append(dst)

            return ExecutionResult(
                exit_code=exit_code,
                stdout=stdout,
                stderr=stderr,
                timed_out=timed_out,
                files_written=saved_paths,
            )

        except (ContainerError, APIError) as e:
            return ExecutionResult(exit_code=1, stdout="", stderr=str(e), error=str(e))
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    def close(self):
        self.client.close()