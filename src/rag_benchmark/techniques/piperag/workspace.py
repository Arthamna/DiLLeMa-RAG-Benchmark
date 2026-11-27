"""Run vendored upstream PipeRAG scripts inside the upstream ``$WORKSPACE`` layout.

Upstream assumes one repository root (``$WORKSPACE``) that contains ``src/``,
``qa/``, ``inference/``, ``data/model/`` and ``data/datasets/``, and that every
script runs from its own directory. The ``piperag`` image copies
the upstream parts of ``techniques/piperag`` (``src/``, ``qa/``,
``inference/``, ``data/model/retro.json``) to ``/workspace``; each ``docker compose run`` adds these
bind mounts (see ``Workspace.mounts``):

=====================================  =========================================
host                                   container
=====================================  =========================================
``retro.model_dir``                    ``/workspace/data/model`` (read-only)
``retro.data_dir``                     ``/workspace/data/datasets``
``retro.data_dir/_onnx/encoder``       ``/workspace/src/onnx_retro_encoder``
``retro.data_dir/_onnx/decoder``       ``/workspace/src/onnx_retro_decoder``
``retro.data_dir/_performance``        ``/workspace/inference/performance``
``retro.data_dir/_plots``              ``/workspace/plots``
=====================================  =========================================

With ``executor: local`` the commands run directly (the caller is already inside
such a workspace, e.g. a shell in the container) and ``WORKSPACE`` must be set.
"""

from __future__ import annotations

import logging
import os
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

LOGGER = logging.getLogger(__name__)
CONTAINER_WORKSPACE = PurePosixPath("/workspace")
VENDOR_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True, slots=True)
class Workspace:
    data_dir: Path
    model_dir: Path | None = None
    executor: str = "docker"
    compose_service: str = "piperag"
    compose_file: Path | None = None

    @property
    def root(self) -> PurePosixPath:
        if self.executor == "local":
            value = os.getenv("WORKSPACE")
            if not value:
                raise RuntimeError("retro.executor=local requires WORKSPACE to point at the vendored upstream tree")
            return PurePosixPath(Path(value).as_posix())
        return CONTAINER_WORKSPACE

    @property
    def datasets(self) -> PurePosixPath:
        return self.root / "data" / "datasets"

    def host_path(self, relative: str | PurePosixPath) -> Path:
        """Host location of a path under ``data/datasets``."""

        return self.data_dir / Path(str(relative))

    def container_path(self, relative: str | PurePosixPath) -> str:
        """Container location of a path under ``data/datasets``."""

        return str(self.datasets / PurePosixPath(str(relative)))

    def performance_host_dir(self) -> Path:
        return self.data_dir / "_performance"

    def plots_host_dir(self) -> Path:
        return self.data_dir / "_plots"

    def ensure_host_dirs(self) -> None:
        for path in (self.data_dir, self.data_dir / "_onnx" / "encoder", self.data_dir / "_onnx" / "decoder",
                     self.performance_host_dir(), self.plots_host_dir()):
            path.mkdir(parents=True, exist_ok=True)

    def mounts(self) -> list[tuple[Path, str]]:
        """Host → container bind mounts; derived from config so host and container always agree."""

        root = str(CONTAINER_WORKSPACE)
        mounts = [
            (self.data_dir, f"{root}/data/datasets"),
            (self.data_dir / "_onnx" / "encoder", f"{root}/src/onnx_retro_encoder"),
            (self.data_dir / "_onnx" / "decoder", f"{root}/src/onnx_retro_decoder"),
            (self.performance_host_dir(), f"{root}/inference/performance"),
            (self.plots_host_dir(), f"{root}/plots"),
        ]
        if self.model_dir is not None:
            mounts.insert(0, (self.model_dir, f"{root}/data/model"))
        return mounts

    def shell(self, script: str, env: dict[str, str] | None = None) -> list[str]:
        """Run a multi-command shell script with ``$WORKSPACE`` as the working directory."""

        body = f"cd {shlex.quote(str(self.root))} && {script}"
        if self.executor == "local":
            return ["bash", "-c", body]
        compose = ["docker", "compose"] + (["-f", str(self.compose_file)] if self.compose_file else [])
        command = compose + ["run", "--rm", "-T"]
        for host, container in self.mounts():
            suffix = ":ro" if container.endswith("/data/model") else ""
            command += ["-v", f"{Path(host).resolve()}:{container}{suffix}"]
        for key, value in sorted((env or {}).items()):
            command += ["-e", f"{key}={value}"]
        return command + [self.compose_service, "bash", "-c", body]

    def run(self, command: list[str], log_path: Path | None = None, env: dict[str, str] | None = None) -> str:
        LOGGER.info("Running upstream PipeRAG: %s", shlex.join(command))
        process_env = dict(os.environ)
        if self.executor == "local":
            process_env.update(env or {})
        completed = subprocess.run(
            command, env=process_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", check=False,
        )
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(f"$ {shlex.join(command)}\n{completed.stdout}\n")
        if completed.returncode != 0:
            tail = "\n".join(completed.stdout.splitlines()[-40:])
            raise RuntimeError(f"Upstream PipeRAG command failed ({completed.returncode}): {shlex.join(command)}\n{tail}")
        return completed.stdout
