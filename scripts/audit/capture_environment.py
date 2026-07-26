#!/usr/bin/env python3
"""Capture a secret-minimal, hash-bound local build environment manifest."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
from typing import Any, Sequence


SCHEMA_VERSION = 1
COMMAND_TIMEOUT_SECONDS = 20


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def run_command(arguments: Sequence[str], cwd: Path) -> dict[str, Any]:
    executable = shutil.which(arguments[0])
    if executable is None:
        return {
            "argv": list(arguments),
            "status": "not_found",
            "exit_code": None,
            "stdout": "",
            "stderr": "",
        }
    environment = {
        "LC_ALL": "C",
        "LANG": "C",
        "PATH": os.environ.get("PATH", ""),
    }
    try:
        completed = subprocess.run(
            [executable, *arguments[1:]],
            cwd=cwd,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
            timeout=COMMAND_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as error:
        return {
            "argv": list(arguments),
            "resolved_executable": executable,
            "status": "timeout",
            "exit_code": None,
            "stdout": error.stdout or "",
            "stderr": error.stderr or "",
        }
    return {
        "argv": list(arguments),
        "resolved_executable": executable,
        "status": "ok" if completed.returncode == 0 else "failed",
        "exit_code": completed.returncode,
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
    }


def git_bytes(arguments: Sequence[str], source_root: Path) -> bytes:
    completed = subprocess.run(
        ["git", *arguments],
        cwd=source_root,
        env={
            "LC_ALL": "C",
            "LANG": "C",
            "PATH": os.environ.get("PATH", ""),
        },
        check=True,
        capture_output=True,
    )
    return completed.stdout


def source_identity(source_root: Path) -> dict[str, Any]:
    inside = run_command(
        ["git", "rev-parse", "--is-inside-work-tree"], source_root
    )
    if inside["status"] != "ok" or inside["stdout"] != "true":
        return {
            "git_repository": False,
            "git_sha": None,
            "git_dirty": None,
            "tracked_tree_sha256": None,
            "working_tree_status_sha256": None,
        }

    git_sha = git_bytes(["rev-parse", "HEAD"], source_root).decode().strip()
    status = git_bytes(["status", "--porcelain=v1", "-z"], source_root)
    tracked_names = [
        Path(item.decode("utf-8", errors="surrogateescape"))
        for item in git_bytes(["ls-files", "-z"], source_root).split(b"\0")
        if item
    ]
    digest = hashlib.sha256()
    for relative in sorted(tracked_names, key=lambda item: item.as_posix()):
        absolute = source_root / relative
        if not absolute.is_file():
            continue
        encoded_name = relative.as_posix().encode(
            "utf-8", errors="surrogateescape"
        )
        digest.update(len(encoded_name).to_bytes(8, "big"))
        digest.update(encoded_name)
        with absolute.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
    return {
        "git_repository": True,
        "git_sha": git_sha,
        "git_dirty": bool(status),
        "tracked_tree_sha256": digest.hexdigest(),
        # Store only a digest: status output can disclose an unrelated
        # credential-bearing filename in a developer worktree.
        "working_tree_status_sha256": sha256_bytes(status),
    }


def os_release() -> dict[str, str]:
    result: dict[str, str] = {}
    path = Path("/etc/os-release")
    if not path.is_file():
        return result
    allowed = {"ID", "VERSION_ID", "PRETTY_NAME"}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        key, separator, value = line.partition("=")
        if separator and key in allowed:
            result[key.lower()] = value.strip().strip('"')
    return result


def artifact(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"path": str(path), "present": False, "sha256": None, "bytes": 0}
    return {
        "path": str(path.resolve()),
        "present": True,
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }


def toolkit_artifacts(cuquantum_root: Path | None) -> dict[str, Any]:
    cuda_root = Path("/usr/local/cuda")
    cub_version = cuda_root / "include/cub/version.cuh"
    if not cub_version.is_file():
        cub_version = cuda_root / "include/cccl/cub/version.cuh"
    cuda_candidates = {
        "cuda_version_json": cuda_root / "version.json",
        "cub_version_header": cub_version,
        "cuda_runtime_header": cuda_root / "include/cuda_runtime_api.h",
    }
    result: dict[str, Any] = {
        name: artifact(path) for name, path in cuda_candidates.items()
    }
    if cuquantum_root is None:
        result["custatevec_header"] = {
            "path": None,
            "present": False,
            "sha256": None,
            "bytes": 0,
        }
        result["custatevec_library"] = {
            "path": None,
            "present": False,
            "sha256": None,
            "bytes": 0,
        }
        return result

    root = cuquantum_root.resolve()
    result["custatevec_header"] = artifact(root / "include/custatevec.h")
    libraries = sorted((root / "lib").glob("libcustatevec.so.*"))
    if not libraries:
        libraries = sorted((root / "lib64").glob("libcustatevec.so.*"))
    result["custatevec_library"] = artifact(libraries[-1]) if libraries else {
        "path": str(root / "lib/libcustatevec.so"),
        "present": False,
        "sha256": None,
        "bytes": 0,
    }
    return result


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(value, output, sort_keys=True, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-root", default=Path.cwd(), type=Path)
    parser.add_argument("--cuquantum-root", type=Path)
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    source_root = arguments.source_root.resolve()
    if not (source_root / "CMakeLists.txt").is_file():
        raise ValueError("source root does not contain CMakeLists.txt")

    commands = {
        "cxx": ["c++", "--version"],
        "cmake": ["cmake", "--version"],
        "ninja": ["ninja", "--version"],
        "nvcc": ["nvcc", "--version"],
        "json_c": ["pkg-config", "--modversion", "json-c"],
        "nvidia_smi": [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ],
        "nvpmodel": ["nvpmodel", "-q"],
    }
    command_results = {
        name: run_command(command, source_root)
        for name, command in commands.items()
    }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "record_type": "sparseq_local_environment",
        "captured_at_utc": dt.datetime.now(dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z"),
        "capture_euid": os.geteuid(),
        "source_root": str(source_root),
        "source": source_identity(source_root),
        "host": {
            "hostname": platform.node(),
            "machine": platform.machine(),
            "kernel_release": platform.release(),
            "kernel_version": platform.version(),
            "os_release": os_release(),
        },
        "commands": command_results,
        "artifacts": toolkit_artifacts(arguments.cuquantum_root),
        "environment_capture_policy": (
            "fixed command outputs and whitelisted host fields only; "
            "no ambient environment variables are serialized"
        ),
    }
    atomic_write_json(arguments.output.resolve(), manifest)
    print(
        json.dumps(
            {
                "status": "PASS",
                "output": str(arguments.output.resolve()),
                "git_sha": manifest["source"]["git_sha"],
                "git_dirty": manifest["source"]["git_dirty"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
