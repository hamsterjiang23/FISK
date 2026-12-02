"""Explicit Linux setup command. Reuse upstream's uv lock and native package sources."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


COMMIT = "769b3e600203af5257caad7b7cdb4588b75e4e2e"


def run(arguments: list[str], directory: Path) -> None:
    subprocess.run(arguments, cwd=directory, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", default=".deps/verl")
    args = parser.parse_args()
    if sys.platform != "linux":
        raise RuntimeError("The training environment targets Linux/CUDA, not native Windows")
    root = Path(__file__).resolve().parents[1]
    destination = Path(args.directory).resolve()
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "https://github.com/verl-project/verl.git", str(destination)], root)
        run(["git", "checkout", "--detach", COMMIT], destination)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=destination, text=True).strip()
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=destination, text=True,
    ).strip()
    if sha != COMMIT or dirty:
        raise RuntimeError("Existing verl checkout must be clean and match the pinned SHA")
    # uv configuration in a dependency is not inherited by the root project.
    # Resolve/install from verl itself so its wheel indexes and ABI pins stay authoritative.
    os.environ.pop("UV_PROJECT_ENVIRONMENT", None)
    run(["uv", "sync", "--frozen", "--extra", "fsdp", "--extra", "vllm"], destination)
    python = str(destination / ".venv/bin/python")
    run(["uv", "pip", "install", "--python", python, "--no-deps", "-e", str(root)], root)
    print(f"Environment prepared. Invoke: {python} -m fisk.cli train --config configs/fisk.yaml")


if __name__ == "__main__":
    main()
