"""Seeding and run provenance.

Implemented so far: environment and package-version capture, and read-only Git provenance.
Planned: set_seed() (Phase 3).
"""

from __future__ import annotations

import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

PACKAGES = (
    "numpy",
    "pandas",
    "pyarrow",
    "yfinance",
    "statsmodels",
    "scipy",
    "scikit-learn",
    "torch",
    "matplotlib",
    "PyYAML",
)


def package_versions() -> dict[str, str]:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def git_info(root: Path) -> dict[str, Any]:
    """Commit hash and dirty status, using read-only Git commands only.

    `--no-optional-locks` stops `git status` from refreshing the index, so recording
    provenance never writes to the repository. When there is no repository or no commit,
    that is reported explicitly instead of inventing a value.
    """

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "--no-optional-locks", *args], cwd=root,
                              capture_output=True, text=True, timeout=10)

    try:
        if git("rev-parse", "--is-inside-work-tree").returncode != 0:
            return {"available": False, "reason": "not a Git repository"}
        head = git("rev-parse", "--verify", "HEAD")
        if head.returncode != 0:
            return {"available": False, "reason": "repository has no commits"}
        status = git("status", "--porcelain")
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "reason": f"git could not be run: {type(exc).__name__}"}
    changed = [line for line in status.stdout.splitlines() if line.strip()]
    return {"available": True, "commit": head.stdout.strip(), "dirty": bool(changed),
            "n_changed_files": len(changed)}


def environment_info() -> dict[str, object]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": package_versions(),
    }
