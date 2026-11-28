"""Seeding and run provenance.

Implemented so far: environment and package-version capture.
Planned: set_seed() (Phase 3) and read-only Git commit / dirty-status capture (Phase 2).
"""

from __future__ import annotations

import platform
import sys
from importlib import metadata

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


def environment_info() -> dict[str, object]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": package_versions(),
    }
