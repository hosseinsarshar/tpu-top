"""Installed versions of the TPU software stack, shown in the header.

Versions come from package metadata, so nothing slow (like ``jax``) is
imported just to show them.
"""

from __future__ import annotations

import importlib
import importlib.metadata
from typing import List, Optional, Tuple

# (label, distributions to look for, module to read __version__ from as a fallback)
_STACK = (
    ("jax", ("jax",), None),
    ("libtpu", ("libtpu", "libtpu-nightly"), "libtpu"),
    ("tpu-info", ("tpu-info",), "tpu_info"),
)


def package_version(*distributions: str) -> Optional[str]:
    """Return the version of the first installed distribution, or ``None``."""
    for name in distributions:
        try:
            return importlib.metadata.version(name)
        except Exception:  # Not installed, or broken metadata.
            continue
    return None


def _module_version(module: Optional[str]) -> Optional[str]:
    if not module:
        return None
    try:
        version = getattr(importlib.import_module(module), "__version__", None)
    except Exception:
        return None
    return str(version) if version else None


def stack_versions() -> List[Tuple[str, Optional[str]]]:
    """``(name, version)`` for jax, libtpu and tpu-info; ``None`` if not installed."""
    return [
        (label, package_version(*distributions) or _module_version(module))
        for label, distributions, module in _STACK
    ]
