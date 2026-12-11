"""Portable paths for configuration and checkpoint metadata."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def artifact_path(path, *, root=PROJECT_ROOT):
    """Record a path inside the artifact root, if it is part of that root."""
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return None
