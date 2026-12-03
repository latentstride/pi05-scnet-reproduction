"""Deployment paths supplied by the caller; no machine-specific defaults."""
import os
import sys
from pathlib import Path


def required_path(value, environment, parser, label):
    value = value or os.environ.get(environment)
    if not value:
        parser.error(f"provide {label} or set {environment}")
    return Path(value).expanduser().resolve()


def configure_imports(runtime_root=None):
    """Expose separately supplied step5_arx/lifecycle runtime modules."""
    value = runtime_root or os.environ.get("PI05_RUNTIME_ROOT")
    if value:
        path = Path(value).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(path)
        sys.path.insert(0, str(path))

