"""Filesystem locations used across the repository.

No absolute path is baked into this code. Everything defaults to a directory
inside the checkout and can be redirected with an environment variable, which
is what you want on a cluster where checkpoints, datasets and results live on a
different filesystem from the code:

    CKPT_DIR=/scratch/$USER/ckpt \
    OUTPUT_DIR=/scratch/$USER/results \
    python scripts/train_detection.py

  CKPT_DIR   where trained checkpoints are written and read back from
             (default: <repo>/ckpt)
  OUTPUT_DIR where evaluation scripts dump masks, overlays and metrics
             (default: <repo>/outputs)
  DATA_ROOT  root of a locally stored dataset, laid out as
             <DATA_ROOT>/<split>/<class>/ — only needed for mode="local"
             (default: unset, since the streaming and hf modes need no path)
"""

import os
from pathlib import Path

# src/paths.py -> src/ -> repository root
REPO_ROOT = Path(__file__).resolve().parent.parent


def _dir_from_env(var, default_relative):
    """Directory from an environment variable, or a repo-relative default."""
    value = os.environ.get(var)
    return Path(value) if value else REPO_ROOT / default_relative


CKPT_DIR = _dir_from_env("CKPT_DIR", "ckpt")
OUTPUT_DIR = _dir_from_env("OUTPUT_DIR", "outputs")

# No default: a local dataset root is machine-specific, and the streaming and
# hf loading modes do not need one at all.
DATA_ROOT = os.environ.get("DATA_ROOT")


def ensure_dir(path):
    """Create a directory (and its parents) if needed, and return it."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
