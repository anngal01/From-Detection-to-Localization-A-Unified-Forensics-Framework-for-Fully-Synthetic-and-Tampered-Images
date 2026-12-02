"""Weights & Biases setup shared by the detection and localization trainers.

Nothing about a particular W&B account is baked into this repository. The
entity comes from the WANDB_ENTITY environment variable, or, when that is
unset, from whoever ran `wandb login` — so a clone of this repo logs to the
person running it and never tries to write to someone else's workspace.

Logging is off by default so that training runs without a W&B account at all.
To enable it:

    wandb login
    WANDB_MODE=online python scripts/train_detection.py

and optionally set WANDB_ENTITY / WANDB_PROJECT to override the destination.
"""

import os

import wandb

DEFAULT_PROJECT = "forensics-framework"


def init_wandb(run_name, config, default_project=DEFAULT_PROJECT):
    """Start a W&B run, or a disabled one when logging is not switched on.

    When the run is disabled every later wandb.log() call becomes a silent
    no-op, so the training loops need no extra guards.
    """
    return wandb.init(
        project=os.environ.get("WANDB_PROJECT", default_project),
        entity=os.environ.get("WANDB_ENTITY"),  # None -> the logged-in user
        name=run_name,
        config=config,
        mode=os.environ.get("WANDB_MODE", "disabled"),
    )
