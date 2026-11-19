"""Weights & Biases helpers.

Login order: WANDB_API_KEY environment variable -> Kaggle secret (tries the configured
name, then "WANDB_API_KEY", then "WANDB_API") -> existing ~/.netrc login.
A failed login never stops training; it is printed loudly instead.
"""

from __future__ import annotations

import os

from .utils import flatten


def _kaggle_secret(names):
    try:
        from kaggle_secrets import UserSecretsClient
    except ImportError:
        return None
    client = UserSecretsClient()
    for name in names:
        try:
            value = client.get_secret(name)
            if value:
                return value
        except Exception:
            continue
    return None


def init_wandb(cfg: dict, job_type: str = "train", extra_tags=()):
    wcfg = cfg.get("wandb", {})
    if not wcfg.get("enabled", False):
        print("W&B: disabled in config")
        return None
    try:
        import wandb
    except ImportError:
        print("W&B: package not installed -> NOT LOGGING")
        return None

    if not os.environ.get("WANDB_API_KEY"):
        key = _kaggle_secret([wcfg.get("secret_name", "WANDB_API"), "WANDB_API_KEY", "WANDB_API"])
        if key:
            os.environ["WANDB_API_KEY"] = key
    try:
        run = wandb.init(
            entity=wcfg.get("entity"), project=wcfg.get("project"),
            name=cfg.get("run_name"), job_type=job_type,
            tags=list(wcfg.get("tags", [])) + list(extra_tags),
            config=flatten({k: v for k, v in cfg.items() if k != "wandb"}),
            mode=wcfg.get("mode", "online"),
        )
        print(f"W&B: logging to {run.url}")
        return run
    except Exception as e:     # bad key, no network, ...
        print(f"W&B: init FAILED ({type(e).__name__}: {e}) -> NOT LOGGING. Fix this before relying on the run.")
        return None
