"""Training and evaluation loops (shared by every model)."""

from __future__ import annotations

import copy
import math

import numpy as np
import torch

from .metrics import logits_to_masks, pair_stats, score_from_pairs


class EMA:
    """Exponential moving average of the weights (decay warms up from ~0.1 to `decay`)."""

    def __init__(self, model, decay: float = 0.999):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay, self.step = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.step += 1
        d = min(self.decay, (1 + self.step) / (10 + self.step))
        msd = model.state_dict()
        for k, v in self.module.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


def build_optimizer_and_scheduler(model, optim_cfg: dict, steps_per_epoch: int):
    """Returns (optimizer, scheduler, step_per_batch). Schedulers: cosine | onecycle | warmup_cosine | none."""
    lr, wd = float(optim_cfg["lr"]), float(optim_cfg.get("weight_decay", 1e-4))
    epochs = int(optim_cfg["epochs"])
    name = optim_cfg.get("scheduler", "cosine")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    if name == "cosine":                       # stepped once per epoch
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=float(optim_cfg.get("eta_min", 1e-6)))
        return optimizer, sched, False
    if name == "onecycle":                     # stepped once per batch
        sched = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_epoch,
            pct_start=float(optim_cfg.get("warmup_frac", 0.1)), anneal_strategy="cos")
        return optimizer, sched, True
    if name == "warmup_cosine":                # linear warm-up then cosine, per batch
        total = epochs * steps_per_epoch
        warm = max(1, int(float(optim_cfg.get("warmup_frac", 0.1)) * total))
        fn = lambda t: t / warm if t < warm else 0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, total - warm)))
        return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, fn), True
    if name == "none":
        return optimizer, None, False
    raise ValueError(f"Unknown scheduler {name!r}")


def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None, scheduler=None,
                    step_per_batch=False, grad_clip=None, ema=None, amp=False):
    model.train()
    total, seen = 0.0, 0
    for images, masks in loader:
        images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(images)
        loss = criterion(logits.float(), masks)          # loss always in fp32

        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        if scheduler is not None and step_per_batch:
            scheduler.step()
        if ema is not None:
            ema.update(model)
        total += loss.item() * images.size(0)
        seen += images.size(0)
    return total / max(seen, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, mode, device, thresholds=0.5, tta_hflip=False, amp=False):
    """Validation loss + full metric dict (see metrics.score_from_pairs)."""
    model.eval()
    pa_all, ta_all, it_all = [], [], []
    total, seen, n_pixels = 0.0, 0, None
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(images).float()
            if tta_hflip:
                logits_f = model(images.flip(-1)).float().flip(-1)
        total += criterion(logits, masks).item() * images.size(0)
        seen += images.size(0)
        if tta_hflip:                                     # average probabilities, then decide
            if mode == "sigmoid":
                probs = 0.5 * (torch.sigmoid(logits) + torch.sigmoid(logits_f))
                logits = torch.logit(probs.clamp(1e-6, 1 - 1e-6))
            else:
                probs = 0.5 * (torch.softmax(logits, 1) + torch.softmax(logits_f, 1))
                logits = probs.log()
        pred = logits_to_masks(logits, mode, thresholds)
        pa, ta, it = pair_stats(pred, masks)
        pa_all.append(pa); ta_all.append(ta); it_all.append(it)
        n_pixels = masks.shape[-2] * masks.shape[-1]

    metrics = score_from_pairs(np.concatenate(pa_all), np.concatenate(ta_all), np.concatenate(it_all), n_pixels)
    metrics["val_loss"] = total / max(seen, 1)
    return metrics
