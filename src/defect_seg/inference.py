"""Single-model and ensemble inference shared by scripts/predict.py and scripts/tune_postprocess.py.

An ensemble config (configs/ensembles/*.yaml) lists members. Members are grouped by head
type: probabilities are averaged inside a group, then the groups are blended:

    p = w_softmax * mean(softmax members)[defect channels] + w_sigmoid * mean(sigmoid members)
    mask = p >= threshold[class]           (decision: threshold)

With only softmax members you can instead use `decision: argmax` over the 5 averaged
classes, which is exactly what a single softmax model was validated with.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from .models import build_model, load_checkpoint
from .postprocess import exclusive_masks
from .utils import load_config


@dataclass
class Member:
    name: str
    model: torch.nn.Module
    mode: str            # sigmoid | softmax
    tta_hflip: bool


def load_members(ens_cfg: dict, device, repo_root: Path) -> list[Member]:
    members = []
    for m in ens_cfg["members"]:
        model_cfg = m.get("model") or load_config(repo_root / m["config"])["model"]
        model = build_model(model_cfg, pretrained=False).to(device)   # weights come from the checkpoint
        ck = load_checkpoint(model, m["checkpoint"], map_location=device)
        model.eval()
        print(f"loaded {m['name']:<28} mode={model_cfg.get('mode')} scale={model_cfg.get('input_scale', 1.0)} "
              f"epoch={ck.get('epoch')} val={ck.get('best_val_competition_score', ck.get('value'))}")
        members.append(Member(m["name"], model, model_cfg.get("mode", "sigmoid"), bool(m.get("tta_hflip", False))))
    return members


@torch.no_grad()
def _member_probs(member: Member, images: torch.Tensor) -> torch.Tensor:
    """Full-channel probabilities: (N,4,H,W) for sigmoid, (N,5,H,W) for softmax."""
    act = torch.sigmoid if member.mode == "sigmoid" else (lambda z: torch.softmax(z, dim=1))
    p = act(member.model(images).float())
    if member.tta_hflip:
        p = 0.5 * (p + act(member.model(images.flip(-1)).float()).flip(-1))
    return p


@torch.no_grad()
def group_probs(members: list[Member], images: torch.Tensor) -> dict:
    """{'softmax': (N,5,H,W), 'sigmoid': (N,4,H,W)} — each the mean over that group's members."""
    sums, counts = {}, {}
    for m in members:
        p = _member_probs(m, images)
        sums[m.mode] = p if m.mode not in sums else sums[m.mode] + p
        counts[m.mode] = counts.get(m.mode, 0) + 1
    return {g: sums[g] / counts[g] for g in sums}


def decide(groups: dict, ens_cfg: dict, blend_weights: dict | None = None, thresholds=None) -> torch.Tensor:
    """-> (N, 4, H, W) bool masks."""
    decision = ens_cfg.get("decision", "threshold")
    if decision == "argmax":
        if set(groups) != {"softmax"}:
            raise ValueError("decision: argmax needs softmax members only")
        ids = groups["softmax"].argmax(dim=1)
        return torch.stack([ids == c for c in range(1, 5)], dim=1)

    weights = blend_weights or ens_cfg.get("blend", {"softmax": 1.0, "sigmoid": 1.0})
    defect = {g: (p[:, 1:] if g == "softmax" else p) for g, p in groups.items()}
    total = sum(weights[g] for g in defect)
    blended = sum(weights[g] * p for g, p in defect.items()) / total
    thr = torch.as_tensor(thresholds if thresholds is not None else ens_cfg.get("thresholds", [0.5] * 4),
                          device=blended.device, dtype=blended.dtype).view(1, 4, 1, 1)
    masks = blended >= thr
    if ens_cfg.get("exclusive", False):
        masks = torch.stack([exclusive_masks(p, m) for p, m in zip(blended, masks)])
    return masks


def blended_probs(groups: dict, weights: dict) -> torch.Tensor:
    defect = {g: (p[:, 1:] if g == "softmax" else p) for g, p in groups.items()}
    return sum(weights[g] * p for g, p in defect.items()) / sum(weights[g] for g in defect)
