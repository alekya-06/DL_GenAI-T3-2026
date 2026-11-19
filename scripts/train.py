"""Train one model from a YAML config.

    python scripts/train.py --config configs/segformer_b2_x2_pairdice.yaml
    python scripts/train.py --config configs/unet_r34.yaml --set optim.epochs=2 data.batch_size=4

Outputs in <paths.output_dir>/<run_name>/:
    config.yaml        exact resolved config used
    best.pth           best checkpoint by `train.select_on` (default: competition_score)
    last.pth           final-epoch weights
    epoch_XX.pth       last `train.save_last_n` epochs (for checkpoint averaging / ensembling)
    history.csv        one row per epoch
    final_metrics.json best checkpoint re-scored, with and without flip TTA
"""

import argparse
import json
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from defect_seg.data import (SurfaceDefectDataset, build_ab_presence_weights,
                             build_area_aware_weights, get_split)
from defect_seg.engine import EMA, build_optimizer_and_scheduler, evaluate, train_one_epoch
from defect_seg.losses import get_loss
from defect_seg.models import build_model, load_checkpoint
from defect_seg.tracking import init_wandb
from defect_seg.utils import get_device, load_config, save_config, seed_everything


def build_loaders(cfg, ann, train_ids, val_ids, image_dir, device):
    dcfg = cfg["data"]
    aug = dcfg.get("augment", {})
    train_ds = SurfaceDefectDataset(train_ids, ann, image_dir, augment=True,
                                    hflip_p=aug.get("hflip_p", 0.5), vflip_p=aug.get("vflip_p", 0.0),
                                    brightness=aug.get("brightness"), contrast=aug.get("contrast"))
    val_ds = SurfaceDefectDataset(val_ids, ann, image_dir, augment=False)

    sampler_cfg = dict(dcfg.get("sampler") or {"name": "none"})
    name = sampler_cfg.pop("name", "none")
    if name == "area_aware":
        weights = build_area_aware_weights(train_ids, ann, **sampler_cfg)
    elif name == "ab_presence":
        weights = build_ab_presence_weights(train_ids, ann, **sampler_cfg)
    elif name == "none":
        weights = None
    else:
        raise ValueError(f"Unknown sampler {name!r}")
    sampler = None
    if weights is not None:
        sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double),
                                        num_samples=len(train_ids), replacement=True)
        print(f"sampler={name}: weight range {weights.min():.2f}-{weights.max():.2f}")

    kw = dict(batch_size=dcfg["batch_size"], num_workers=dcfg.get("num_workers", 2),
              pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_ds, shuffle=sampler is None, sampler=sampler,
                              drop_last=dcfg.get("drop_last", False), **kw)
    val_loader = DataLoader(val_ds, shuffle=False, **kw)
    return train_loader, val_loader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. optim.epochs=1")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    paths, ocfg, tcfg = cfg["paths"], cfg["optim"], cfg.get("train", {})
    seed_everything(cfg.get("seed", 42))
    device = get_device()
    amp = bool(ocfg.get("amp", True)) and device.type == "cuda"
    out_dir = Path(paths["output_dir"]) / cfg["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_dir / "config.yaml")
    print(f"run={cfg['run_name']} device={device} amp={amp} -> {out_dir}")

    # ---- data
    data_dir = Path(paths["data_dir"])
    ann = pd.read_csv(data_dir / "train.csv")
    ann["image_id"] = ann["image_id"].astype(str)
    train_ids, val_ids = get_split(ann, paths.get("split_dir"), cfg["data"].get("val_size", 0.2),
                                   cfg.get("seed", 42))
    print(f"train={len(train_ids)} val={len(val_ids)}")
    train_loader, val_loader = build_loaders(cfg, ann, train_ids, val_ids, data_dir / "train", device)

    # ---- model / loss / optimiser
    mode = cfg["model"].get("mode", "sigmoid")
    model = build_model(cfg["model"]).to(device)
    if cfg["model"].get("init_checkpoint"):
        load_checkpoint(model, cfg["model"]["init_checkpoint"], map_location=device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params / 1e6:.1f}M")
    loss_cfg = dict(cfg["loss"])
    criterion = get_loss(loss_cfg.pop("name"), mode, **loss_cfg)
    optimizer, scheduler, step_per_batch = build_optimizer_and_scheduler(model, ocfg, len(train_loader))
    scaler = torch.amp.GradScaler("cuda", enabled=True) if amp else None
    ema = EMA(model, float(ocfg["ema_decay"])) if ocfg.get("ema_decay") else None

    run = init_wandb(cfg, job_type="train")
    if run is not None:
        run.summary["n_params"] = n_params

    # ---- loop
    select_on = tcfg.get("select_on", "competition_score")
    minimize = select_on == "val_loss"
    patience = tcfg.get("early_stopping_patience")
    save_last_n = int(tcfg.get("save_last_n", 0))
    best, best_epoch, wait, history = None, 0, 0, []
    epochs = int(ocfg["epochs"])

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler,
                                     scheduler, step_per_batch, ocfg.get("grad_clip"), ema, amp)
        eval_model = ema.module if ema is not None else model
        metrics = evaluate(eval_model, val_loader, criterion, mode, device, amp=amp)
        if scheduler is not None and not step_per_batch:
            scheduler.step()
        lr = optimizer.param_groups[0]["lr"]
        sec = time.time() - t0

        value = metrics[select_on]
        improved = best is None or (value < best if minimize else value > best)
        record = {"epoch": epoch, "train_loss": train_loss, "lr": lr, "epoch_sec": sec, **metrics}
        history.append(record)
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

        state = {"model_state_dict": eval_model.state_dict(), "epoch": epoch, "config": cfg,
                 "val_competition_score": metrics["competition_score"]}
        if improved:
            best, best_epoch, wait = value, epoch, 0
            torch.save({**state, "best_val_competition_score": metrics["competition_score"]}, out_dir / "best.pth")
        else:
            wait += 1
        if save_last_n and epoch > epochs - save_last_n:
            torch.save(state, out_dir / f"epoch_{epoch:02d}.pth")

        if run is not None:
            run.log({"epoch": epoch, "train/loss": train_loss, "lr": lr, "epoch_sec": sec,
                     **{f"val/{k}": v for k, v in metrics.items()}}, step=epoch)
        print(f"ep {epoch:02d}/{epochs} train={train_loss:.4f} val_loss={metrics['val_loss']:.4f} "
              f"score={metrics['competition_score']:.4f} dice={metrics['dice_score']:.4f} "
              f"empty_acc={metrics['empty_accuracy']:.4f} lr={lr:.2e} {sec:.0f}s" + ("  *best*" if improved else ""))
        if patience and wait >= patience:
            print(f"early stop: no improvement in {patience} epochs")
            break

    torch.save({"model_state_dict": (ema.module if ema else model).state_dict(), "epoch": epoch, "config": cfg},
               out_dir / "last.pth")

    # ---- final: re-score the best checkpoint
    final_model = build_model(cfg["model"], pretrained=False).to(device)
    load_checkpoint(final_model, out_dir / "best.pth", map_location=device)
    final = evaluate(final_model, val_loader, criterion, mode, device, amp=amp)
    final_tta = evaluate(final_model, val_loader, criterion, mode, device, tta_hflip=True, amp=amp)
    result = {"best_epoch": best_epoch, "select_on": select_on, "no_tta": final, "hflip_tta": final_tta}
    (out_dir / "final_metrics.json").write_text(json.dumps(result, indent=2))
    print(f"best epoch {best_epoch}: score={final['competition_score']:.4f} | "
          f"with hflip TTA={final_tta['competition_score']:.4f}")

    if run is not None:
        run.summary.update({"best_epoch": best_epoch, "best_val_competition_score": final["competition_score"],
                            **{f"final/{k}": v for k, v in final.items()},
                            **{f"final_tta/{k}": v for k, v in final_tta.items()}})
        import wandb
        rows = [[d, final[f"dice_{d}"], final[f"pixel_precision_{d}"], final[f"pixel_recall_{d}"],
                 final[f"pixel_f1_{d}"], final[f"pixel_iou_{d}"]] for d in ("defect_a", "defect_b", "defect_c", "defect_d")]
        run.log({"final/per_class": wandb.Table(
            columns=["defect", "dice", "precision", "recall", "f1", "iou"], data=rows)})
        run.finish()


if __name__ == "__main__":
    main()
