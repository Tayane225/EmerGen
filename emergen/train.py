"""Training loop — free-Colab/Kaggle safe (AMP on GPU, CPU fallback, early stopping)."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from emergen.config import EmerGenConfig
from emergen.dataset import get_dataloaders
from emergen.model import build_model, count_parameters, freeze_backbone


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    return (logits.argmax(1) == y).float().mean().item()


def train(args: argparse.Namespace) -> dict:
    cfg = EmerGenConfig(
        img_size=args.img_size, batch_size=args.batch_size, epochs=args.epochs,
        lr=args.lr, patience=args.patience, seed=args.seed,
        data_dir=args.data_dir, out_dir=args.out_dir, dropout=args.dropout,
    )
    set_seed(cfg.seed)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[EmerGen] device={device} cuda={torch.cuda.is_available()}")

    train_loader, val_loader, _, class_names = get_dataloaders(
        cfg.data_dir, img_size=cfg.img_size, batch_size=cfg.batch_size, num_workers=args.num_workers
    )
    print(f"[EmerGen] classes={class_names} train_batches={len(train_loader)} "
          f"val_batches={len(val_loader) if val_loader else 0}")
    if class_names != cfg.labels and len(class_names) == 4:
        print(f"[EmerGen] NOTE: dataset order {class_names} differs from default {cfg.labels}; using dataset order.")
    labels = class_names

    model = build_model(num_classes=len(labels), pretrained=not args.no_pretrained, dropout=cfg.dropout).to(device)
    total, trainable = count_parameters(model)
    print(f"[EmerGen] mobilenet_v3_small params total={total:,} trainable={trainable:,}")

    # Optional 1-epoch linear probe warmup helps tiny MobileNet on small data.
    if args.warmup and not args.no_pretrained:
        print("[EmerGen] warmup: linear-probe classifier for 1 epoch ...")
        freeze_backbone(model, True)
        _run_epochs(model, train_loader, val_loader, device, epochs=1,
                    lr=cfg.lr, weight_decay=cfg.weight_decay, use_amp=cfg.amp and device.type == "cuda")
        freeze_backbone(model, False)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    loss_fn = nn.CrossEntropyLoss()
    scaler = GradScaler(enabled=(cfg.amp and device.type == "cuda"))

    best_val = -1.0
    best_state = None
    bad = 0
    history: list[dict] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        run_loss, run_acc, n = 0.0, 0.0, 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{cfg.epochs} [train]")
        for x, y in pbar:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with autocast(enabled=(cfg.amp and device.type == "cuda")):
                logits = model(x)
                loss = loss_fn(logits, y)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            run_loss += loss.item() * x.size(0)
            run_acc += accuracy(logits.detach(), y) * x.size(0)
            n += x.size(0)
            pbar.set_postfix(loss=f"{run_loss / n:.4f}", acc=f"{run_acc / n:.4f}")
        sched.step()

        # ---- validation ----
        val_acc, val_loss = 0.0, 0.0
        if val_loader is not None:
            model.eval()
            vn = 0
            with torch.no_grad():
                for x, y in val_loader:
                    x, y = x.to(device), y.to(device)
                    logits = model(x)
                    val_loss += loss_fn(logits, y).item() * x.size(0)
                    val_acc += accuracy(logits, y) * x.size(0)
                    vn += x.size(0)
            val_acc /= max(vn, 1)
            val_loss /= max(vn, 1)
        row = {"epoch": epoch, "train_loss": run_loss / n, "train_acc": run_acc / n,
               "val_loss": val_loss, "val_acc": val_acc, "lr": sched.get_last_lr()[0]}
        history.append(row)
        print(f"[EmerGen] epoch {epoch}: " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items() if k != "epoch"))

        score = val_acc if val_loader is not None else row["train_acc"]
        if score > best_val + 1e-4:
            best_val = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
            torch.save({"model_state": best_state, "labels": labels,
                        "img_size": cfg.img_size, "model_name": cfg.model_name,
                        "val_acc": best_val, "epoch": epoch}, out / "emergen_best.pt")
        else:
            bad += 1
            if bad >= cfg.patience:
                print(f"[EmerGen] early stopping at epoch {epoch} (best val={best_val:.4f})")
                break

    # Save last + history + labels
    torch.save({"model_state": model.state_dict(), "labels": labels,
                "img_size": cfg.img_size, "model_name": cfg.model_name}, out / "emergen_last.pt")
    (out / "labels.json").write_text(json.dumps({"labels": labels}, indent=2))
    with open(out / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)
    print(f"[EmerGen] done. best_val={best_val:.4f} artifacts -> {out.resolve()}")
    return {"best_val": best_val, "labels": labels, "out_dir": str(out.resolve())}


def _run_epochs(model, train_loader, val_loader, device, epochs, lr, weight_decay, use_amp):
    opt = torch.optim.AdamW(model.classifier.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    scaler = GradScaler(enabled=use_amp)
    model.train()
    for _ in range(epochs):
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with autocast(enabled=use_amp):
                loss = loss_fn(model(x), y)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train EmerGen (MobileNetV3-Small) on brain-MRI data.")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="artifacts")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--no-warmup", dest="warmup", action="store_false", default=True)
    p.add_argument("--warmup", dest="warmup", action="store_true", default=True)
    return p


if __name__ == "__main__":
    train(build_parser().parse_args())
