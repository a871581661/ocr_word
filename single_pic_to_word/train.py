"""
训练入口。

使用:
    python train.py

会读取 config.Config 的所有设置；首次运行时会:
    1. 解析 labels.txt → 训练/验证/测试集
    2. 保存 vocab.json
    3. 构建模型并训练
    4. 保存 best.pth / last.pth 到 outputs/checkpoints/
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from config import Config
from dataset import build_datasets
from model import build_model, split_param_groups
from transforms import get_eval_transform, get_train_transform


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(prefer: str) -> torch.device:
    if prefer == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer == "cuda":
        print("[WARN] CUDA 不可用，fallback 到 CPU")
    return torch.device("cpu")


def make_scheduler(optimizer, total_epochs: int, warmup_epochs: int,
                   steps_per_epoch: int):
    """线性 warmup + cosine 退火 (按 step 调度)。"""
    total_steps = total_epochs * steps_per_epoch
    warmup_steps = warmup_epochs * steps_per_epoch

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def evaluate(model, loader, device, criterion) -> dict:
    model.eval()
    total = 0
    loss_sum = 0.0
    top1 = 0
    top5 = 0

    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits, _ = model(imgs, labels)
        loss = criterion(logits, labels)

        loss_sum += loss.item() * imgs.size(0)
        total += imgs.size(0)

        _, pred5 = logits.topk(min(5, logits.size(1)), dim=1)
        correct = pred5.eq(labels.view(-1, 1))
        top1 += correct[:, 0].sum().item()
        top5 += correct.any(dim=1).sum().item()

    if total == 0:
        return {"loss": 0.0, "top1": 0.0, "top5": 0.0, "n": 0}

    return {
        "loss": loss_sum / total,
        "top1": top1 / total,
        "top5": top5 / total,
        "n": total,
    }


def train_one_epoch(model, loader, optimizer, scheduler, criterion,
                    device, scaler, grad_clip: float, epoch: int, total_epochs: int):
    model.train()
    total = 0
    loss_sum = 0.0
    top1 = 0
    t0 = time.time()
    use_amp = scaler is not None

    for step, (imgs, labels) in enumerate(loader, 1):
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(device_type=device.type, enabled=use_amp):
            logits, _ = model(imgs, labels)
            loss = criterion(logits, labels)

        if use_amp:
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        scheduler.step()

        bs = imgs.size(0)
        loss_sum += loss.item() * bs
        total += bs
        top1 += (logits.argmax(dim=1) == labels).sum().item()

        if step % 50 == 0 or step == len(loader):
            lr = optimizer.param_groups[-1]["lr"]
            print(f"  epoch {epoch}/{total_epochs} step {step}/{len(loader)} "
                  f"loss={loss_sum/total:.4f} top1={top1/total:.4f} lr={lr:.2e}")

    dt = time.time() - t0
    return {
        "loss": loss_sum / max(1, total),
        "top1": top1 / max(1, total),
        "time": dt,
    }


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch: int,
                    best_metric: float, vocab: dict):
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "best_metric": best_metric,
        "vocab": vocab,
    }
    torch.save(payload, path)


def main():
    cfg = Config
    cfg.ensure_dirs()
    set_seed(cfg.SEED)
    device = get_device(cfg.DEVICE)
    print(f"[INFO] device={device} backbone={cfg.BACKBONE} embed_dim={cfg.EMBED_DIM}")

    # ----- 数据 -----
    train_ds, val_ds, test_ds, char2idx = build_datasets(
        cfg,
        train_transform=get_train_transform(cfg.IMG_SIZE),
        eval_transform=get_eval_transform(cfg.IMG_SIZE),
    )
    print(f"[INFO] num_classes={len(char2idx)} "
          f"train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True,
        num_workers=cfg.NUM_WORKERS, pin_memory=cfg.PIN_MEMORY, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
        num_workers=cfg.NUM_WORKERS, pin_memory=cfg.PIN_MEMORY,
    ) if len(val_ds) > 0 else None
    test_loader = DataLoader(
        test_ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
        num_workers=cfg.NUM_WORKERS, pin_memory=cfg.PIN_MEMORY,
    ) if len(test_ds) > 0 else None

    # ----- 模型 -----
    model = build_model(num_classes=len(char2idx), cfg=cfg).to(device)
    param_groups = split_param_groups(
        model, base_lr=cfg.LR,
        backbone_lr_scale=cfg.BACKBONE_LR_SCALE,
        weight_decay=cfg.WEIGHT_DECAY,
    )
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = make_scheduler(
        optimizer, cfg.EPOCHS, cfg.WARMUP_EPOCHS,
        steps_per_epoch=max(1, len(train_loader)),
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.LABEL_SMOOTHING)
    scaler = GradScaler(device.type) if (cfg.AMP and device.type == "cuda") else None

    # ----- 训练 -----
    best_metric = 0.0
    patience_left = cfg.EARLY_STOP_PATIENCE
    history = []

    for epoch in range(1, cfg.EPOCHS + 1):
        train_stat = train_one_epoch(
            model, train_loader, optimizer, scheduler, criterion,
            device, scaler, cfg.GRAD_CLIP, epoch, cfg.EPOCHS,
        )
        val_stat = (evaluate(model, val_loader, device, criterion)
                    if val_loader is not None else None)

        msg = (f"[E{epoch}] train_loss={train_stat['loss']:.4f} "
               f"train_top1={train_stat['top1']:.4f} time={train_stat['time']:.1f}s")
        if val_stat is not None:
            msg += (f" | val_loss={val_stat['loss']:.4f} "
                    f"val_top1={val_stat['top1']:.4f} val_top5={val_stat['top5']:.4f}")
        print(msg)

        history.append({"epoch": epoch, "train": train_stat, "val": val_stat})
        with open(cfg.LOG_DIR / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)

        current_metric = val_stat["top1"] if val_stat is not None else train_stat["top1"]
        save_checkpoint(cfg.CKPT_DIR / "last.pth", model, optimizer, scheduler,
                        epoch, best_metric, char2idx)

        if current_metric > best_metric:
            best_metric = current_metric
            save_checkpoint(cfg.CKPT_DIR / "best.pth", model, optimizer, scheduler,
                            epoch, best_metric, char2idx)
            print(f"  [BEST] metric={best_metric:.4f} → 已保存 best.pth")
            patience_left = cfg.EARLY_STOP_PATIENCE
        elif cfg.EARLY_STOP_PATIENCE > 0:
            patience_left -= 1
            if patience_left <= 0:
                print(f"[EARLY STOP] {cfg.EARLY_STOP_PATIENCE} 个 epoch 无提升，停止")
                break

    # ----- 测试 -----
    if test_loader is not None:
        best_path = cfg.CKPT_DIR / "best.pth"
        if best_path.exists():
            state = torch.load(best_path, map_location=device)
            model.load_state_dict(state["model"])
        test_stat = evaluate(model, test_loader, device, criterion)
        print(f"[TEST] loss={test_stat['loss']:.4f} "
              f"top1={test_stat['top1']:.4f} top5={test_stat['top5']:.4f} n={test_stat['n']}")
        with open(cfg.LOG_DIR / "test_result.json", "w", encoding="utf-8") as f:
            json.dump(test_stat, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
