"""
病虫害识别模型训练主脚本
用法: python train.py --config config.yaml
"""

import os
import time
import yaml
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset import PlantDiseaseDataset, get_transforms, mixup_data, mixup_criterion, load_splits
from model import build_model, FocalLoss


def parse_args():
    parser = argparse.ArgumentParser(description="病虫害识别训练")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--resume", default=None, help="断点续训 checkpoint 路径")
    parser.add_argument("--device", default="auto", help="cuda / cpu / auto")
    return parser.parse_args()


def get_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(choice)


def train_one_epoch(model, loader, optimizer, criterion, device, cfg, epoch, writer):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    use_mixup = cfg["training"].get("mixup_alpha", 0) > 0

    pbar = tqdm(loader, desc=f"Epoch {epoch} [train]", leave=False)
    for batch_idx, (images, labels) in enumerate(pbar):
        images, labels = images.to(device), labels.to(device)

        if use_mixup:
            images, labels_a, labels_b, lam = mixup_data(
                images, labels, cfg["training"]["mixup_alpha"]
            )
            outputs = model(images)
            loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip"])
        optimizer.step()

        total_loss += loss.item()
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct/total:.3f}")

    avg_loss = total_loss / len(loader)
    acc = correct / total
    step = epoch * len(loader)
    writer.add_scalar("train/loss", avg_loss, step)
    writer.add_scalar("train/acc", acc, step)
    return avg_loss, acc


@torch.no_grad()
def evaluate(model, loader, criterion, device, epoch, writer, split="val"):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in tqdm(loader, desc=f"Epoch {epoch} [{split}]", leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        total_loss += loss.item()
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / len(loader)
    acc = correct / total
    writer.add_scalar(f"{split}/loss", avg_loss, epoch)
    writer.add_scalar(f"{split}/acc", acc, epoch)
    return avg_loss, acc


def export_model(model, cfg, label_map, save_dir: Path, device):
    model.eval()
    size = cfg["model"]["image_size"]
    dummy = torch.randn(1, 3, size, size, device=device)

    if cfg["output"]["export_onnx"]:
        onnx_path = save_dir / "model.onnx"
        torch.onnx.export(
            model, dummy, onnx_path,
            input_names=["image"], output_names=["logits"],
            dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17,
        )
        print(f"ONNX 已导出: {onnx_path}")

    if cfg["output"]["export_torchscript"]:
        ts_path = save_dir / "model.pt"
        traced = torch.jit.trace(model, dummy)
        traced.save(str(ts_path))
        print(f"TorchScript 已导出: {ts_path}")

    with open(save_dir / "label_map.json", "w", encoding="utf-8") as f:
        json.dump(label_map, f, ensure_ascii=False, indent=2)


def main():
    args = parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = get_device(args.device)
    print(f"使用设备: {device}")

    save_dir = Path(cfg["output"]["save_dir"])
    log_dir = Path(cfg["output"]["log_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))

    # 加载数据
    splits_file = Path(cfg["data"]["root_dir"]) / "splits.json"
    train_samples, val_samples, test_samples, label_map = load_splits(str(splits_file))
    num_classes = len(label_map)
    print(f"类别数: {num_classes} | 训练: {len(train_samples)} | 验证: {len(val_samples)}")

    image_size = cfg["model"]["image_size"]
    aug_level = cfg["data"].get("augmentation", "strong")

    train_ds = PlantDiseaseDataset(train_samples, get_transforms("train", image_size, aug_level))
    val_ds = PlantDiseaseDataset(val_samples, get_transforms("val", image_size))
    test_ds = PlantDiseaseDataset(test_samples, get_transforms("test", image_size))

    nw = cfg["training"]["num_workers"]
    train_loader = DataLoader(train_ds, batch_size=cfg["training"]["batch_size"],
                              shuffle=True, num_workers=nw, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["training"]["batch_size"] * 2,
                            shuffle=False, num_workers=nw, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=cfg["training"]["batch_size"] * 2,
                             shuffle=False, num_workers=nw, pin_memory=True)

    # 构建模型
    model = build_model(
        cfg["model"]["backbone"],
        num_classes,
        cfg["model"]["pretrained"],
        cfg["model"]["dropout"],
    ).to(device)

    criterion = FocalLoss(
        gamma=2.0,
        label_smoothing=cfg["training"]["label_smoothing"]
    )

    optimizer = AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )

    epochs = cfg["training"]["epochs"]
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    start_epoch = 0
    best_val_acc = 0.0
    patience_counter = 0
    patience = cfg["training"]["early_stopping_patience"]

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_val_acc = ckpt.get("best_val_acc", 0.0)
        print(f"从 epoch {start_epoch} 恢复训练")

    print("\n开始训练...")
    for epoch in range(start_epoch, epochs):
        t0 = time.time()

        # Warmup: 前几个 epoch 线性增大学习率
        warmup = cfg["training"].get("warmup_epochs", 0)
        if epoch < warmup:
            lr_scale = (epoch + 1) / warmup
            for pg in optimizer.param_groups:
                pg["lr"] = cfg["training"]["learning_rate"] * lr_scale

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, cfg, epoch, writer
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device, epoch, writer)
        scheduler.step()

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch+1:3d}/{epochs} | "
            f"train loss={train_loss:.4f} acc={train_acc:.4f} | "
            f"val loss={val_loss:.4f} acc={val_acc:.4f} | "
            f"{elapsed:.1f}s"
        )

        # 保存最佳
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_val_acc": best_val_acc,
                "label_map": label_map,
                "config": cfg,
            }, save_dir / "best.pth")
            print(f"  -> 保存最佳模型 (val_acc={val_acc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping (连续 {patience} epoch 无提升)")
                break

        # 定期保存
        if (epoch + 1) % 10 == 0:
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_val_acc": best_val_acc,
                "label_map": label_map,
                "config": cfg,
            }, save_dir / f"epoch_{epoch+1}.pth")

    # 最终测试
    print("\n在测试集上评估...")
    best_ckpt = torch.load(save_dir / "best.pth", map_location=device)
    model.load_state_dict(best_ckpt["model"])
    _, test_acc = evaluate(model, test_loader, criterion, device, 0, writer, split="test")
    print(f"测试集准确率: {test_acc:.4f}")

    # 导出模型
    export_model(model, cfg, label_map, save_dir, device)

    writer.close()
    print(f"\n训练完成! 最佳验证准确率: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
