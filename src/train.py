"""
模型训练脚本。
"""

import os

# 解决 Windows + Anaconda 下 libiomp5md.dll 重复初始化问题
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from PIL import ImageFile
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import SUPPORTED_MODELS, build_model, count_parameters, freeze_backbone
from src.utils import AverageMeter, accuracy_topk, ensure_dir, get_device, plot_training_curve, save_json, set_seed, write_history_csv


def build_transforms(img_size: int):
    """构建训练、验证图像预处理。"""
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_tf, eval_tf


def train_one_epoch(model, loader, criterion, optimizer, device):
    """训练一个 epoch。"""
    model.train()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    for images, targets in tqdm(loader, desc="Train", ncols=100):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        acc1 = accuracy_topk(logits.detach(), targets, topk=(1,))[0]
        loss_meter.update(loss.item(), images.size(0))
        acc_meter.update(acc1, images.size(0))

    return loss_meter.avg, acc_meter.avg


@torch.no_grad()
def evaluate(model, loader, criterion, device, desc="Val"):
    """验证或测试。"""
    model.eval()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    for images, targets in tqdm(loader, desc=desc, ncols=100):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, targets)
        acc1 = accuracy_topk(logits, targets, topk=(1,))[0]

        loss_meter.update(loss.item(), images.size(0))
        acc_meter.update(acc1, images.size(0))

    return loss_meter.avg, acc_meter.avg


def main():
    parser = argparse.ArgumentParser(description="花卉识别模型训练")
    # 自动设置默认数据集路径
    # 你的数据现在大概率在 src/data/flowers_split
    CURRENT_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = Path(__file__).resolve().parents[1]

    if (CURRENT_DIR / "data" / "flowers_split" / "train").exists():
        DEFAULT_DATA_DIR = CURRENT_DIR / "data" / "flowers_split"
    else:
        DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "flowers_split"

    # 输出结果建议放在项目根目录 outputs 中
    DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs"

    parser.add_argument("--data_dir", type=str, default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--out_dir", type=str, default=str(DEFAULT_OUT_DIR))

    # 正式 Flowers102 数据集不要再用 tiny_cnn，改成 resnet18
    parser.add_argument("--model", type=str, default="resnet18", choices=SUPPORTED_MODELS)

    # Flowers102 是 102 类，建议训练 20 轮
    parser.add_argument("--epochs", type=int, default=20)

    parser.add_argument("--batch_size", type=int, default=32)

    # ResNet18 + 预训练模型常用学习率
    parser.add_argument("--lr", type=float, default=3e-4)

    parser.add_argument("--weight_decay", type=float, default=1e-4)

    # ResNet18 推荐输入 224×224
    parser.add_argument("--img_size", type=int, default=224)

    # Windows / PyCharm 下建议用 0，最稳定
    parser.add_argument("--num_workers", type=int, default=0)

    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=42)

    # 直接点 Run 时，默认使用 ImageNet 预训练权重
    parser.add_argument("--pretrained", action="store_true", default=True)

    parser.add_argument("--freeze_backbone", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    out_dir = ensure_dir(args.out_dir)

    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    test_dir = data_dir / "test"

    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(f"没有找到 train/val 目录，请先运行 split_dataset.py。当前 data_dir={data_dir.resolve()}")

    device = get_device(args.device)
    train_tf, eval_tf = build_transforms(args.img_size)

    train_set = datasets.ImageFolder(train_dir, transform=train_tf)
    val_set = datasets.ImageFolder(val_dir, transform=eval_tf)

    num_classes = len(train_set.classes)
    save_json(train_set.class_to_idx, out_dir / "labels.json")

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    model = build_model(args.model, num_classes, pretrained=args.pretrained)
    if args.freeze_backbone:
        freeze_backbone(model, args.model)
    model = model.to(device)

    total, trainable = count_parameters(model)
    print("\n训练配置")
    print(f"设备: {device}")
    print(f"模型: {args.model}")
    print(f"类别: {train_set.classes}")
    print(f"总参数量: {total:,}, 可训练参数量: {trainable:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.03)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    best_val_acc = 0.0
    history = []
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch [{epoch}/{args.epochs}]")
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device, desc="Val")
        scheduler.step()

        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        }
        history.append(row)

        print(f"epoch={epoch:03d}, train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")

        ckpt = {
            "model_state": model.state_dict(),
            "model_name": args.model,
            "num_classes": num_classes,
            "class_to_idx": train_set.class_to_idx,
            "idx_to_class": {v: k for k, v in train_set.class_to_idx.items()},
            "img_size": args.img_size,
            "epoch": epoch,
            "val_acc": val_acc,
            "args": vars(args),
        }

        torch.save(ckpt, out_dir / "last_model.pth")
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(ckpt, out_dir / "best_model.pth")
            print(f"已保存最佳模型：val_acc={best_val_acc:.4f}")

        write_history_csv(history, out_dir / "history.csv")
        plot_training_curve(history, out_dir)

    print(f"\n训练完成，用时 {(time.time() - start_time)/60:.2f} 分钟，最佳验证准确率={best_val_acc:.4f}")

    if test_dir.exists() and any(test_dir.iterdir()):
        print("\n开始测试集评估...")
        best_ckpt = torch.load(out_dir / "best_model.pth", map_location=device)
        model.load_state_dict(best_ckpt["model_state"])

        test_set = datasets.ImageFolder(test_dir, transform=eval_tf)
        test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
        test_loss, test_acc = evaluate(model, test_loader, criterion, device, desc="Test")

        print(f"测试集结果：test_loss={test_loss:.4f}, test_acc={test_acc:.4f}")
        with open(out_dir / "test_result.txt", "w", encoding="utf-8") as f:
            f.write(f"test_loss={test_loss:.6f}\n")
            f.write(f"test_acc={test_acc:.6f}\n")


if __name__ == "__main__":
    main()
