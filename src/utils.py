"""
工具函数。
"""

import csv
import json
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """固定随机种子，使实验结果尽量稳定。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def get_device(device_arg: str = "auto") -> torch.device:
    """自动选择 CPU 或 GPU。"""
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        print("警告：指定了 cuda，但当前没有可用 GPU，自动切换到 CPU。")
        return torch.device("cpu")
    return torch.device(device_arg)


def ensure_dir(path: str | Path) -> Path:
    """确保目录存在。"""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path: str | Path) -> None:
    """保存 JSON 文件。"""
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def accuracy_topk(logits: torch.Tensor, targets: torch.Tensor, topk=(1,)) -> List[float]:
    """计算 top-k 准确率。"""
    maxk = max(topk)
    batch_size = targets.size(0)

    _, pred = logits.topk(maxk, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(targets.view(1, -1).expand_as(pred))

    results = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0)
        results.append((correct_k / batch_size).item())
    return results


class AverageMeter:
    """记录平均值，例如平均 loss、平均 accuracy。"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.sum = 0.0
        self.count = 0
        self.avg = 0.0

    def update(self, val: float, n: int = 1):
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n
        self.avg = self.sum / max(1, self.count)


def write_history_csv(history: List[Dict], path: str | Path) -> None:
    """把每轮训练记录写入 CSV。"""
    path = Path(path)
    ensure_dir(path.parent)
    if not history:
        return

    keys = list(history[0].keys())
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in history:
            writer.writerow(row)


def plot_training_curve(history: List[Dict], out_dir: str | Path) -> None:
    """保存训练 loss 曲线和 accuracy 曲线。"""
    if not history:
        return

    import matplotlib.pyplot as plt

    out_dir = ensure_dir(out_dir)
    epochs = [h["epoch"] for h in history]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, [h["train_loss"] for h in history], label="train loss")
    plt.plot(epochs, [h["val_loss"] for h in history], label="val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "loss_curve.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, [h["train_acc"] for h in history], label="train acc")
    plt.plot(epochs, [h["val_acc"] for h in history], label="val acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "accuracy_curve.png", dpi=200)
    plt.close()
