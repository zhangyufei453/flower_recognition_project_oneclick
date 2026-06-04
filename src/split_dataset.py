"""
划分数据集脚本。

输入：
data/raw/类别名/图片.jpg

输出：
data/flowers_split/train/类别名/图片.jpg
data/flowers_split/val/类别名/图片.jpg
data/flowers_split/test/类别名/图片.jpg
"""

import argparse
import random
import shutil
from pathlib import Path


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(class_dir: Path):
    """列出某个类别文件夹下所有图片。"""
    return [p for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]


def copy_images(images, dst_class_dir: Path):
    """复制图片并避免重名覆盖。"""
    dst_class_dir.mkdir(parents=True, exist_ok=True)
    for idx, src in enumerate(images):
        dst = dst_class_dir / f"{idx:06d}_{src.name}"
        shutil.copy2(src, dst)


def main():
    parser = argparse.ArgumentParser(description="划分花卉数据集")
    parser.add_argument("--raw_dir", type=str, default="data/raw")
    parser.add_argument("--out_dir", type=str, default="data/flowers_split")
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)

    if not raw_dir.exists():
        raise FileNotFoundError(f"原始数据目录不存在：{raw_dir}")

    if abs(args.train_ratio + args.val_ratio + args.test_ratio - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio 必须等于 1")

    if out_dir.exists() and args.overwrite:
        shutil.rmtree(out_dir)

    random.seed(args.seed)

    class_dirs = sorted([p for p in raw_dir.iterdir() if p.is_dir()])
    if len(class_dirs) < 2:
        raise RuntimeError("至少需要 2 个类别文件夹，例如 data/raw/rose 和 data/raw/tulip")

    print(f"发现 {len(class_dirs)} 个类别：{[p.name for p in class_dirs]}")

    for class_dir in class_dirs:
        images = list_images(class_dir)
        random.shuffle(images)

        if len(images) < 3:
            print(f"警告：{class_dir.name} 图片少于 3 张，已跳过")
            continue

        n = len(images)
        n_train = int(n * args.train_ratio)
        n_val = int(n * args.val_ratio)

        train_imgs = images[:n_train]
        val_imgs = images[n_train:n_train+n_val]
        test_imgs = images[n_train+n_val:]

        copy_images(train_imgs, out_dir / "train" / class_dir.name)
        copy_images(val_imgs, out_dir / "val" / class_dir.name)
        copy_images(test_imgs, out_dir / "test" / class_dir.name)

        print(f"{class_dir.name}: 总数={n}, train={len(train_imgs)}, val={len(val_imgs)}, test={len(test_imgs)}")

    print(f"\n划分完成：{out_dir.resolve()}")


if __name__ == "__main__":
    main()
