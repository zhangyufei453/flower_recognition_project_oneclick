"""
自动生成演示花卉数据集。

生成的不是网络真实照片，而是程序绘制的花卉图像。
作用是让项目可以一键跑通完整流程。
"""

import argparse
import math
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


CLASSES = ["rose", "tulip", "sunflower", "daisy", "dandelion"]


def random_background(size):
    """生成浅色噪声背景。"""
    base = np.array([random.randint(220, 245), random.randint(225, 250), random.randint(220, 245)], dtype=np.uint8)
    noise = np.random.normal(0, 6, size=(size, size, 3))
    img = np.clip(base + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(img, mode="RGB")


def draw_stem_and_leaves(draw, cx, cy, size):
    """画花茎和叶子。"""
    draw.line([(cx, cy + size * 0.1), (cx + random.randint(-7, 7), size * 0.92)], fill=(40, 135, 55), width=max(3, size // 45))
    leaf_color = (45, random.randint(120, 170), 55)
    for side in [-1, 1]:
        lx = cx + side * random.randint(size // 12, size // 6)
        ly = random.randint(int(size * 0.58), int(size * 0.75))
        draw.ellipse([lx - size//10, ly - size//25, lx + size//10, ly + size//25], fill=leaf_color)


def draw_petal_flower(draw, cx, cy, size, petal_color, center_color, petals):
    """画放射状花瓣。"""
    for i in range(petals):
        angle = 2 * math.pi * i / petals + random.uniform(-0.1, 0.1)
        px = cx + math.cos(angle) * size * 0.16
        py = cy + math.sin(angle) * size * 0.16
        rx = size * random.uniform(0.09, 0.13)
        ry = size * random.uniform(0.17, 0.24)
        draw.ellipse([px-rx, py-ry, px+rx, py+ry], fill=petal_color)
    r = size * 0.09
    draw.ellipse([cx-r, cy-r, cx+r, cy+r], fill=center_color)


def draw_rose(draw, cx, cy, size):
    """画玫瑰，多层红色花瓣。"""
    colors = [(190, 35, 70), (220, 55, 95), (170, 25, 65), (235, 85, 120)]
    for layer in range(4):
        petals = 8 + layer * 2
        radius = size * (0.19 - layer * 0.035)
        rx = size * (0.11 - layer * 0.012)
        ry = size * (0.07 - layer * 0.006)
        for i in range(petals):
            angle = 2 * math.pi * i / petals + layer * 0.35
            px = cx + math.cos(angle) * radius
            py = cy + math.sin(angle) * radius
            draw.ellipse([px-rx, py-ry, px+rx, py+ry], fill=random.choice(colors))
    r = size * 0.06
    draw.ellipse([cx-r, cy-r, cx+r, cy+r], fill=(130, 20, 50))


def draw_tulip(draw, cx, cy, size):
    """画郁金香，杯状大花瓣。"""
    c = random.choice([(210, 40, 90), (230, 70, 120), (200, 30, 80), (235, 90, 140)])
    w = size * 0.14
    h = size * 0.25
    boxes = [
        [cx - w*1.8, cy - h*0.7, cx + w*0.2, cy + h],
        [cx - w*0.2, cy - h, cx + w*0.2, cy + h],
        [cx - w*0.2, cy - h*0.7, cx + w*1.8, cy + h],
    ]
    for b in boxes:
        draw.ellipse(b, fill=c)
    draw.polygon([(cx-int(size*0.18), cy+int(size*0.1)), (cx+int(size*0.18), cy+int(size*0.1)), (cx, cy+int(size*0.25))], fill=(180, 30, 80))


def draw_one(class_name, size):
    """生成单张指定类别的花卉图。"""
    img = random_background(size)
    draw = ImageDraw.Draw(img)
    cx = size // 2 + random.randint(-8, 8)
    cy = int(size * 0.38) + random.randint(-6, 6)

    draw_stem_and_leaves(draw, cx, cy, size)

    if class_name == "rose":
        draw_rose(draw, cx, cy, size)
    elif class_name == "tulip":
        draw_tulip(draw, cx, cy, size)
    elif class_name == "sunflower":
        draw_petal_flower(draw, cx, cy, size, (245, 195, 35), (90, 55, 25), random.randint(14, 20))
    elif class_name == "daisy":
        draw_petal_flower(draw, cx, cy, size, (245, 245, 235), (240, 190, 35), random.randint(10, 16))
    elif class_name == "dandelion":
        draw_petal_flower(draw, cx, cy, size, (240, 210, 45), (225, 170, 30), random.randint(20, 28))

    if random.random() < 0.35:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 0.6)))
    return img


def main():
    parser = argparse.ArgumentParser(description="生成演示花卉数据集")
    parser.add_argument("--out_dir", type=str, default="data/raw_demo")
    parser.add_argument("--images_per_class", type=int, default=60)
    parser.add_argument("--img_size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.out_dir)
    if out_dir.exists() and args.overwrite:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for class_name in CLASSES:
        class_dir = out_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for i in range(args.images_per_class):
            img = draw_one(class_name, args.img_size)
            img.save(class_dir / f"{class_name}_{i:04d}.jpg", quality=95)
        print(f"{class_name}: 已生成 {args.images_per_class} 张")

    print(f"\n演示数据集生成完成：{out_dir.resolve()}")


if __name__ == "__main__":
    main()
