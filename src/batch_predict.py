"""
批量预测。
"""

import argparse
import csv
import sys
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import load_trained_model, predict_image
from src.utils import ensure_dir, get_device


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    parser = argparse.ArgumentParser(description="批量预测花卉图片")
    parser.add_argument("--ckpt", type=str, default="outputs/best_model.pth")
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--out_csv", type=str, default="outputs/batch_predictions.csv")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--topk", type=int, default=3)
    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    images = [p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]
    if not images:
        raise RuntimeError(f"{image_dir} 中没有找到图片")

    device = get_device(args.device)
    model, idx_to_class, img_size = load_trained_model(args.ckpt, device)

    out_csv = Path(args.out_csv)
    ensure_dir(out_csv.parent)

    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        header = ["image", "top1_class", "top1_prob"]
        for i in range(1, args.topk + 1):
            header += [f"top{i}_class", f"top{i}_prob"]
        writer.writerow(header)

        for img in tqdm(images, desc="Batch Predict", ncols=100):
            results = predict_image(model, img, idx_to_class, img_size, device, args.topk)
            row = [str(img), results[0]["class_name"], f"{results[0]['prob']:.6f}"]
            for r in results:
                row += [r["class_name"], f"{r['prob']:.6f}"]
            writer.writerow(row)

    print(f"批量预测完成：{out_csv}")


if __name__ == "__main__":
    main()
