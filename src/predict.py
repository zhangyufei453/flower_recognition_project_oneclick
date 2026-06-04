"""
单张图片预测。
"""

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import build_model
from src.utils import get_device


def build_eval_transform(img_size: int):
    """预测时的图像预处理。"""
    return transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def load_trained_model(ckpt_path, device):
    """加载训练好的模型。"""
    ckpt = torch.load(ckpt_path, map_location=device)
    model = build_model(ckpt["model_name"], ckpt["num_classes"], pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    idx_to_class = {int(k): v for k, v in ckpt["idx_to_class"].items()}
    img_size = ckpt.get("img_size", 128)
    return model, idx_to_class, img_size


@torch.no_grad()
def predict_image(model, image_path, idx_to_class, img_size, device, topk=5):
    """对单张图片进行预测，返回 top-k 类别和概率。"""
    image = Image.open(image_path).convert("RGB")
    x = build_eval_transform(img_size)(image).unsqueeze(0).to(device)

    logits = model(x)
    probs = torch.softmax(logits, dim=1)[0]

    topk = min(topk, len(idx_to_class))
    values, indices = torch.topk(probs, k=topk)

    results = []
    for prob, idx in zip(values.cpu().tolist(), indices.cpu().tolist()):
        results.append({"class_name": idx_to_class[int(idx)], "prob": float(prob)})
    return results


def main():
    parser = argparse.ArgumentParser(description="单张花卉图片预测")
    parser.add_argument("--ckpt", type=str, default="outputs/best_model.pth")
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--topk", type=int, default=5)
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    image_path = Path(args.image)

    if not ckpt_path.exists():
        raise FileNotFoundError(f"模型文件不存在：{ckpt_path}")
    if not image_path.exists():
        raise FileNotFoundError(f"图片不存在：{image_path}")

    device = get_device(args.device)
    model, idx_to_class, img_size = load_trained_model(ckpt_path, device)
    results = predict_image(model, image_path, idx_to_class, img_size, device, args.topk)

    print("\n预测完成")
    print(f"图片路径: {image_path}")
    print(f"预测类别: {results[0]['class_name']}")
    print(f"置信度: {results[0]['prob']:.4f}")

    print("\nTop-k：")
    for i, r in enumerate(results, 1):
        print(f"{i}. {r['class_name']:<20} {r['prob']:.4f}")


if __name__ == "__main__":
    main()
