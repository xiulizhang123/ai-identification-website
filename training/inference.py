"""
推理脚本 - 加载训练好的模型对单张图片进行预测
用法: python inference.py --image path/to/leaf.jpg --checkpoint checkpoints/best.pth
"""

import json
import argparse
import numpy as np
from pathlib import Path
from PIL import Image

import torch
import torch.nn.functional as F

from dataset import get_transforms
from model import build_model


def load_model(checkpoint_path: str, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ckpt["config"]
    label_map = ckpt["label_map"]
    idx_to_label = {v: k for k, v in label_map.items()}
    num_classes = len(label_map)

    model = build_model(
        cfg["model"]["backbone"],
        num_classes,
        pretrained=False,
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, idx_to_label, cfg


def predict(model, image_path: str, idx_to_label: dict, cfg: dict, device: torch.device, top_k: int = 5):
    image = np.array(Image.open(image_path).convert("RGB"))
    transform = get_transforms("test", cfg["model"]["image_size"])
    tensor = transform(image=image)["image"].unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1)[0]

    top_probs, top_indices = probs.topk(top_k)
    results = []
    for prob, idx in zip(top_probs.cpu().tolist(), top_indices.cpu().tolist()):
        results.append({"label": idx_to_label[idx], "confidence": round(prob, 4)})
    return results


def main():
    parser = argparse.ArgumentParser(description="病虫害识别推理")
    parser.add_argument("--image", required=True, help="待识别图片路径")
    parser.add_argument("--checkpoint", default="checkpoints/best.pth")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    model, idx_to_label, cfg = load_model(args.checkpoint, device)
    results = predict(model, args.image, idx_to_label, cfg, device, args.top_k)

    print(f"\n图片: {args.image}")
    print(f"{'排名':<4} {'类别':<45} {'置信度':<8}")
    print("-" * 60)
    for i, r in enumerate(results, 1):
        bar = "█" * int(r["confidence"] * 30)
        print(f"{i:<4} {r['label']:<45} {r['confidence']:.2%}  {bar}")


if __name__ == "__main__":
    main()
