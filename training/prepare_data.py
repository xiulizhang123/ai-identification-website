"""
合并多个数据集，生成统一的 train/val/test 分割文件。
支持: PlantVillage, PlantDoc, Rice Diseases, Paddy Doctor, Cassava
"""

import os
import json
import shutil
import random
from pathlib import Path
from collections import defaultdict
import pandas as pd
from PIL import Image
from tqdm import tqdm


DATA_ROOT = Path("./data")
OUTPUT_DIR = Path("./data/merged")
SPLITS_FILE = Path("./data/splits.json")

DATASETS = {
    "plantvillage": {
        "path": DATA_ROOT / "plantvillage",
        "structure": "imagefolder",   # 直接 class/image.jpg 结构
        "search_depth": 3,
    },
    "plantdoc": {
        "path": DATA_ROOT / "plantdoc" / "train",
        "structure": "imagefolder",
        "search_depth": 2,
    },
    "rice_diseases": {
        "path": DATA_ROOT / "rice_diseases",
        "structure": "imagefolder",
        "search_depth": 2,
    },
    "paddy_doctor": {
        "path": DATA_ROOT / "paddy_doctor" / "train_images",
        "structure": "imagefolder",
        "search_depth": 2,
    },
}

VALID_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def collect_images(dataset_name: str, cfg: dict) -> list[dict]:
    root = cfg["path"]
    if not root.exists():
        print(f"  [跳过] {dataset_name}: {root} 不存在")
        return []

    samples = []
    for class_dir in sorted(root.iterdir()):
        if not class_dir.is_dir():
            continue
        label = class_dir.name.strip()
        for img_path in class_dir.rglob("*"):
            if img_path.suffix in VALID_EXTS:
                samples.append({
                    "path": str(img_path),
                    "label": label,
                    "source": dataset_name,
                })
    return samples


def verify_image(path: str) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def build_label_map(all_samples: list[dict]) -> dict:
    labels = sorted(set(s["label"] for s in all_samples))
    return {label: idx for idx, label in enumerate(labels)}


def split_samples(samples: list[dict], train=0.8, val=0.1):
    random.seed(42)
    by_class = defaultdict(list)
    for s in samples:
        by_class[s["label"]].append(s)

    train_set, val_set, test_set = [], [], []
    for label, items in by_class.items():
        random.shuffle(items)
        n = len(items)
        n_train = int(n * train)
        n_val = int(n * val)
        train_set.extend(items[:n_train])
        val_set.extend(items[n_train:n_train + n_val])
        test_set.extend(items[n_train + n_val:])

    return train_set, val_set, test_set


def main():
    print("=" * 60)
    print("  数据集合并与分割工具")
    print("=" * 60)

    all_samples = []
    for name, cfg in DATASETS.items():
        print(f"\n扫描 {name}...")
        samples = collect_images(name, cfg)
        print(f"  找到 {len(samples)} 张图像")
        all_samples.extend(samples)

    print(f"\n总计: {len(all_samples)} 张图像")

    # 可选：验证图像（速度慢，可注释掉）
    # print("\n验证图像完整性...")
    # all_samples = [s for s in tqdm(all_samples) if verify_image(s["path"])]

    label_map = build_label_map(all_samples)
    for s in all_samples:
        s["label_idx"] = label_map[s["label"]]

    print(f"类别总数: {len(label_map)}")

    train_set, val_set, test_set = split_samples(all_samples)
    print(f"\n训练集: {len(train_set)} | 验证集: {len(val_set)} | 测试集: {len(test_set)}")

    splits = {
        "label_map": label_map,
        "num_classes": len(label_map),
        "train": train_set,
        "val": val_set,
        "test": test_set,
        "stats": {
            "total": len(all_samples),
            "train": len(train_set),
            "val": len(val_set),
            "test": len(test_set),
            "classes": len(label_map),
        }
    }

    SPLITS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(SPLITS_FILE, "w", encoding="utf-8") as f:
        json.dump(splits, f, ensure_ascii=False, indent=2)

    print(f"\n分割文件已保存: {SPLITS_FILE}")

    # 生成类别统计报告
    df = pd.DataFrame(all_samples)
    stats = df.groupby(["label", "source"]).size().unstack(fill_value=0)
    stats["total"] = stats.sum(axis=1)
    stats = stats.sort_values("total", ascending=False)
    stats.to_csv(DATA_ROOT / "class_stats.csv")
    print(f"类别统计已保存: {DATA_ROOT / 'class_stats.csv'}")
    print("\n各类别图像数 (Top 20):")
    print(stats["total"].head(20).to_string())


if __name__ == "__main__":
    main()
