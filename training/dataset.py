import json
import random
import numpy as np
from pathlib import Path
from PIL import Image

import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_transforms(split: str, image_size: int = 224, level: str = "strong"):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    if split == "train":
        if level == "light":
            transforms = [
                A.RandomResizedCrop(image_size, image_size, scale=(0.8, 1.0)),
                A.HorizontalFlip(p=0.5),
                A.ColorJitter(0.2, 0.2, 0.2, 0.1, p=0.5),
            ]
        elif level == "medium":
            transforms = [
                A.RandomResizedCrop(image_size, image_size, scale=(0.7, 1.0)),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.2),
                A.RandomRotate90(p=0.3),
                A.ColorJitter(0.3, 0.3, 0.3, 0.1, p=0.6),
                A.GaussianBlur(p=0.2),
                A.GridDistortion(p=0.2),
            ]
        else:  # strong
            transforms = [
                A.RandomResizedCrop(image_size, image_size, scale=(0.5, 1.0)),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.3),
                A.RandomRotate90(p=0.5),
                A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=45, p=0.5),
                A.OneOf([
                    A.ColorJitter(0.4, 0.4, 0.4, 0.2),
                    A.HueSaturationValue(20, 30, 20),
                    A.RGBShift(20, 20, 20),
                ], p=0.7),
                A.OneOf([
                    A.GaussianBlur(blur_limit=5),
                    A.MotionBlur(blur_limit=5),
                    A.MedianBlur(blur_limit=3),
                ], p=0.3),
                A.OneOf([
                    A.GridDistortion(p=1.0),
                    A.ElasticTransform(p=1.0),
                    A.OpticalDistortion(p=1.0),
                ], p=0.3),
                A.RandomShadow(p=0.2),
                A.CoarseDropout(max_holes=8, max_height=32, max_width=32, p=0.3),
                A.Normalize(mean=mean, std=std),
                ToTensorV2(),
            ]
        if level != "strong":
            transforms += [A.Normalize(mean=mean, std=std), ToTensorV2()]
        return A.Compose(transforms)
    else:
        return A.Compose([
            A.Resize(int(image_size * 1.14), int(image_size * 1.14)),
            A.CenterCrop(image_size, image_size),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ])


class PlantDiseaseDataset(Dataset):
    def __init__(self, samples: list[dict], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = np.array(Image.open(sample["path"]).convert("RGB"))
        label = sample["label_idx"]

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented["image"]

        return image, label


def mixup_data(x, y, alpha=0.2):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def load_splits(splits_file: str) -> tuple:
    with open(splits_file, encoding="utf-8") as f:
        data = json.load(f)
    return data["train"], data["val"], data["test"], data["label_map"]
