import torch
import torch.nn as nn
import timm


def build_model(backbone: str, num_classes: int, pretrained: bool = True, dropout: float = 0.3):
    model = timm.create_model(
        backbone,
        pretrained=pretrained,
        num_classes=0,  # 移除原始分类头
        drop_rate=dropout,
    )
    in_features = model.num_features
    model.classifier = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, num_classes),
    )
    # timm 的 forward_features + classifier
    model.reset_classifier(num_classes, global_pool="avg")
    return model


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, label_smoothing: float = 0.1, reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.reduction = reduction
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing, reduction="none")

    def forward(self, inputs, targets):
        ce_loss = self.ce(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        if self.reduction == "mean":
            return focal_loss.mean()
        return focal_loss
