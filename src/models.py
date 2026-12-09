"""
models.py - The two model architectures used in this project.

1. BaselineCNN        - a small CNN written from scratch (our baseline)
2. MobileNetV2Transfer - transfer learning from the ImageNet pre-trained
                         MobileNetV2, with a new classifier head

Both take an image tensor of shape (B, 3, 224, 224) and output
(B, n_classes) logits.
"""
import torch
import torch.nn as nn


class BaselineCNN(nn.Module):
    """A compact CNN designed for the flower task.

    Architecture (input 3x224x224 -> output n_classes):
        Conv(32)  -> BN -> ReLU -> MaxPool
        Conv(64)  -> BN -> ReLU -> MaxPool
        Conv(128) -> BN -> ReLU -> MaxPool
        Conv(256) -> BN -> ReLU -> MaxPool
        GlobalAveragePooling          # (256,14,14) -> (256,)
        FC(256 -> 256)  -> ReLU -> Dropout(0.3)
        FC(256 -> 128)  -> ReLU -> Dropout(0.3)
        FC(128 -> n_classes)

    Design choices:
      - 4 conv blocks, each followed by MaxPool2: feature map shrinks
        224 -> 112 -> 56 -> 28 -> 14.
      - BatchNorm after every conv: stabilises training and acts as a
        mild regulariser.
      - GlobalAveragePooling instead of Flatten: the FC layer sees a
        fixed 256-dim vector regardless of input size, and is less
        prone to memorising spatial positions (overfitting).
      - Two Dropout layers on the classifier head.
    """

    def __init__(self, n_classes: int, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        # after the 4 MaxPools the feature map is (256,14,14);
        # forward() applies GlobalAveragePooling first -> (256,),
        # so the head sees a fixed 256-dim vector.
        self.classifier = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.mean(dim=(2, 3))                     # global average pooling
        return self.classifier(x)


class MobileNetV2Transfer(nn.Module):
    """Transfer learning on top of the pre-trained MobileNetV2.

    - features: the whole MobileNetV2 backbone, initialised from
      ImageNet (1000 classes) weights via torchvision.
    - classifier: a fresh head Linear(1280 -> n_classes) replacing the
      original 1000-way head.

    Fine-tuning policy:
      By default every layer is fine-tuned (freeze_feature=False).
      This works well here because our domain (flowers) overlaps with
      ImageNet's plant/flower content, so the pretrained features are a
      strong starting point and adapt further with our data.
      Set freeze_feature=True to freeze the backbone (faster, only the
      head learns) - useful when data or GPU memory is very limited.

    MobileNetV2 uses inverted residual blocks with depthwise separable
    convolutions: ~2.3M parameters, a very good accuracy/size tradeoff.
    """

    def __init__(self, n_classes: int, freeze_feature: bool = False):
        super().__init__()
        from torchvision import models
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
        # weights=... downloads the ImageNet weights automatically
        base = models.mobilenet_v2(weights=weights)

        if freeze_feature:
            for p in base.features.parameters():
                p.requires_grad = False

        self.features = base.features
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(1280, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)                       # (B, 1280, 7, 7)
        x = x.mean(dim=(2, 3))                     # GAP -> (B, 1280)
        return self.classifier(x)
