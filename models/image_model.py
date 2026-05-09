"""
Image classifier built on pretrained ResNet18 with a separate feature vector for fusion.
"""

from __future__ import annotations

__all__ = ["ImageModel"]

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def _init_linear_xavier(module: nn.Linear) -> None:
    nn.init.xavier_uniform_(module.weight, gain=1.0)
    if module.bias is not None:
        nn.init.zeros_(module.bias)


class ImageModel(nn.Module):
    """
    Pretrained ResNet18 with early layers frozen, layer-normalized features for fusion, and a new head.

    Inputs must match ImageNet preprocessing (e.g. tensors from :func:`preprocessing.image_preprocessing.load_image`:
    shape ``(batch, 3, 224, 224)``, ImageNet-normalized).

    Forward returns ``(features, logits)``:

    * ``features``: pooled embedding passed through :class:`~torch.nn.LayerNorm` (shape
      ``(batch, 512)``) — use this tensor for multimodal fusion.
    * ``logits``: ``dropout(features) → fc`` (shape ``(batch, num_classes)``).

    Parameters
    ----------
    num_classes
        Number of output classes (replaces the original 1000-way ImageNet head).
    dropout
        Dropout probability applied before the final linear layer (training only).
    freeze_initial_layers
        If ``True`` (default), freeze ``conv1`` / ``bn1`` / ``layer1``–``layer3`` so only
        ``layer4`` and the head are trained.
    weights
        Torchvision weights for ResNet18 (default: ImageNet1K).

    Attributes
    ----------
    feature_dim
        Size of ``features`` last dimension (``512`` for ResNet18) — use when wiring fusion.
    """

    feature_dim: int = 512

    def __init__(
        self,
        num_classes: int,
        *,
        dropout: float = 0.3,
        freeze_initial_layers: bool = True,
        weights: ResNet18_Weights | None = ResNet18_Weights.DEFAULT,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes

        backbone = resnet18(weights=weights)

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.avgpool = backbone.avgpool

        in_features = backbone.fc.in_features
        self.layer_norm = nn.LayerNorm(in_features)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(in_features, num_classes)
        _init_linear_xavier(self.fc)

        if freeze_initial_layers:
            self._freeze_module(self.conv1)
            self._freeze_module(self.bn1)
            self._freeze_module(self.layer1)
            self._freeze_module(self.layer2)
            self._freeze_module(self.layer3)

    @staticmethod
    def _freeze_module(module: nn.Module) -> None:
        for p in module.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x
            Float tensor ``(batch, 3, H, W)`` with ImageNet normalization.

        Returns
        -------
        features
            ``(batch, 512)`` — layer-normalized pooled embedding for fusion.
        logits
            ``(batch, num_classes)`` — after dropout and the final linear layer.
        """
        if x.dim() != 4:
            raise ValueError(f"Expected x shape (batch, 3, H, W), got {tuple(x.shape)}")

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        pooled = torch.flatten(x, 1)
        features = self.layer_norm(pooled)
        logits = self.fc(self.dropout(features))
        return features, logits
