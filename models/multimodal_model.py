"""
Fuse :class:`TextModel` and :class:`ImageModel` features into a single classification head.
"""

from __future__ import annotations

__all__ = ["MultimodalModel"]

import torch
import torch.nn as nn

from .image_model import ImageModel
from .text_model import TextModel


def _xavier_init_linears(module: nn.Module) -> None:
    """Apply Xavier uniform init to every :class:`~torch.nn.Linear` in *module*."""
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight, gain=1.0)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class MultimodalModel(nn.Module):
    """
    Layer-normalize per-modality features, concatenate, then a small MLP for fused logits.

    ``TextModel`` and ``ImageModel`` each return ``(features, modality_logits)``. By default
    only features feed the fusion MLP. Optionally, a weighted average of text and image
    logits is added to the fusion logits (simple late fusion of classifier outputs).

    Parameters
    ----------
    text_model
        Must define ``feature_dim`` and ``num_classes`` (see :class:`TextModel`).
    image_model
        Must define ``feature_dim`` and ``num_classes`` (see :class:`ImageModel`).
    num_classes
        Number of classes for the fusion head (should match both backbones if using modality logits).
    fusion_hidden
        Hidden size after concatenation. If ``None``, uses ``max(256, fusion_dim // 2)``.
    dropout
        Dropout after the first fusion linear + ReLU.
    modality_logit_weight
        If ``0.0`` (default), output is fusion logits only. If positive, adds
        ``weight * mean(text_logits, image_logits)`` to the fusion logits (ensemble-style).

    Attributes
    ----------
    fusion_dim
        ``text_model.feature_dim + image_model.feature_dim``.
    """

    def __init__(
        self,
        text_model: TextModel,
        image_model: ImageModel,
        num_classes: int,
        *,
        fusion_hidden: int | None = None,
        dropout: float = 0.3,
        modality_logit_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.text_model = text_model
        self.image_model = image_model
        self.num_classes = num_classes
        self.modality_logit_weight = modality_logit_weight

        td, vid = text_model.feature_dim, image_model.feature_dim
        fusion_dim = td + vid
        self.fusion_dim = fusion_dim
        hidden = fusion_hidden if fusion_hidden is not None else max(256, fusion_dim // 2)

        self.text_fusion_norm = nn.LayerNorm(td)
        self.image_fusion_norm = nn.LayerNorm(vid)

        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )
        _xavier_init_linears(self.fusion)

        if modality_logit_weight != 0.0:
            if text_model.num_classes != num_classes or image_model.num_classes != num_classes:
                raise ValueError(
                    "text_model.num_classes and image_model.num_classes must match num_classes "
                    "when modality_logit_weight != 0."
                )

    def forward(self, text_ids: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        text_ids
            Long tensor ``(batch, seq_len)``.
        images
            Float tensor ``(batch, 3, H, W)``.

        Returns
        -------
        torch.Tensor
            Logits ``(batch, num_classes)``.
        """
        if text_ids.dim() != 2:
            raise ValueError(f"text_ids must be (batch, seq_len), got {tuple(text_ids.shape)}")
        if images.dim() != 4:
            raise ValueError(f"images must be (batch, 3, H, W), got {tuple(images.shape)}")

        text_features, text_logits = self.text_model(text_ids)
        image_features, image_logits = self.image_model(images)

        if text_features.shape[0] != image_features.shape[0]:
            raise ValueError(
                f"Batch size mismatch: text {text_features.shape[0]} vs image {image_features.shape[0]}"
            )

        text_features = self.text_fusion_norm(text_features)
        image_features = self.image_fusion_norm(image_features)

        combined = torch.cat([text_features, image_features], dim=-1)
        fusion_logits = self.fusion(combined)

        if self.modality_logit_weight != 0.0:
            modality_mix = 0.5 * (text_logits + image_logits)
            fusion_logits = fusion_logits + self.modality_logit_weight * modality_mix

        return fusion_logits
