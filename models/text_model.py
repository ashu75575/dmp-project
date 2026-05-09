"""
(Long Short-Term Memory) LSTM-based text classifier with an explicit feature vector for multimodal fusion.
"""

from __future__ import annotations

__all__ = ["TextModel"]

import torch
import torch.nn as nn


class TextModel(nn.Module):
    """
    Embedding → embedding dropout → bidirectional LSTM → feature concat → (LayerNorm) → classifier.

    Accepts padded integer sequences ``(batch, seq_len)`` (e.g. :class:`dataset.multimodal_dataset.MultimodalDataset`).
    Uses packed sequences so padding tokens do not affect the LSTM.

    Forward returns ``(features, logits)``:

    * ``features``: concatenation of the last forward and backward hidden states of the
      final LSTM layer, shape ``(batch, 2 * hidden_size)``, optionally layer-normalized
      for stable fusion with other modalities.
    * ``logits``: shape ``(batch, num_classes)``; dropout is applied before ``fc``.

    Parameters
    ----------
    vocab_size
        Size of the word embedding table (``len(dataset.vocab)``).
    num_classes
        Number of output classes.
    embed_dim
        Word embedding dimension.
    hidden_size
        Hidden size **per direction** (default 128); output width before concat is ``hidden_size``
        each way, ``2 * hidden_size`` after concat.
    num_layers
        Stacked bidirectional LSTM layers.
    dropout
        Dropout after embeddings, between LSTM layers (if ``num_layers > 1``), and before ``fc``.
    embedding_dropout
        Dropout applied to embedding outputs (defaults to ``dropout`` if ``None``).
    use_layer_norm
        If ``True``, apply :class:`~torch.nn.LayerNorm` to the concatenated feature vector
        before the classifier (and returned for fusion).
    padding_idx
        Index used for padding tokens (must match ``<pad>`` in your vocabulary, typically ``0``).

    Attributes
    ----------
    feature_dim
        Set in ``__init__`` to ``2 * hidden_size``; exposed for :class:`models.multimodal_model.MultimodalModel` and other fusion heads.
    """

    feature_dim: int

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        *,
        embed_dim: int = 128,
        hidden_size: int = 128,
        num_layers: int = 1,
        dropout: float = 0.3,
        embedding_dropout: float | None = None,
        use_layer_norm: bool = True,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.hidden_size = hidden_size
        self.padding_idx = padding_idx
        self.use_layer_norm = use_layer_norm

        ed = dropout if embedding_dropout is None else embedding_dropout
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.embedding_dropout = nn.Dropout(ed)

        self.lstm = nn.LSTM(
            embed_dim,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)

        out_dim = 2 * hidden_size
        self.feature_dim = out_dim
        self.feature_norm: nn.Module = (
            nn.LayerNorm(out_dim) if use_layer_norm else nn.Identity()
        )
        self.fc = nn.Linear(out_dim, num_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x
            Long tensor ``(batch, seq_len)`` with padding index ``self.padding_idx``.

        Returns
        -------
        features
            ``(batch, 2 * hidden_size)`` — forward/backward final hidden states concatenated,
            then optionally layer-normalized (still suitable for fusion).
        logits
            ``(batch, num_classes)`` — logits after dropout + linear.
        """
        if x.dim() != 2:
            raise ValueError(f"Expected x shape (batch, seq_len), got {tuple(x.shape)}")

        lengths = (x != self.padding_idx).sum(dim=1).clamp(min=1)

        embedded = self.embedding_dropout(self.embedding(x))
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )

        _, (h_n, _) = self.lstm(packed)
        # h_n: (num_layers * 2, batch, hidden_size) — last two rows are final layer forward/backward
        forward_h = h_n[-2]
        backward_h = h_n[-1]
        features = torch.cat([forward_h, backward_h], dim=-1)
        features = self.feature_norm(features)
        logits = self.fc(self.dropout(features))
        return features, logits
