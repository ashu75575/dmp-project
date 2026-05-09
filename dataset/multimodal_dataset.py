from __future__ import annotations

__all__ = ["MultimodalDataset"]

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from preprocessing.image_preprocessing import load_image
from preprocessing.text_preprocessing import clean_text

# Special tokens for word vocabulary (indices 0 and 1 when built by this class)
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def _validate_external_vocab(vocab: dict[str, int]) -> dict[str, int]:
    """
    Ensure a shared vocab is usable across train/val/test.

    Requires ``<pad>`` and ``<unk>`` keys so padding and unknown words are consistent.
    Returns a shallow copy so callers cannot mutate the dataset's mapping accidentally.
    """
    if PAD_TOKEN not in vocab or UNK_TOKEN not in vocab:
        raise ValueError(
            f"External vocab must include '{PAD_TOKEN}' and '{UNK_TOKEN}' keys."
        )
    return dict(vocab)


class MultimodalDataset(Dataset):
    """
    Word-level integer sequences (no external tokenizer), fixed-length padding, and image tensors.

    **Vocabulary**

    * ``vocab is None`` (typical **training** split): build a vocabulary from all cleaned
      text in this dataframe (sorted unique words, plus ``<pad>`` / ``<unk>``).
    * ``vocab`` is a dict (typical **validation / test**): reuse indices from training;
      any word not in the dict is mapped to ``<unk>``.

    **Sequence length**

    All text rows are truncated to ``max_seq_len`` tokens, then padded on the right with
    ``<pad>`` so every row has length exactly ``max_seq_len``.

    Parameters
    ----------
    dataframe
        Must contain the columns given by ``text_col``, ``image_col``, and ``label_col``.
    vocab
        If ``None``, build vocabulary from this dataframe's cleaned text.
        If provided, must include ``<pad>`` and ``<unk>`` (same mapping as training).
    max_seq_len
        Maximum number of word tokens per example; shorter sequences are padded, longer are truncated.
    text_col
        Raw tweet text (cleaned inside this dataset).
    image_col
        Filesystem path to an image (passed to :func:`preprocessing.image_preprocessing.load_image`).
    label_col
        Integer class id per row (e.g. ``\"label\"`` or ``\"label_encoded\"``).

    Attributes
    ----------
    vocab : dict[str, int]
        Word (or special token) string to index.
    max_seq_len : int
        Configured cap; every text tensor has shape ``(max_seq_len,)``.
    vocab_size : int
        ``len(vocab)``.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        *,
        vocab: dict[str, int] | None = None,
        max_seq_len: int = 30,
        text_col: str = "tweet_text",
        image_col: str = "image_path",
        label_col: str = "label",
    ) -> None:
        missing = {text_col, image_col, label_col} - set(dataframe.columns)
        if missing:
            raise ValueError(f"DataFrame is missing required columns: {sorted(missing)}")
        if len(dataframe) == 0:
            raise ValueError("DataFrame has no rows.")
        if max_seq_len < 1:
            raise ValueError("max_seq_len must be >= 1.")

        self._text_col = text_col
        self._image_col = image_col
        self._label_col = label_col
        self.max_seq_len = max_seq_len

        self._df = dataframe[[text_col, image_col, label_col]].copy()

        self._cleaned_texts: list[str] = [
            clean_text(str(t)) for t in self._df[text_col].tolist()
        ]

        if vocab is None:
            self.vocab = self._build_vocabulary(self._cleaned_texts)
        else:
            self.vocab = _validate_external_vocab(vocab)

        encoded: list[list[int]] = [
            self._encode_tokens(self._tokenize(t)) for t in self._cleaned_texts
        ]

        pad_idx = self.vocab[PAD_TOKEN]
        padded: list[list[int]] = []
        for seq in encoded:
            if len(seq) > self.max_seq_len:
                seq = seq[: self.max_seq_len]
            pad_tail = [pad_idx] * (self.max_seq_len - len(seq))
            padded.append(seq + pad_tail)

        self._text_tensor = torch.tensor(padded, dtype=torch.long)

        self._image_paths: list[str] = [str(p) for p in self._df[image_col].tolist()]
        self._labels = torch.tensor(self._df[label_col].values, dtype=torch.long)

        self.vocab_size: int = len(self.vocab)

        self._image_placeholder = torch.zeros(3, 224, 224, dtype=torch.float32)

    @staticmethod
    def _tokenize(cleaned: str) -> list[str]:
        """Split cleaned text on whitespace; empty string -> empty list."""
        if not cleaned or not cleaned.strip():
            return []
        return cleaned.split()

    def _build_vocabulary(self, cleaned_texts: list[str]) -> dict[str, int]:
        """Assign indices: 0 = PAD, 1 = UNK, then sorted unique words from *cleaned_texts*."""
        word_set: set[str] = set()
        for text in cleaned_texts:
            word_set.update(self._tokenize(text))
        sorted_words = sorted(word_set)
        out: dict[str, int] = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        for i, w in enumerate(sorted_words, start=2):
            out[w] = i
        return out

    def _encode_tokens(self, tokens: list[str]) -> list[int]:
        """Map tokens to ids; OOV words -> UNK (required for external vocab)."""
        unk = self.vocab[UNK_TOKEN]
        return [self.vocab.get(tok, unk) for tok in tokens]

    def __len__(self) -> int:
        return len(self._labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        text_tensor
            Long tensor of shape ``(max_seq_len,)`` (truncated then padded).
        image_tensor
            Float tensor ``(3, 224, 224)``, ImageNet-normalized when load succeeds;
            otherwise a zero placeholder of the same shape.
        label_tensor
            Scalar long tensor (class index).
        """
        text_row = self._text_tensor[index]
        path = self._image_paths[index]
        label = self._labels[index]

        img = load_image(path)
        if img is None:
            image_tensor = self._image_placeholder
        else:
            image_tensor = img

        return text_row.clone(), image_tensor.clone(), label.clone()


def _example_dataloader() -> None:
    """Train with built vocab; val reuses vocab and the same max_seq_len."""
    from pathlib import Path

    # Project root (parent of ``dataset/``)
    repo = Path(__file__).resolve().parents[1]
    csv_path = repo / "processed_crisis_mmd.csv"
    if not csv_path.is_file():
        print(f"Example skipped: {csv_path} not found.")
        return

    df = pd.read_csv(csv_path)
    n_val = min(500, len(df) // 10)
    train_df = df.iloc[:-n_val].reset_index(drop=True)
    val_df = df.iloc[-n_val:].reset_index(drop=True)

    max_len = 30
    train_ds = MultimodalDataset(
        train_df,
        vocab=None,
        max_seq_len=max_len,
        text_col="tweet_text",
        image_col="image_path",
        label_col="label_encoded",
    )
    val_ds = MultimodalDataset(
        val_df,
        vocab=train_ds.vocab,
        max_seq_len=max_len,
        text_col="tweet_text",
        image_col="image_path",
        label_col="label_encoded",
    )

    loader = DataLoader(
        train_ds,
        batch_size=4,
        shuffle=True,
        num_workers=0,
    )

    batch_text, batch_img, batch_y = next(iter(loader))
    print("Train batch text shape:", tuple(batch_text.shape), "(expected (*, %d))" % max_len)
    print("Val vocab size matches:", val_ds.vocab_size == train_ds.vocab_size)
    print("Batch image shape:", tuple(batch_img.shape))
    print("Batch labels shape:", tuple(batch_y.shape))


if __name__ == "__main__":
    _example_dataloader()
