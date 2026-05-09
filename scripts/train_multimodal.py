#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.multimodal_dataset import MultimodalDataset
from models.image_model import ImageModel
from models.multimodal_model import MultimodalModel
from models.text_model import TextModel


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def class_weights_tensor(
    train_labels: np.ndarray,
    num_classes: int,
    device: torch.device,
) -> torch.Tensor:
    """Balanced class weights for ``CrossEntropyLoss`` (inverse frequency)."""
    classes = np.arange(num_classes)
    weights = compute_class_weight("balanced", classes=classes, y=train_labels)
    return torch.tensor(weights, dtype=torch.float32, device=device)


@dataclass(frozen=True)
class EvalMetrics:
    """Aggregated metrics on a split (e.g. validation)."""

    loss: float
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    n = 0
    for text, images, labels in tqdm(loader, desc="train", leave=False):
        text = text.to(device)
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(text, images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        bs = labels.size(0)
        total_loss += loss.item() * bs
        correct += (logits.argmax(dim=-1) == labels).sum().item()
        n += bs

    return total_loss / max(n, 1), correct / max(n, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> EvalMetrics:
    """Loss, accuracy, and sklearn macro precision / recall / F1 on *loader*."""
    model.eval()
    total_loss = 0.0
    correct = 0
    n = 0
    all_preds: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    for text, images, labels in tqdm(loader, desc="val", leave=False):
        text = text.to(device)
        images = images.to(device)
        labels = labels.to(device)
        logits = model(text, images)
        loss = criterion(logits, labels)
        bs = labels.size(0)
        total_loss += loss.item() * bs
        preds = logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        n += bs
        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    y_pred = np.concatenate(all_preds, axis=0)
    y_true = np.concatenate(all_labels, axis=0)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    return EvalMetrics(
        loss=total_loss / max(n, 1),
        accuracy=correct / max(n, 1),
        precision_macro=float(precision),
        recall_macro=float(recall),
        f1_macro=float(f1),
    )


@dataclass
class EarlyStoppingState:
    """Track validation loss for early stopping."""

    patience: int
    min_delta: float
    best_loss: float = float("inf")
    epochs_without_improve: int = 0

    def step(self, val_loss: float) -> bool:
        """
        Update state with latest validation loss.

        Returns
        -------
        bool
            ``True`` if training should stop.
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.epochs_without_improve = 0
        else:
            self.epochs_without_improve += 1
        return self.epochs_without_improve >= self.patience


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    root = _repo_root()
    default_csv = root / "processed_crisis_mmd.csv"
    default_out = root / "checkpoints"

    p = argparse.ArgumentParser(description="Train MultimodalModel on processed CSV.")
    p.add_argument(
        "--csv",
        type=Path,
        default=default_csv,
        help="Processed dataframe CSV (default: processed_crisis_mmd.csv in project root).",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=default_out,
        help="Directory for best checkpoint (default: checkpoints/).",
    )
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--max-seq-len", type=int, default=30)
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--text-col", type=str, default="tweet_text")
    p.add_argument(
        "--image-col",
        type=str,
        default="image_path",
        help="Column with absolute or resolvable image paths.",
    )
    p.add_argument("--label-col", type=str, default="label_encoded")
    p.add_argument(
        "--lr-step-size",
        type=int,
        default=3,
        help="StepLR: decay every N epochs.",
    )
    p.add_argument(
        "--lr-gamma",
        type=float,
        default=0.5,
        help="StepLR: multiply LR by this factor each step.",
    )
    p.add_argument(
        "--no-class-weights",
        action="store_true",
        help="Disable balanced class weights in CrossEntropyLoss.",
    )
    p.add_argument(
        "--early-stopping-patience",
        type=int,
        default=5,
        help="Stop if val loss does not improve for this many epochs (0 = disabled).",
    )
    p.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=0.0,
        help="Minimum val loss decrease to count as improvement.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _set_seed(args.seed)

    csv_path = Path(args.csv)
    if not csv_path.is_file():
        print(f"error: CSV not found: {csv_path}", file=sys.stderr)
        return 1

    df = pd.read_csv(csv_path)
    required = {args.text_col, args.image_col, args.label_col}
    if missing := required - set(df.columns):
        print(f"error: CSV missing columns: {sorted(missing)}", file=sys.stderr)
        return 1

    labels = df[args.label_col].astype(int)
    num_classes = int(labels.max()) + 1
    if num_classes < 2:
        print("error: need at least 2 classes", file=sys.stderr)
        return 1

    train_df, val_df = train_test_split(
        df,
        test_size=args.val_fraction,
        random_state=args.seed,
        stratify=labels,
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    train_ds = MultimodalDataset(
        train_df,
        vocab=None,
        max_seq_len=args.max_seq_len,
        text_col=args.text_col,
        image_col=args.image_col,
        label_col=args.label_col,
    )
    val_ds = MultimodalDataset(
        val_df,
        vocab=train_ds.vocab,
        max_seq_len=args.max_seq_len,
        text_col=args.text_col,
        image_col=args.image_col,
        label_col=args.label_col,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | train batches: {len(train_loader)} | val batches: {len(val_loader)}")
    print(f"num_classes={num_classes} | vocab_size={train_ds.vocab_size}")

    text_model = TextModel(
        vocab_size=train_ds.vocab_size,
        num_classes=num_classes,
    )
    image_model = ImageModel(num_classes=num_classes)
    model = MultimodalModel(text_model, image_model, num_classes=num_classes)
    model = model.to(device)

    train_labels_np = train_df[args.label_col].astype(int).values
    if args.no_class_weights:
        criterion = nn.CrossEntropyLoss()
    else:
        cw = class_weights_tensor(train_labels_np, num_classes, device)
        criterion = nn.CrossEntropyLoss(weight=cw)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = StepLR(optimizer, step_size=args.lr_step_size, gamma=args.lr_gamma)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_path = args.output_dir / "best_multimodal.pt"

    early_stop: EarlyStoppingState | None = None
    if args.early_stopping_patience > 0:
        early_stop = EarlyStoppingState(
            patience=args.early_stopping_patience,
            min_delta=args.early_stopping_min_delta,
        )

    best_val_loss = float("inf")
    best_val_metrics: EvalMetrics | None = None
    epoch_saved = 0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        print(
            f"Epoch {epoch:03d}/{args.epochs}  "
            f"lr={scheduler.get_last_lr()[0]:.2e}  "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
            f"val_loss={val_metrics.loss:.4f}  val_acc={val_metrics.accuracy:.4f}  "
            f"val_precision_macro={val_metrics.precision_macro:.4f}  "
            f"val_recall_macro={val_metrics.recall_macro:.4f}  "
            f"val_f1_macro={val_metrics.f1_macro:.4f}"
        )

        min_d = args.early_stopping_min_delta
        if val_metrics.loss < best_val_loss - min_d:
            best_val_loss = val_metrics.loss
            best_val_metrics = val_metrics
            epoch_saved = epoch
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_loss": val_metrics.loss,
                "val_acc": val_metrics.accuracy,
                "val_precision_macro": val_metrics.precision_macro,
                "val_recall_macro": val_metrics.recall_macro,
                "val_f1_macro": val_metrics.f1_macro,
                "train_acc": train_acc,
                "train_loss": train_loss,
                "num_classes": num_classes,
                "vocab": train_ds.vocab,
                "max_seq_len": args.max_seq_len,
                "text_col": args.text_col,
                "image_col": args.image_col,
                "label_col": args.label_col,
            }
            torch.save(checkpoint, best_path)
            print(
                f"  saved best checkpoint (val_loss={val_metrics.loss:.4f}) -> {best_path.resolve()}"
            )

        if early_stop is not None and early_stop.step(val_metrics.loss):
            print(
                f"Early stopping at epoch {epoch} (no val loss improvement for "
                f"{early_stop.patience} epochs)."
            )
            break

    print(
        f"Done. Best val_loss={best_val_loss:.4f} at epoch {epoch_saved}"
        + (
            f"  |  val_acc={best_val_metrics.accuracy:.4f}  "
            f"val_precision_macro={best_val_metrics.precision_macro:.4f}  "
            f"val_recall_macro={best_val_metrics.recall_macro:.4f}  "
            f"val_f1_macro={best_val_metrics.f1_macro:.4f}"
            if best_val_metrics is not None
            else ""
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
