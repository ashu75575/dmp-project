"""Image loading and ImageNet normalization for CNN inputs."""

from __future__ import annotations

__all__ = ["load_image", "pil_image_to_tensor", "IMAGENET_MEAN", "IMAGENET_STD"]

from pathlib import Path
from typing import Optional

from PIL import Image, ImageFile, UnidentifiedImageError
from torch import Tensor
from torchvision.transforms import functional as TF

# Refuse huge decompression bombs unless explicitly enabled elsewhere
ImageFile.LOAD_TRUNCATED_IMAGES = False

_CNN_SIZE: tuple[int, int] = (224, 224)

# ImageNet statistics (RGB) — single source of truth for training / inference parity
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def load_image(image_path: str) -> Optional[Tensor]:
    """
    Load an image from disk and return a CHW float tensor (ImageNet-normalized).

    Parameters
    ----------
    image_path
        Path to an image file readable by Pillow.

    Returns
    -------
    torch.Tensor or None
        Tensor of shape ``(3, 224, 224)``, ``dtype`` ``float32``. Pixel values are
        scaled to ``[0, 1]``, then normalized with ImageNet mean/std (same as typical
        torchvision pretrained pipelines). Returns ``None`` if the path is missing,
        not a file, or the image cannot be decoded.

    Notes
    -----
    * Images are converted to RGB (including palette and grayscale, expanded to 3 channels).
    * Uses bilinear resampling. Callers never receive exceptions for bad paths or files.
    * Use :data:`IMAGENET_MEAN` and :data:`IMAGENET_STD` if you need the same normalization
      outside this module (e.g. custom augmentation).
    """
    if not isinstance(image_path, str):
        raise TypeError(f"load_image expects str path, got {type(image_path).__name__}")

    path = Path(image_path)
    if not path.is_file():
        return None

    try:
        with Image.open(path) as im:
            im.load()
            im = im.convert("RGB")
            im = im.resize(_CNN_SIZE, Image.Resampling.BILINEAR)
    except (OSError, UnidentifiedImageError, ValueError):
        return None

    x = TF.to_tensor(im)
    if x.ndim != 3 or x.shape[0] != 3:
        return None
    return TF.normalize(x, IMAGENET_MEAN, IMAGENET_STD)


def pil_image_to_tensor(image: Image.Image) -> Tensor:
    """
    Convert a PIL image to the same CHW tensor as :func:`load_image` (224×224, ImageNet-normalized).

    Use this for in-memory inference (e.g. Streamlit uploads) without writing a temp file.
    """
    im = image.convert("RGB").resize(_CNN_SIZE, Image.Resampling.BILINEAR)
    x = TF.to_tensor(im)
    return TF.normalize(x, IMAGENET_MEAN, IMAGENET_STD)
