"""
Streamlit UI for multimodal disaster classification inference.

Run from the project root (with packages on PYTHONPATH)::

    pip install -e .
    streamlit run streamlit_app.py
"""

from __future__ import annotations

from pathlib import Path

import joblib
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image

from dataset.multimodal_dataset import PAD_TOKEN, UNK_TOKEN
from models.image_model import ImageModel
from models.multimodal_model import MultimodalModel
from models.text_model import TextModel
from preprocessing.image_preprocessing import pil_image_to_tensor
from preprocessing.text_preprocessing import clean_text

# Matches sklearn LabelEncoder.fit(sorted(TARGET_CLASSES)) used in the data pipeline
CLASS_NAMES = [
    "affected_individuals",
    "infrastructure_and_utility_damage",
    "injured_or_dead_people",
    "not_humanitarian",
    "rescue_volunteering_or_donation_effort",
]


def _project_root() -> Path:
    return Path(__file__).resolve().parent


def encode_text_ids(cleaned: str, vocab: dict[str, int], max_seq_len: int) -> torch.Tensor:
    """Match :class:`dataset.multimodal_dataset.MultimodalDataset` padding rules."""
    if not cleaned or not cleaned.strip():
        tokens: list[str] = []
    else:
        tokens = cleaned.split()
    pad_idx = vocab[PAD_TOKEN]
    unk_idx = vocab[UNK_TOKEN]
    ids = [vocab.get(t, unk_idx) for t in tokens]
    ids = ids[:max_seq_len]
    ids.extend([pad_idx] * (max_seq_len - len(ids)))
    return torch.tensor(ids, dtype=torch.long).unsqueeze(0)


@st.cache_resource
def load_bundle(checkpoint_path: str, encoder_path: str | None, device_str: str):
    """Load checkpoint, rebuild model, optional label encoder."""
    device = torch.device(device_str)
    try:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(checkpoint_path, map_location=device)
    vocab = ckpt["vocab"]
    num_classes = int(ckpt["num_classes"])
    max_seq_len = int(ckpt["max_seq_len"])

    text_model = TextModel(vocab_size=len(vocab), num_classes=num_classes)
    image_model = ImageModel(num_classes=num_classes)
    model = MultimodalModel(text_model, image_model, num_classes=num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    le = None
    if encoder_path:
        p = Path(encoder_path)
        if p.is_file():
            le = joblib.load(p)

    return model, vocab, max_seq_len, num_classes, le, device


def resolve_class_name(pred_idx: int, le, num_classes: int) -> str:
    if le is not None:
        try:
            return str(le.inverse_transform([pred_idx])[0])
        except Exception:
            pass
    if 0 <= pred_idx < len(CLASS_NAMES) and num_classes == len(CLASS_NAMES):
        return CLASS_NAMES[pred_idx]
    return f"class_{pred_idx}"


def main() -> None:
    st.set_page_config(page_title="Disaster multimodal classifier", layout="centered")
    st.title("Disaster multimodal classifier")
    st.caption("Enter tweet text and an image to get a humanitarian category prediction.")

    root = _project_root()
    default_ckpt = root / "checkpoints" / "best_multimodal.pt"
    default_enc = root / "crisis_mmd_label_encoder.joblib"

    with st.sidebar:
        st.header("Model")
        ckpt_path = st.text_input(
            "Checkpoint path",
            value=str(default_ckpt),
            help="Path to ``best_multimodal.pt`` from training.",
        )
        enc_path = st.text_input(
            "Label encoder (optional)",
            value=str(default_enc) if default_enc.is_file() else "",
            help="``crisis_mmd_label_encoder.joblib`` for readable labels.",
        )
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
        st.caption(f"Device: **{device_str}**")

    if not Path(ckpt_path).is_file():
        st.error(f"Checkpoint not found: `{ckpt_path}`")
        st.stop()

    try:
        model, vocab, max_seq_len, num_classes, le, device = load_bundle(
            ckpt_path,
            enc_path if enc_path.strip() else None,
            device_str,
        )
    except Exception as e:
        st.exception(e)
        st.stop()

    text_in = st.text_area("Tweet text", height=120, placeholder="Paste tweet text here…")
    img_file = st.file_uploader("Image", type=["jpg", "jpeg", "png", "webp", "bmp"])

    if st.button("Predict", type="primary"):
        if not text_in.strip():
            st.warning("Please enter some text.")
            st.stop()
        if img_file is None:
            st.warning("Please upload an image.")
            st.stop()

        cleaned = clean_text(text_in)
        text_ids = encode_text_ids(cleaned, vocab, max_seq_len).to(device)

        pil = Image.open(img_file)
        img_t = pil_image_to_tensor(pil).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(text_ids, img_t)
            probs = F.softmax(logits, dim=-1)
            conf, pred = probs.max(dim=-1)
            pred_i = int(pred.item())
            conf_f = float(conf.item())

        name = resolve_class_name(pred_i, le, num_classes)

        st.success("**Prediction**")
        st.metric("Class", name)
        st.metric("Confidence", f"{conf_f * 100:.2f}%")

        if num_classes <= 20:
            with st.expander("All class probabilities"):
                p = probs.squeeze(0).cpu().numpy()
                rows = [
                    {
                        "Class": resolve_class_name(i, le, num_classes),
                        "Probability": f"{float(p[i]) * 100:.2f}%",
                    }
                    for i in range(num_classes)
                ]
                st.dataframe(rows, hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
