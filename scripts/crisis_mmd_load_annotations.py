from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Columns read from each TSV (memory: only these columns are loaded)
TSV_COLUMNS: tuple[str, ...] = ("tweet_text", "image_path", "text_human")

# Columns after merge, null handling, class filter, and image validation (before encoding)
PIPELINE_COLUMNS: tuple[str, ...] = (
    "tweet_text",
    "image_path_rel",
    "image_path",
    "text_human_raw",
    "text_human_normalized",
    "annotation_source",
)

EXPORT_COLUMNS: tuple[str, ...] = PIPELINE_COLUMNS + ("label_encoded",)

TARGET_CLASSES_NORMALIZED: frozenset[str] = frozenset(
    {
        "affected_individuals",
        "infrastructure_and_utility_damage",
        "injured_or_dead_people",
        "rescue_volunteering_or_donation_effort",
        "not_humanitarian",
    }
)


def normalize_humanitarian_label(raw: str) -> str:
    s = raw.strip().lower()
    s = re.sub(r",\s*", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.replace(" ", "_")


def discover_annotation_tsvs(annotations_dir: Path) -> list[Path]:
    d = Path(annotations_dir)
    if not d.is_dir():
        raise NotADirectoryError(f"Annotations directory not found: {d.resolve()}")
    paths = sorted(p for p in d.glob("*.tsv") if not p.name.startswith("._"))
    if not paths:
        raise ValueError(f"No .tsv files found in {d.resolve()}")
    return paths


def load_single_annotation_tsv(tsv_path: Path) -> pd.DataFrame:
    """Load one TSV with only required columns; enforce column order."""
    path = Path(tsv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Annotation file not found: {path.resolve()}")

    df = pd.read_csv(
        path,
        sep="\t",
        usecols=list(TSV_COLUMNS),
        dtype=str,
        na_filter=True,
        encoding="utf-8",
        encoding_errors="replace",
    )
    df = df.loc[:, list(TSV_COLUMNS)]
    df = df.rename(
        columns={
            "image_path": "image_path_rel",
            "text_human": "text_human_raw",
        }
    )
    df["annotation_source"] = path.stem
    return df


def load_all_annotations(annotations_dir: Path) -> pd.DataFrame:
    """Load every ``*.tsv`` in the directory and concatenate into one frame."""
    paths = discover_annotation_tsvs(annotations_dir)
    frames: list[pd.DataFrame] = []
    for p in paths:
        frames.append(load_single_annotation_tsv(p))
    return pd.concat(frames, ignore_index=True, sort=False)


def drop_null_like_rows(
    df: pd.DataFrame,
    columns: tuple[str, ...],
) -> pd.DataFrame:
    """Remove rows with NA/NaN, blank strings, or literal ``nan`` text."""
    out = df.dropna(subset=list(columns))
    mask = pd.Series(True, index=out.index)
    for col in columns:
        s = out[col].astype(str).str.strip()
        mask &= s.ne("") & s.str.lower().ne("nan")
    return out.loc[mask]


def add_normalized_label_column(df: pd.DataFrame) -> pd.DataFrame:
    """Append ``text_human_normalized`` from ``text_human_raw``."""
    out = df.copy()
    out["text_human_normalized"] = out["text_human_raw"].map(normalize_humanitarian_label)
    return out


def filter_by_normalized_classes(
    df: pd.DataFrame,
    allowed: frozenset[str],
) -> pd.DataFrame:
    """Keep rows whose normalized label is in ``allowed``."""
    col = df["text_human_normalized"]
    return df.loc[col.isin(allowed)]


def resolve_and_validate_images(
    df: pd.DataFrame,
    image_root: Path,
) -> pd.DataFrame:
    root = Path(image_root).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Image root directory not found: {root}")

    out = df.copy()
    rel = out["image_path_rel"].astype(str).str.strip()

    def to_abs(r: str) -> str:
        return str((root / Path(r)).resolve())

    abs_paths = rel.map(to_abs)
    exists_mask = abs_paths.map(lambda p: Path(p).is_file())
    out = out.loc[exists_mask].copy()
    out["image_path"] = abs_paths.loc[out.index]
    return out


def make_label_encoder(allowed_classes: frozenset[str]) -> LabelEncoder:
    """
    Build a :class:`~sklearn.preprocessing.LabelEncoder` with a fixed, reproducible order.

    Classes are sorted alphabetically so the same ``allowed_classes`` always yields
    the same integer mapping across runs.
    """
    le = LabelEncoder()
    le.fit(sorted(allowed_classes))
    return le


def apply_label_encoding(df: pd.DataFrame, encoder: LabelEncoder) -> pd.DataFrame:
    """Add ``label_encoded`` from ``text_human_normalized`` using a fitted encoder."""
    out = df.copy()
    out["label_encoded"] = encoder.transform(out["text_human_normalized"])
    return out


def save_processed_dataframe(df: pd.DataFrame, csv_path: Path) -> None:
    """Write ``df`` to CSV (UTF-8)."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")


def save_label_encoder(encoder: LabelEncoder, path: Path) -> None:
    """Persist a fitted :class:`~sklearn.preprocessing.LabelEncoder` with joblib."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(encoder, out)


def class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Counts and percentages for ``text_human_normalized`` (by count descending)."""
    col = "text_human_normalized"
    if len(df) == 0:
        return pd.DataFrame(columns=[col, "count", "percent"])
    counts = df[col].value_counts()
    pct = counts / len(df) * 100.0
    return (
        pd.DataFrame({"count": counts, "percent": pct.round(2)})
        .sort_values("count", ascending=False)
        .reset_index(names=col)
    )


def run_pipeline(
    annotations_dir: Path,
    image_root: Path,
    allowed_classes: frozenset[str],
) -> pd.DataFrame:
    """
    Merge all annotation TSVs, then clean, normalize labels, filter classes, validate images.
    """
    df = load_all_annotations(annotations_dir)
    df = drop_null_like_rows(df, ("tweet_text", "image_path_rel", "text_human_raw"))
    df = add_normalized_label_column(df)
    df = filter_by_normalized_classes(df, allowed_classes)
    df = resolve_and_validate_images(df, image_root)
    return df.loc[:, list(PIPELINE_COLUMNS)]


def run_pipeline_with_encoding(
    annotations_dir: Path,
    image_root: Path,
    allowed_classes: frozenset[str],
) -> tuple[pd.DataFrame, LabelEncoder]:
    """
    Run the cleaning pipeline, then fit and apply :class:`~sklearn.preprocessing.LabelEncoder`.

    Returns the dataframe with ``label_encoded`` and the fitted encoder (for saving or inference).
    """
    df = run_pipeline(annotations_dir, image_root, allowed_classes)
    encoder = make_label_encoder(allowed_classes)
    df = apply_label_encoding(df, encoder)
    return df.loc[:, list(EXPORT_COLUMNS)], encoder


def print_report(df: pd.DataFrame, head_n: int = 5) -> None:
    """Print row count, sample rows, and class distribution."""
    print(f"Rows: {len(df)}")
    print()
    print(f"First {head_n} rows:")
    print(df.head(head_n).to_string(index=False))
    print()
    print("Class distribution (text_human_normalized):")
    print(class_distribution(df).to_string(index=False))
    if "label_encoded" in df.columns:
        print()
        print("Label encoder mapping (class -> code):")
        le_cols = df[["text_human_normalized", "label_encoded"]].drop_duplicates().sort_values(
            "label_encoded"
        )
        print(le_cols.to_string(index=False))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    # Project root: parent of ``scripts/``
    repo_root = Path(__file__).resolve().parents[1]
    default_annotations = repo_root / "CrisisMMD_v2.0" / "annotations"
    default_image_root = repo_root / "CrisisMMD_v2.0"
    default_csv = repo_root / "processed_crisis_mmd.csv"
    default_encoder = repo_root / "crisis_mmd_label_encoder.joblib"

    p = argparse.ArgumentParser(
        description=(
            "Load all CrisisMMD annotation TSVs in a directory, merge, filter classes, "
            "encode labels, validate images, and export CSV + label encoder."
        )
    )
    p.add_argument(
        "--annotations-dir",
        type=Path,
        default=default_annotations if default_annotations.is_dir() else None,
        help="Directory containing *_final_data.tsv files (default: CrisisMMD_v2.0/annotations)",
    )
    p.add_argument(
        "--image-root",
        type=Path,
        default=default_image_root if default_image_root.is_dir() else None,
        help=(
            "Dataset root containing data_image/ (relative image_path is joined to this; "
            "default: CrisisMMD_v2.0)"
        ),
    )
    p.add_argument(
        "--output-csv",
        type=Path,
        default=default_csv,
        help=f"Path to write processed CSV (default: {default_csv.name})",
    )
    p.add_argument(
        "--output-encoder",
        type=Path,
        default=default_encoder,
        help=f"Path to save fitted LabelEncoder via joblib (default: {default_encoder.name})",
    )
    p.add_argument(
        "--head",
        type=int,
        default=5,
        metavar="N",
        help="Number of leading rows to print (default: 5)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.annotations_dir is None:
        print("error: specify --annotations-dir", file=sys.stderr)
        return 1
    if args.image_root is None:
        print("error: specify --image-root", file=sys.stderr)
        return 1

    df, encoder = run_pipeline_with_encoding(
        args.annotations_dir,
        args.image_root,
        TARGET_CLASSES_NORMALIZED,
    )
    save_processed_dataframe(df, args.output_csv)
    save_label_encoder(encoder, args.output_encoder)

    print(f"Wrote {len(df)} rows to {args.output_csv.resolve()}")
    print(f"Saved label encoder to {args.output_encoder.resolve()}")
    print()
    print_report(df, head_n=args.head)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
