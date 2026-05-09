"""
Text preprocessing for disaster-related tweets (URLs, mentions, hashtags, stopwords).
"""

from __future__ import annotations

__all__ = ["clean_text"]

import re
import threading
from functools import lru_cache
from typing import Final

# NLTK downloads are guarded for thread-safe lazy init (e.g. multi-worker dataloaders)
_nltk_lock = threading.Lock()

# Precompiled patterns (avoid recompilation per call)
_URL_RE: Final = re.compile(
    r"(?:https?://|www\.)\S+",
    re.IGNORECASE,
)
# Twitter-style mentions; allow unicode word chars after @
_MENTION_RE: Final = re.compile(r"@\w+", re.UNICODE)
# Hashtag: strip # but keep the word (e.g. #earthquake -> earthquake)
_HASHTAG_RE: Final = re.compile(r"#(\w+)", re.UNICODE)
# Punctuation and symbols not part of words; preserve intra-token apostrophe optional
_NONWORD_RE: Final = re.compile(r"[^\w\s']+", re.UNICODE)
# Collapse whitespace
_WS_RE: Final = re.compile(r"\s+")


def _ensure_nltk_resources() -> None:
    """Download punkt and stopwords if missing (idempotent)."""
    import nltk
    from nltk.tokenize import word_tokenize

    with _nltk_lock:
        try:
            from nltk.corpus import stopwords

            stopwords.words("english")
        except LookupError:
            nltk.download("stopwords", quiet=True)
        try:
            word_tokenize("sanity")
        except LookupError:
            for pkg in ("punkt_tab", "punkt"):
                nltk.download(pkg, quiet=True)
                try:
                    word_tokenize("sanity")
                    break
                except LookupError:
                    continue


@lru_cache(maxsize=1)
def _english_stopwords() -> frozenset[str]:
    _ensure_nltk_resources()
    from nltk.corpus import stopwords

    return frozenset(stopwords.words("english"))


def clean_text(text: str) -> str:
    """
    Normalize tweet text for modeling: lowercase, strip noise, tokenize, remove stopwords.

    Steps:
        - Lowercase
        - Remove URLs, @mentions, and #hashtag markers (word after # is kept)
        - Remove punctuation (keeps apostrophes inside words like ``it's``)
        - Tokenize with NLTK ``word_tokenize``
        - Drop English stopwords
        - Return a single space-separated string (empty string if nothing remains)

    Parameters
    ----------
    text
        Raw tweet text. Non-strings raise ``TypeError``. ``None`` is not accepted.

    Returns
    -------
    str
        Space-joined tokens after cleaning.

    Notes
    -----
    * Empty or whitespace-only input returns ``""``.
    * Very short tokens that consist only of punctuation are dropped.
    """
    if not isinstance(text, str):
        raise TypeError(f"clean_text expects str, got {type(text).__name__}")

    if not text or not text.strip():
        return ""

    _ensure_nltk_resources()
    from nltk.tokenize import word_tokenize

    s = text.lower()
    s = _URL_RE.sub(" ", s)
    s = _MENTION_RE.sub(" ", s)
    s = _HASHTAG_RE.sub(r"\1", s)
    s = _NONWORD_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()

    if not s:
        return ""

    stops = _english_stopwords()
    tokens = word_tokenize(s)
    out: list[str] = []
    for tok in tokens:
        t = tok.strip().lower()
        if not t:
            continue
        # word_tokenize may leave edge punctuation on rare cases
        t = t.strip("'")
        if not t or not any(ch.isalnum() for ch in t):
            continue
        if t in stops:
            continue
        out.append(t)

    return " ".join(out)
