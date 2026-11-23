"""VoxTell text prompts: what the API needs to know, with no PyTorch, transformers or VoxTell import.

VoxTell v1.1 segments a structure described in words. Its phrase bank (14,194 phrases with
precomputed embeddings) needs no text encoder; other descriptions need the optional
Qwen3-Embedding-4B. The engine itself is scan3d/voxtell_engine.py, in the AI worker process.
Nothing here repeats a description in a message, because a typed one can hold patient details.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from importlib import metadata
import json
from pathlib import Path

from .nnunet_models import MODELS, install_hint, installed, model_dir


MODEL_ID = "voxtell"
ENCODER_ID = "qwen3_embedding_4b"
# The engine builds upstream's predictor by hand and reads its internals, so only this release.
PACKAGE_VERSION = "0.1.2"
LICENSE = "CC BY-NC-SA 4.0"
LABELS = "embeddings/voxtell_v1.1/labels.json"
UNKNOWN = "VoxTell does not know this description. Pick a suggested phrase, or install the optional text encoder for free text."


def voxtell_dir() -> Path:
    return model_dir(MODELS[MODEL_ID])


def encoder_dir() -> Path:
    return model_dir(MODELS[ENCODER_ID])


def _versions() -> dict:
    """Installed versions by package metadata, which imports neither package."""
    found = {}
    for name in ("voxtell", "transformers"):
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def status() -> dict:
    """Whether a description can run, from package metadata and file presence only.

    A run checks every file's hash in the worker before it loads anything.
    """
    versions = _versions()
    packages = all(versions.values())
    model = MODELS[MODEL_ID]
    model_available = installed(model)
    reason = None
    if not packages:
        reason = "VoxTell is not installed; install the voxtell and transformers packages on the workstation"
    elif versions["voxtell"] != PACKAGE_VERSION:
        reason = f"The description step requires VoxTell {PACKAGE_VERSION}"
    elif not model_available:
        reason = install_hint(model)
    return {
        "available": reason is None,
        "reason": reason,
        "installed": packages,
        "model_available": model_available,
        "free_text": installed(MODELS[ENCODER_ID]),
        "phrases": len(phrases()) if model_available else None,
        "license": LICENSE,
        "model_id": MODEL_ID,
        "version": model.version,
    }


@lru_cache(maxsize=4)
def _bank(path: str, size: int, mtime_ns: int) -> tuple[frozenset[str], tuple[str, ...]]:
    try:
        values = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return frozenset(), ()
    if not isinstance(values, list):
        return frozenset(), ()
    known = frozenset(value.lower() for value in values if isinstance(value, str))
    # The bank holds misspellings ("left kidny"). A phrase whose rarest word many phrases share
    # comes before one with a word few do, so the spelling meant comes first.
    holding = Counter(word for phrase in known for word in set(phrase.split()))

    def order(phrase):
        return -min((holding[word] for word in phrase.split()), default=0), len(phrase), phrase

    # A phrase with a double space can never be sent (descriptions are sent with single spaces),
    # so it is never suggested.
    offered = tuple(sorted((phrase for phrase in known if phrase == " ".join(phrase.split())), key=order))
    return known, offered


def _phrases() -> tuple[frozenset[str], tuple[str, ...]]:
    path = voxtell_dir() / LABELS
    try:
        stat = path.stat()
    except OSError:
        return frozenset(), ()
    return _bank(str(path), stat.st_size, stat.st_mtime_ns)


def phrases() -> frozenset[str]:
    """The bank's phrases in lower case, as upstream looks them up; empty when it is not installed."""
    return _phrases()[0]


def in_bank(text: str) -> bool:
    return text.lower() in phrases()


def suggest(query: str, limit: int = 20) -> list[str]:
    """Bank phrases for a typed fragment: phrases it starts first, then a word it starts, then any match.

    Within each group a phrase whose rarest word more phrases share comes first, then the shorter,
    then the alphabetical one.
    """
    fragment = " ".join(str(query).split()).lower()
    if not fragment or limit < 1:
        return []
    starts, words, inside = [], [], []
    for phrase in _phrases()[1]:
        if phrase.startswith(fragment):
            starts.append(phrase)
        elif f" {fragment}" in f" {phrase}":
            words.append(phrase)
        elif fragment in phrase:
            inside.append(phrase)
    return [*starts, *words, *inside][:limit]


def check(text: str) -> None:
    """Refuse a description VoxTell cannot run here, before any job, without repeating it."""
    state = status()
    if not state["available"]:
        raise ValueError(state["reason"])
    if not in_bank(text) and not state["free_text"]:
        raise ValueError(UNKNOWN)
