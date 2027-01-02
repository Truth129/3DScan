"""The record of a finished segmentation run, and whether the run's files are still what it saved.

A run is kept so that the same request need not run the model again. Its record, `complete.json`, seals
itself and the SHA-256 of each mask under its structure's ID. So a file that was swapped or damaged, or a
score that stands under another piece, is found before a revision saves it under the right name. A run from
before seals has only its manifest to be compared with.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .fileio import atomic_text, hash_file

NAME = "complete.json"
_FILES = ("mask_file", "probability_file")
# What a revision reads of each segment. A record without one of them is no use, so its model runs again.
_FIELDS = ("id", "name", "task", "group", "color", "mask_file")


def _seal(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def _hashes(structure):
    return {key: hash_file(Path(structure[key])) for key in _FILES if key in structure}


def write(folder, structures, manifest):
    record = {
        "structures": structures,
        "model_fingerprint": manifest["model_fingerprint"],
        "manifest": manifest,
        "files": {structure["id"]: _hashes(structure) for structure in structures},
    }
    record = json.loads(json.dumps(record))  # As reading gives it back, so that both have the same seal.
    atomic_text(folder / NAME, json.dumps({**record, "sha256": _seal(record)}))


def read(folder):
    """The folder's record, or a ValueError when it is not what its run saved. `unchanged` checks its files.

    A record from before seals has neither `files` nor `sha256`, and only the run's own manifest to be
    compared with. Seals came with scores, so a record with scores and no seal was changed.
    """
    try:
        record = json.loads((folder / NAME).read_text())
        seal = record.pop("sha256", None)
        sealed = "files" in record or any("candidate_scores" in structure for structure in record["structures"])
        own = record["manifest"] == json.loads((folder / "inference.json").read_text())
        whole = all(field in structure for structure in record["structures"] for field in _FIELDS)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError("The saved run's record cannot be read") from exc
    if not own or not whole or (sealed or seal is not None) and seal != _seal(record):
        raise ValueError("The saved run's record was changed after the run")
    return record


def belongs(record, folder, input_sha256):
    """Whether a record is of a run on this very scan, with its files in the run's own folder under `folder`."""
    run = (folder / record["manifest"]["run_id"]).resolve()
    files = [Path(structure[key]) for structure in record["structures"] for key in _FILES if key in structure]
    return record["manifest"]["input_sha256"] == input_sha256 and all(path.resolve().is_relative_to(run) for path in files)


def sealed_of_run(folder, run_id):
    """The sealed record of this one run. None where it is gone, was changed, is from before seals or is a later run's."""
    try:
        record = read(folder)
    except ValueError:
        return None
    return record if "files" in record and record["manifest"].get("run_id") == run_id else None


def unchanged(record, structure):
    """Whether a structure's files are the ones its run saved. Of a run from before seals, only whether they are there."""
    try:
        if "files" in record:
            saved = record["files"].get(structure["id"], {})
            return all(saved.get(key) == found for key, found in _hashes(structure).items())
        return all(Path(structure[key]).is_file() for key in _FILES if key in structure)
    except OSError:
        return False
