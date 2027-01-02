"""A model's own score for each connected piece of its mask, and which piece may still have it.

A run saves each score under its piece's fingerprint. Reading one takes the fingerprint of the piece as it
is now, so a score can only return to the same voxels at the same place: an edited piece has none, its
untouched neighbours keep theirs, and a damaged or swapped mask file cannot borrow one.

A score ranks candidates. It is not a probability that one is a lesion, and nothing is left out for a low one.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import threading

import numpy as np

from . import imaging, nnunet_models
from .errors import NotFound
from .fileio import hash_file
from .lesion_candidates import locate, slice_axis, split

NOT_RECORDED = "not_recorded"  # the run is from before scores were kept
EDITED = "edited"  # the piece was changed or added after the run
NOTICE = "Research use only. Not for diagnostic use. A model score ranks candidates and is not a probability."
_MEASURING = threading.Lock()
_MEASURED = OrderedDict()  # the last masks listed, without their voxels


def fingerprint(mark):
    """One piece's voxels and their place on the scan's grid.

    Saved in revisions, so another way to compute it would lose every score saved before.
    """
    place = np.array([*mark.low, *mark.mask.shape], dtype="<i8")
    return hashlib.sha256(place.tobytes() + np.packbits(mark.mask).tobytes()).hexdigest()


def saved(model, run_id, recorded):
    """A run's scores as its segment carries them from revision to revision, with whose they are."""
    pieces = {piece["fingerprint"]: piece["score"] for piece in recorded["pieces"]}
    return {"model": model.name, "model_version": model.version, "run_id": run_id, "pieces": pieces}


def identity(tasks):
    """What the scores add to the key a run is kept under: how they are made. Nothing for a model without any.

    So a run from before scores is not found again by a request that should give them, and every other model's is.
    """
    if not any(nnunet_models.scorer(task) for task in tasks):
        return {}
    return {"candidate_scores_sha256": hash_file(Path(__file__).with_name("panther.py"))}


def attach(structures, folder, manifest):
    """Give each segment of a scored model's new run its scores. Later edits keep them whole, and a piece finds its own or none."""
    for structure in structures:
        if model := nnunet_models.scorer(structure["task"]):
            report = json.loads((folder / manifest["run_id"] / f"{structure['task']}-report.json").read_text())
            if not (recorded := report.get("candidate_scores")):
                raise RuntimeError(f"{model} did not save its candidates' scores; verify the worker version")
            structure["candidate_scores"] = saved(nnunet_models.MODELS[structure["task"]], manifest["run_id"], recorded)


def score(structure, mark):
    """What one piece of a scored model's segment shows: its score, or None with the reason's fixed code."""
    return _score(structure, fingerprint(mark))


def _score(structure, name):
    recorded = structure.get("candidate_scores")
    if recorded is None:
        return {"score": None, "score_missing": NOT_RECORDED}
    value = recorded["pieces"].get(name)
    return {"score": value, "score_missing": EDITED if value is None else None}


def listed(service, case_id, revision_id, structure_id):
    """Every candidate of one segment as this revision holds it, numbered in the mask's own voxel order."""
    revision = service.store.revision(case_id, revision_id)
    structure = next((entry for entry in revision["structures"] if entry["id"] == structure_id), None)
    if structure is None:
        raise NotFound("Segment not found")
    if (model := nnunet_models.scorer(structure.get("task"))) is None:
        raise ValueError("No model scores the candidates of this segment")
    slice_count, small, pieces = _pieces(Path(revision["ct_file"]), Path(structure["mask_file"]))
    return {
        "case_id": case_id,
        "revision_id": revision_id,
        "structure_id": structure_id,
        "reference_image_id": service.store.resolve_reference(revision)["id"],
        "scored_by": model,
        "model_version": (structure.get("candidate_scores") or {}).get("model_version"),
        "slice_count": slice_count,
        "small": small,
        "candidates": [{"number": number, **_score(structure, name), **measured} for number, (name, measured) in enumerate(pieces, 1)],
        "notice": NOTICE,
    }


def _pieces(ct, path):
    """The scan's slices, the pieces too small to list, and each other piece's fingerprint and measurements.

    Splitting holds an array several times the scan's size, so one at a time however many ask. A mask file
    is measured again when it changes.
    """
    with _MEASURING:
        stat = path.stat()
        key = (str(ct), str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if key not in _MEASURED:
            image, affine = imaging._image(ct)
            marks, small = split("", imaging._binary(path, image, affine)[0])
            _MEASURED[key] = image.shape[slice_axis(affine)], small, [(fingerprint(mark), _measured(mark, affine)) for mark in marks]
            while len(_MEASURED) > 16:
                _MEASURED.popitem(last=False)
        _MEASURED.move_to_end(key)
        return _MEASURED[key]


def _measured(mark, affine):
    """A piece's size and place, rounded as a lesion search rounds them."""
    found = locate(mark, affine)
    return {
        "slice_mm": round(found["slice_mm"], 1),
        "longest_mm": round(found["longest_mm"], 1),
        "volume_ml": round(found["volume_ml"], 3),
        "voxel_count": found["voxels"],
        "slice": found["slice"],
        "slices": list(found["slices"]),
        "centroid_ras": _point(found["centroid_ras"]),
        "point_ras": _point(found["point_ras"]),
        "point_slice": found["point_slice"],
        "bounds_ras": [_point(corner) for corner in found["bounds_ras"]],
    }


def _point(ras):
    return [round(float(value), 3) for value in ras]
