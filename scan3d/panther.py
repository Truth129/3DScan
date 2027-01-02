"""PANTHER's own score for each candidate, and what its shape filter says of a mask. Nothing acts on either.

The score is the mean lesion softmax over a connected piece. Upstream can delete the pieces that score
0.65 or less, and leaves that off. Here every piece stays, whatever it scored.

For the shape filter, upstream describes a mask by five numbers and measures how far they lie from those
of its masks on healthy scans. When they lie close it deletes the whole mask, which would also delete a
small tumour: one round 11 mm lesion lies well inside its limit. Here every candidate stays.

Adapted from docker/predict.py and docker/maha_gate.json of PANTHER, Apache License 2.0
(github.com/Jehb4ik/PANTHER-FLARE2026, commit 9c9d295).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .candidate_scores import fingerprint
from .lesion_candidates import split

# Upstream's CC_CONF_TAU, recorded beside the scores.
SCORE_LIMIT = 0.65
# Upstream's MAHA_GATE_TAU, on the squared distance.
LIMIT = 7.0
# A piece counts towards the number of pieces from this many voxels.
_PIECE = 27
# Of log(1 + x) for the mask's volume in mL, its pieces, its largest piece in mL, that piece's share of
# the mask, and the share of its voxels on its surface.
_MEAN = (0.5665873926889845, 0.8009794549451554, 0.5118572959344265, 0.6077889298924085, 0.4580978573150787)
_INVERSE_COVARIANCE = (
    (129.80493373457048, -4.774970815665074, -128.64607922852588, 67.79124061635459, 27.695673352274337),
    (-4.774970815665075, 10.22551415459782, 5.097068411559935, 15.011005984707984, 16.213880446895303),
    (-128.64607922852588, 5.097068411559932, 132.71622894834985, -68.36148581496107, -10.829403599890611),
    (67.79124061635457, 15.011005984707985, -68.36148581496106, 142.4799984629748, 45.27458980405993),
    (27.69567335227433, 16.213880446895303, -10.829403599890602, 45.27458980405991, 118.32803584774976),
)


def candidate_scores(mask, probability):
    """Each piece's mean lesion softmax under its fingerprint, both volumes on the scan's own grid.

    `split` is also what later reads a saved mask, so the pieces scored are the pieces shown. Those too
    small for it are only counted.
    """
    marks, small = split("", mask)
    pieces = []
    for mark in marks:
        values = probability[tuple(slice(low, high) for low, high in zip(mark.low, mark.high))][mark.mask]
        pieces.append({"fingerprint": fingerprint(mark), "voxels": len(values), "score": float(values.mean(dtype=np.float64))})
    return {"upstream_limit": SCORE_LIMIT, "small": small, "pieces": pieces}


def healthy_distance(mask, spacing):
    """Upstream's squared distance from the healthy scans' masks, or None for an empty mask.

    The voxel order does not matter. Volume is the product of the spacings, as upstream takes it,
    which on a sheared grid is not the voxel's true volume.
    """
    boxes = ndi.find_objects(np.asarray(mask, dtype=np.uint8))
    if not boxes:
        return None
    # One voxel wider, because a surface voxel is known by its neighbour. A voxel at the scan's own edge has none there.
    mask = np.asarray(mask, dtype=bool)[tuple(slice(max(part.start - 1, 0), part.stop + 1) for part in boxes[0])]
    sizes = np.bincount(ndi.label(mask)[0].ravel())[1:]
    total, largest = int(sizes.sum()), int(sizes.max())
    surface = np.zeros_like(mask)
    for axis in range(3):
        values, edge = np.moveaxis(mask, axis, 0), np.moveaxis(surface, axis, 0)
        change = values[1:] != values[:-1]
        edge[1:] |= change
        edge[:-1] |= change
    voxel = float(np.prod(np.asarray(spacing, dtype=np.float64))) / 1000
    features = (total * voxel, np.count_nonzero(sizes >= _PIECE), largest * voxel, largest / total, np.count_nonzero(surface & mask) / total)
    offset = np.log1p(np.array(features, dtype=np.float64)) - _MEAN
    return float(offset @ np.array(_INVERSE_COVARIANCE) @ offset)


def shape_filter(mask, spacing):
    distance = healthy_distance(mask, spacing)
    return {"distance": distance, "limit": LIMIT, "upstream_would_delete": distance is not None and distance <= LIMIT}
