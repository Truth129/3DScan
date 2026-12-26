"""The box around the liver that OpenPVHV runs on, found as its pvhv_predict.py finds it.

Upstream has TotalSegmentator 2.18.0 resample the scan to 6 mm, mark the liver with its 6 mm model, put the
mask back on the scan's grid and grow the box around it by 20 mm. The resampling and the box arithmetic are
written out here and give the same voxels. The 6 mm model is a pinned one (scan3d/nnunet_models.py), so the
box depends only on the scan and on files a run records: a case's own liver segment can be edited, and never
enters. Both upstream projects are Apache-2.0.
"""

from __future__ import annotations

import nibabel as nib
from nibabel import orientations
import numpy as np
from scipy import ndimage as ndi

SPACING = 6.0  # mm; the finder's grid
RAS = orientations.axcodes2ornt("RAS")
# These two limits are this app's, not upstream's, which runs on any liver it finds. A term newborn's whole liver
# is larger than the first. The second is below nearly every healthy adult's, so a scan under it needs a look.
LEAST_ML = 100
SMALL_ML = 600
NOT_FOUND = (
    "No liver was found in this scan, so nothing was segmented. This does not mean the veins are absent. "
    "Check that the scan is a portal venous phase CT that shows the liver. A very fatty liver can also be missed."
)
TOO_SMALL = (
    "Only {volume:.0f} mL of liver was found, too little to be a whole liver, so nothing was segmented. This does not mean the veins are absent. "
    "Check that the scan is a portal venous phase CT that shows the whole liver. A very fatty liver can also be missed."
)
CUT = "The liver comes within 9 mm of the edge of the scan, so part of it may be missing, with its veins."
SMALL = (
    "The liver found is {volume:.0f} mL, smaller than nearly every healthy adult's. If this person's liver is larger, "
    "part of it was missed, and veins there are missing too."
)


class Unusable(RuntimeError):
    """No liver to crop to; the message is a sentence for the reader."""


def _zooms(affine):
    # As a NIfTI header holds them, in float32: they decide whole voxels of the 6 mm grid and of the margin.
    return nib.affines.voxel_sizes(affine).astype(np.float32).astype(np.float64)


def liver_mask(image, affine, network, value=5):
    """Where network, given the scan at 6 mm as nnU-Net reads it, answers value; on the image's own grid."""
    native = orientations.io_orientation(affine)
    ras = orientations.apply_orientation(np.asanyarray(image.dataobj), native)
    zoom = _zooms(affine)[np.argsort(native[:, 0])] / SPACING
    low = ndi.zoom(ras, zoom, output=np.float64, order=1, mode="nearest").astype(np.int32)
    labels = network(low.transpose(2, 1, 0)[np.newaxis].astype(np.float32), [SPACING] * 3)
    liver = (np.asarray(labels).transpose(2, 1, 0) == value).astype(np.uint8)
    full = ndi.zoom(liver, np.divide(ras.shape, low.shape), order=0, mode="nearest")
    return orientations.apply_orientation(full, orientations.ornt_transform(RAS, native)) > 0


def _limits(mask):
    """The first and last index of the mask along each axis."""
    for axis in range(3):
        found = np.flatnonzero(mask.any(axis=tuple(other for other in range(3) if other != axis)))
        yield int(found[0]), int(found[-1])


def box_around(mask, affine, margin):
    """Half-open bounds around the mask, grown by the whole voxels in margin mm and kept inside the scan."""
    grow = (margin / _zooms(affine)).astype(int)
    return tuple((max(0, first - int(more)), min(size, last + 1 + int(more))) for (first, last), more, size in zip(_limits(mask), grow, mask.shape))


def crop(image, affine, margin, network, value=5):
    """The box, the liver's volume in mL, and warnings for the reader. Raises Unusable without a plausible liver."""
    mask = liver_mask(image, affine, network, value)
    if not mask.any():
        raise Unusable(NOT_FOUND)
    volume = np.count_nonzero(mask) * abs(np.linalg.det(affine[:3, :3])) / 1000
    if volume < LEAST_ML:
        raise Unusable(TOO_SMALL.format(volume=volume))
    warnings = []
    # The finder can stop one of its voxels short of a face that cuts the liver, which leaves up to 9 mm.
    if any(min(first, size - 1 - last) * zoom < 1.5 * SPACING for (first, last), size, zoom in zip(_limits(mask), mask.shape, _zooms(affine))):
        warnings.append(CUT)
    if volume < SMALL_ML:
        warnings.append(SMALL.format(volume=volume))
    return box_around(mask, affine, margin), volume, warnings
