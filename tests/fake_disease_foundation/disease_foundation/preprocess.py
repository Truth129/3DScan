"""A millimetre grid in the scan's own directions, by SimpleITK."""

import math

import numpy as np
import SimpleITK as sitk

PAD = 3


def _rai(image):
    return sitk.DICOMOrient(image, "RAI")


def _resample(image, spacing, interpolator):
    size = [math.ceil(count * old / new) for count, old, new in zip(image.GetSize(), image.GetSpacing(), spacing)]
    return sitk.Resample(image, size, sitk.Transform(), interpolator, image.GetOrigin(), spacing, image.GetDirection(), 0.0, image.GetPixelID())


def load_ct(path, mask_paths):
    def grid(name):
        return sitk.GetArrayFromImage(_resample(_rai(sitk.ReadImage(name)), (1.0, 1.0, 1.0), sitk.sitkNearestNeighbor))

    return grid(path).astype(np.float32), {name: grid(mask) > 0 for name, mask in mask_paths.items()}, {}


def normalize(hu, masks, box):
    cut = tuple(slice(box[2 * axis], box[2 * axis + 1]) for axis in range(3))
    return np.pad(hu[cut], PAD), {name: np.pad(mask[cut], PAD) for name, mask in masks.items()}, [(PAD, PAD)] * 3
