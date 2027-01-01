"""Crops that keep every second voxel of a large organ. `case` moves them, as a case name does upstream."""

import numpy as np

SIDE = 110


def leaves(organ):
    return [f"{organ}_left", f"{organ}_right"] if organ == "kidney" else [organ]


def organ_crops(case, image, masks, organs):
    crops, issues = [], []
    for organ in organs:
        for leaf in leaves(organ):
            if not masks.get(leaf, np.zeros(1)).any():
                issues.append({"organ": organ, "leaf": leaf, "error": "empty"})
                continue
            where = np.argwhere(masks[leaf])
            low, extent = where.min(axis=0), np.ptp(where, axis=0) + 1
            step = int(np.ceil(extent.max() / (SIDE - 10)))
            start = low - len(case) % 5
            picked = [start[axis] + step * np.arange(SIDE) for axis in range(3)]
            inside = np.ix_(*[(p >= 0) & (p < n) for p, n in zip(picked, image.shape)])
            source = np.ix_(*[p[(p >= 0) & (p < n)] for p, n in zip(picked, image.shape)])
            crop = {"organ": organ, "leaf": leaf, "spacing": [float(step)] * 3}
            for name, values in (("image", image), ("organ_mask", masks[leaf])):
                crop[name] = np.zeros((SIDE,) * 3, values.dtype)
                crop[name][inside] = values[source]
            crops.append(crop)
    return crops, issues
