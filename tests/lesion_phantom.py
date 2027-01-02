"""Synthetic torsos with known lesions, on any voxel grid. No patient data and no model output.

The truth is analytic: ellipsoids and planes in the patient's own frame, x to the patient's right. The
code under test only ever sees the voxelised masks, so it is checked against numbers it did not make.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GRIDS = ("ras", "lps", "mirrored", "permuted", "oblique", "oblique_mirrored", "sheared")
CHEST = ("lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right", "lung_upper_lobe_left", "lung_lower_lobe_left")
# A point well inside each place, in the patient's frame. Segment IV's is right of the midline.
CENTRES = {
    "liver_segment_2": (-18, 10, 34),
    "liver_segment_4": (24, 5, 20),
    "liver_segment_5": (70, 32, 2),
    "liver_segment_6": (75, -20, 2),
    "liver_segment_7": (75, -16, 42),
    "liver_segment_8": (70, 28, 42),
    "spleen": (-105, -25, 20),
    "kidney_left": (-62, -50, -75),
    "kidney_right": (62, -50, -75),
    "lung_upper_lobe_right": (80, 0, 60),
    "lung_middle_lobe_right": (80, 40, -10),
    "lung_lower_lobe_right": (80, -25, -30),
    "lung_upper_lobe_left": (-80, 5, 45),
    "lung_lower_lobe_left": (-80, -20, -30),
}


@dataclass
class Lesion:
    region: str
    diameter: float
    centre: tuple = None  # patient frame; the place's own point when none is given
    size: float = 0.0  # longest diameter on an acquired slice, once the grid is known
    volume_ml: float = 0.0
    centre_ras: np.ndarray = None

    def __post_init__(self):
        self.centre = np.asarray(CENTRES[self.region] if self.centre is None else self.centre, float)


@dataclass
class Torso:
    affine: np.ndarray
    shape: tuple
    organs: dict  # name: mask
    values: np.ndarray
    truth: np.ndarray  # each lesion's number from 1, 0 outside
    lesions: list


def _ellipsoid(p, centre, semi):
    return sum(((p[axis] - centre[axis]) / semi[axis]) ** 2 for axis in range(3)) < 1


def _anatomy(p, part, kidneys):
    x, y, z = p
    if part == "chest":
        right, left = _ellipsoid(p, (78, 0, 0), (55, 75, 100)), _ellipsoid(p, (-78, 0, 0), (50, 70, 95))
        middle, upper = (z <= 20) & (z > -45) & (y > 10), (z > 5) | ((y > 25) & (z > -45))
        organs = dict(zip(CHEST, (right & (z > 20), right & middle, right & (z <= 20) & ~middle, left & upper, left & ~upper)))
        levels, back = (("T5", 84), ("T6", 56), ("T7", 28), ("T8", 0), ("T9", -28), ("T10", -56), ("T11", -84)), 72
    else:
        liver, high, front = _ellipsoid(p, (45, 10, 20), (95, 65, 55)), z > 20, y > 5
        organs = {
            "liver": liver,
            "liver_segment_2": liver & (x < 0) & high,
            "liver_segment_3": liver & (x < 0) & ~high,
            "liver_segment_4": liver & (x >= 0) & (x < 35),
            "liver_segment_5": liver & (x >= 35) & front & ~high,
            "liver_segment_6": liver & (x >= 35) & ~front & ~high,
            "liver_segment_7": liver & (x >= 35) & ~front & high,
            "liver_segment_8": liver & (x >= 35) & front & high,
            "spleen": _ellipsoid(p, (-105, -25, 20), (28, 42, 45)),
            "kidney_left": _ellipsoid(p, (-62, kidneys[0], -75), (27, 27, 50)),
            "kidney_right": _ellipsoid(p, (62, kidneys[1], -75), (27, 27, 50)),
            "small_bowel": _ellipsoid(p, (-10, 30, -85), (22, 22, 22)),
        }
        levels, back = (("T11", 78), ("T12", 48), ("L1", 18), ("L2", -12), ("L3", -42), ("L4", -72), ("L5", -102)), 65
    spine = x**2 + (y + back) ** 2 < 18**2
    return organs | {f"vertebrae_{name}": spine & (np.abs(z - height) < 13) for name, height in levels}


def rotation(axis, degrees):
    axis, angle = np.asarray(axis, float) / np.linalg.norm(axis), np.radians(degrees)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def grid(kind, spacing, half, centre):
    """An affine and shape of the given kind that covers the torso."""
    directions = np.diag([-1.0, -1.0, 1.0]) if kind in {"lps", "oblique_mirrored"} else np.eye(3)
    if kind == "feet_first":
        directions = np.diag([-1.0, 1.0, -1.0])
    if kind in {"mirrored", "oblique_mirrored"}:
        directions = directions @ np.diag([-1.0, 1.0, 1.0])  # a left-handed grid
    if kind.startswith("oblique"):
        directions = rotation((1, 2, 0.5), 18) @ directions
    if kind == "sheared":
        directions[:, 2] = (0, np.tan(np.radians(15)), 1)
    basis = directions * np.asarray(spacing)
    if kind == "permuted":
        basis = basis[:, [2, 0, 1]]
    corners = np.array(np.meshgrid(*[(-h, h) for h in half])).reshape(3, -1)
    shape = tuple(int(n) for n in 2 * np.ceil(np.abs(np.linalg.solve(basis, corners)).max(axis=1)) + 1)
    affine = np.eye(4)
    affine[:3, :3] = basis
    affine[:3, 3] = np.asarray(centre) - basis @ ((np.array(shape) - 1) / 2)
    return affine, shape


def torso(lesions, part="abdomen", kind="ras", spacing=(2.0, 2.0, 2.5), offset=(35, -20, 150), roll=6, seed=4, half=None, kidneys=(-50, -50)):
    """The torso voxelised off-centre and slightly rolled in the scanner, as patients lie.

    `half` is half the scan's size when the usual one would cut a body rolled further. `kidneys` is how far
    forward the left and the right one lie, which differs in real bodies.
    """
    rng, offset, turn = np.random.default_rng(seed), np.asarray(offset, float), rotation((0, 0, 1), roll)
    affine, shape = grid(kind, spacing, half or ((150, 85, 112) if part == "chest" else (145, 90, 128)), offset)
    ijk = np.stack(np.meshgrid(*(np.arange(n) for n in shape), indexing="ij"))
    ras = np.tensordot(affine[:3, :3], ijk, 1) + affine[:3, 3][:, None, None, None]
    patient = np.tensordot(turn.T, ras - offset[:, None, None, None], 1)
    organs = _anatomy(patient, part, kidneys)
    base = -780.0 if part == "chest" else 105.0
    values = np.full(shape, 40.0, np.float32)
    for name, mask in organs.items():
        values[mask] = 350 if name.startswith("vertebrae") else base
    truth = np.zeros(shape, np.uint8)
    axis = int(np.argmax(np.abs(affine[2, :3]) / np.linalg.norm(affine[:3, :3], axis=0)))
    plane = turn.T @ np.linalg.qr(np.delete(affine[:3, :3], axis, axis=1))[0]
    for number, lesion in enumerate(lesions, 1):
        semi = lesion.diameter / 2 * np.array([1.0, *rng.uniform(0.7, 1.0, 2)])
        own = rotation(rng.normal(size=3), rng.uniform(0, 180))
        form = own @ np.diag(1 / semi**2) @ own.T
        d = patient - lesion.centre[:, None, None, None]
        truth[np.einsum("ij,iabc,jabc->abc", form, d, d) <= 1] = number
        values[truth == number] = 30.0 if part == "chest" else 60.0
        lesion.size = 2 / np.sqrt(np.linalg.eigvalsh(plane.T @ form @ plane)[0])
        lesion.volume_ml = 4 / 3 * np.pi * semi.prod() / 1000
        lesion.centre_ras = turn @ lesion.centre + offset
    values += 4 * rng.standard_normal(shape, dtype=np.float32)
    return Torso(affine, shape, organs, values, truth, lesions)
