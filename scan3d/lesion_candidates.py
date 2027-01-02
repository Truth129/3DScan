"""Candidate lesions from several sources' masks: split, merged, measured and placed.

Everything is in patient RAS millimetres through the full affine: x grows to the patient's right.
Array axes never decide a side or a distance, so an oblique, reflected or sheared grid gives the same
answer. Arrays are cropped to each mark, because a whole scan's float workspace per candidate is not
affordable.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import re

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull, QhullError, cKDTree
from scipy.spatial.distance import pdist, squareform

CUBE = np.ones((3, 3, 3), bool)
SMALLEST = 3  # voxels; a smaller mark has no measurable diameter, so it is counted and not listed
SAME_LESION = 0.5  # share of the smaller mark, or overlap over union, that makes two sources' marks one lesion
MIDLINE_MM = 10.0  # closer to the spine's own midline than this has no side
SHELL_MM = 3.0  # an organ mask can leave the lesion out, so the ring this wide around it counts too
RING_MM = (3.0, 8.0)  # surroundings a lesion's density is compared with
SPINE_REACH_MM = 40.0  # a vertebra this far above or below still gives the midline
ROLL_ERROR = 15.0  # degrees by which a pair of organs can miss the body's own left to right
AGREED_ERROR = 10.0  # the same where two or three pairs agree, which in public CTs miss by more as rarely as one by 15
FLAT_ROLL = 7.5  # a roll up to this, where pairs agree on it, is taken for a body that lies flat
ROLL_PAIRS = 3  # the pairs nearest a lesion's level that tell the roll there, because a body can twist
NECK = 0.06  # how deep the neck between two parts must be, as a share of the mask's depth
COARSEN = 100_000  # voxels above which a mark's neck is looked for on every second voxel
IN_PLACE = 0.5  # share of a candidate in a place that puts it there
_PAIRED = re.compile(r"(?:lung|kidney|adrenal_gland|hip|femur|humerus|scapula|clavicula|gluteus|autochthon|iliopsoas|rib)(?:_\w+)?_(left|right)(?:_\d+)?")
# Pairs whose two sides lie level when the body does. Not the lungs, which differ in shape and can collapse, nor
# the adrenals, of which one lies further forward, nor the arms, which move.
_LEVEL_PAIR = re.compile(r"(kidney|hip|femur|scapula|clavicula|rib)_left(_\d{1,2})?")
# What lies in front of the spine in every body, whatever a model calls left and right.
_IN_FRONT = frozenset(("liver", "stomach", "pancreas", "duodenum", "small_bowel", "colon", "esophagus", "heart", "trachea", "thyroid_gland", "sternum"))


@dataclass(eq=False)
class Mark:
    """One connected piece of one source's mask, cropped, with where the crop starts in the scan."""

    source: str
    mask: np.ndarray = field(repr=False)
    low: np.ndarray = field(repr=False)

    @property
    def high(self):
        return self.low + self.mask.shape


@dataclass(eq=False)
class Candidate:
    """One possible lesion: every source's mark of it, with the measurements of the one shown."""

    marks: list
    shown: Mark
    volume_ml: float = 0.0
    voxels: int = 0
    slice_mm: float = 0.0  # longest diameter on an acquired slice, as a reader measures it
    longest_mm: float = 0.0  # longest diameter in 3D
    error_mm: float = 0.0  # what one voxel does to either
    centroid_ras: np.ndarray | None = None
    point_ras: np.ndarray | None = None  # the lesion's own voxel nearest its centroid
    bounds_ras: np.ndarray | None = None
    slice: int = 0  # the acquired slice of the longest diameter
    point_slice: int = 0  # the acquired slice point_ras lies on
    slices: tuple = ()
    several: bool = False
    cut_off: bool = False
    side: str | None = None  # left, right, midline, or None when nothing tells
    shares: dict = field(default_factory=dict)  # place: (share inside it, share of the ring around it)
    mean_hu: float | None = None
    contrast_hu: float | None = None

    @property
    def sources(self):
        return [mark.source for mark in self.marks]


def _level_pairs(names):
    """The pairs among these names that can tell how far a body is rolled, as (left, right)."""
    pairs = ((name, name.replace("_left", "_right")) for name in names if _LEVEL_PAIR.fullmatch(name))
    return sorted(pair for pair in pairs if pair[1] in names)


def tells_side(names):
    """Whether structures of these names can give the side of what lies outside a paired organ."""
    return any(name.startswith("vertebrae_") for name in names) and bool(_level_pairs(names)) and not _IN_FRONT.isdisjoint(names)


def world(affine, ijk):
    return np.asarray(ijk, float) @ affine[:3, :3].T + affine[:3, 3]


def slice_axis(affine):
    """The array axis of the acquired slices: the native planes nearest to patient-axial."""
    basis = np.asarray(affine, float)[:3, :3]
    return int(np.argmax(np.abs(basis[2]) / np.linalg.norm(basis, axis=0)))


def split(source, volume):
    """A source's connected marks, and how many were too small to list."""
    if not volume.any():
        return [], 0
    extent = [np.flatnonzero(volume.any(axis=tuple(other for other in range(3) if other != axis))) for axis in range(3)]
    start = np.array([axis[0] for axis in extent])
    inside = volume[tuple(slice(axis[0], axis[-1] + 1) for axis in extent)]
    # Shared faces, as Refine's keep and remove component read a mask, so a mark is the piece they take.
    labels, count = ndi.label(inside)
    sizes = np.bincount(labels.reshape(-1), minlength=count + 1)
    found = [
        Mark(source, labels[box] == number, start + [part.start for part in box])
        for number, box in enumerate(ndi.find_objects(labels), 1)
        if sizes[number] >= SMALLEST
    ]
    return found, count - len(found)


def same_mark(mark, others):
    """The other source whose mark is this one voxel for voxel, or None."""
    for other in others:
        if other.source != mark.source and np.array_equal(other.low, mark.low) and np.array_equal(other.mask, mark.mask):
            return other.source
    return None


def _both(first, second):
    """Voxels two marks share."""
    start, stop = np.maximum(first.low, second.low), np.minimum(first.high, second.high)
    if np.any(stop <= start):
        return 0
    a, b = (mark.mask[tuple(slice(x, y) for x, y in zip(start - mark.low, stop - mark.low))] for mark in (first, second))
    return int(np.count_nonzero(a & b))


def merge(marks):
    """Marks of the same lesion from different sources, as groups. One source's own marks never join.

    A large mark over several of another source's stays apart from them, because which one it means is
    not known and joining would hide the others.
    """
    if not marks:
        return []
    sizes = [int(np.count_nonzero(mark.mask)) for mark in marks]
    lows, highs = np.array([mark.low for mark in marks]), np.array([mark.high for mark in marks])
    pairs, partners = [], Counter()
    for i, mark in enumerate(marks):
        near = np.flatnonzero(np.all((lows[i + 1 :] < highs[i]) & (highs[i + 1 :] > lows[i]), axis=1)) + i + 1
        for j in near:
            if marks[j].source == mark.source or not (both := _both(mark, marks[j])):
                continue
            union = both / (sizes[i] + sizes[j] - both)
            if union > SAME_LESION or both >= SAME_LESION * min(sizes[i], sizes[j]):
                pairs.append((union, i, int(j)))
                partners[i, marks[j].source] += 1
                partners[int(j), mark.source] += 1
    group = {i: [i] for i in range(len(marks))}
    for union, i, j in sorted(pairs, key=lambda pair: (-pair[0], pair[1], pair[2])):
        if union <= SAME_LESION and (partners[i, marks[j].source] > 1 or partners[j, marks[i].source] > 1):
            continue
        a, b = group[i], group[j]
        if a is b or {marks[n].source for n in a} & {marks[n].source for n in b}:
            continue
        a += b
        for n in b:
            group[n] = a
    unique = {id(members): members for members in group.values()}
    return [[marks[n] for n in sorted(members)] for members in unique.values()]


def _outer(mask):
    """The voxels that can be corners of the mask's hull: first or last along every array axis."""
    result = mask.copy()
    for axis in range(mask.ndim):
        first = np.expand_dims(mask.argmax(axis=axis), axis)
        last = mask.shape[axis] - 1 - np.expand_dims(np.flip(mask, axis).argmax(axis=axis), axis)
        position = np.arange(mask.shape[axis]).reshape([-1 if other == axis else 1 for other in range(mask.ndim)])
        result &= (position == first) | (position == last)
    return result


def _distance(mask, basis, limit=np.inf):
    """Patient-space distance from each voxel of the mask to the nearest voxel outside it, at most `limit`.

    An orthogonal grid has an exact transform. A sheared one, such as a tilted gantry's, has none, so
    its voxels are compared with the border's, leaving out those that cannot be within the limit.
    """
    spacing = np.linalg.norm(basis, axis=0)
    cosines = (basis / spacing).T @ (basis / spacing)
    if np.allclose(cosines, np.eye(3), atol=1e-4):
        return np.minimum(ndi.distance_transform_edt(mask, sampling=spacing), limit)
    result = np.where(mask, limit, 0.0)
    near = mask
    if np.isfinite(limit):
        near = mask & (ndi.distance_transform_edt(mask) * np.linalg.svd(basis, compute_uv=False).min() <= limit)
    border = ndi.binary_dilation(mask, CUBE) & ~mask
    if near.any() and border.any():
        result[near] = np.minimum(cKDTree(np.argwhere(border) @ basis.T).query(np.argwhere(near) @ basis.T, workers=2)[0], limit)
    return result


def _diameter(mask, basis):
    """The longest distance between voxel centres plus half a voxel's width along it, and that width."""
    points = np.argwhere(_outer(mask)) @ basis.T
    if len(points) > 4:
        try:
            points = points[ConvexHull(points, qhull_options="QJ").vertices]
        except QhullError:
            pass
    if len(points) < 2:
        width = float(np.linalg.norm(basis, axis=0).min())
        return width, width
    distances = squareform(pdist(points))
    first, second = np.unravel_index(distances.argmax(), distances.shape)
    direction = (points[second] - points[first]) / distances.max()
    width = float(np.abs(direction @ basis).sum())
    return float(distances.max()) + width / 2, width


def _several(mask, basis):
    """Whether one connected mask looks like touching lesions: two deep parts with a neck between.

    Depth is in patient space, so an anisotropic or sheared grid does not make a neck. A neck
    shallower than half the smallest voxel is the grid's own roughness. This only sets a flag, so here a
    corner joins: by shared faces, a bump of a few voxels on a real mask's surface was a second part.
    """
    if np.count_nonzero(mask) < 20:
        return False
    # A neck in a mark this large is many voxels wide, so a coarser copy still shows it.
    while np.count_nonzero(mask) > COARSEN:
        mask, basis = mask[::2, ::2, ::2], basis * 2
    depth = _distance(np.pad(mask, 1), basis)
    deepest = depth.max()
    neck = max(NECK * deepest, np.linalg.norm(basis, axis=0).min() / 2)
    for level in np.linspace(0.15, 0.95, 33) * deepest:
        pieces, count = ndi.label(depth > level, CUBE)
        if count > 1 and np.sort(ndi.maximum(depth, pieces, range(1, count + 1)))[-2] - level >= neck:
            return True
    return False


def size(mark, affine):
    """A mark's longest diameter on each acquired slice it touches, with what a voxel adds, and its volume."""
    basis = np.asarray(affine, float)[:3, :3]
    axis = slice_axis(affine)
    flat = np.delete(basis, axis, axis=1)
    planes = np.moveaxis(mark.mask, axis, 0)
    across = {int(k + mark.low[axis]): _diameter(planes[k], flat) for k in np.flatnonzero(planes.any(axis=(1, 2)))}
    return across, int(np.count_nonzero(mark.mask)) * abs(float(np.linalg.det(basis))) / 1000


def locate(mark, affine):
    """One mark's size and place, under Candidate's names."""
    affine = np.asarray(affine, float)
    basis, axis = affine[:3, :3], slice_axis(affine)
    ijk = np.argwhere(mark.mask) + mark.low
    ras = world(affine, ijk)
    across, volume = size(mark, affine)
    widest = max(across, key=lambda k: across[k][0])
    half = np.abs(basis).sum(axis=1) / 2
    centroid = ras.mean(axis=0)
    nearest = np.argmin(((ras - centroid) ** 2).sum(axis=1))
    return {
        "volume_ml": volume,
        "voxels": len(ijk),
        "slice_mm": across[widest][0],
        "longest_mm": max(_diameter(mark.mask, basis)[0], across[widest][0]),
        "error_mm": across[widest][1] / 2,
        "centroid_ras": centroid,
        "point_ras": ras[nearest],
        "point_slice": int(ijk[nearest, axis]),
        "bounds_ras": np.stack((ras.min(axis=0) - half, ras.max(axis=0) + half)),
        "slice": widest,
        "slices": (int(ijk[:, axis].min()), int(ijk[:, axis].max())),
    }


class Scene:
    """The candidates of one scan, placed one anatomical mask at a time, so no two are ever in memory."""

    def __init__(self, groups, affine, shape, values=None, check=lambda: None):
        self.affine, self.shape = np.asarray(affine, float), tuple(shape)
        self.names, self._spine, self._organs, self._rings = set(), {}, {}, {}
        self.candidates = []
        for marks in groups:
            check()
            self.candidates.append(self._measure(marks, values))

    def _measure(self, marks, values):
        # The mark shown and measured is one source's own, the middle one by volume, so a measured size
        # is one a model drew, never a union's.
        shown = sorted(marks, key=lambda mark: np.count_nonzero(mark.mask))[len(marks) // 2]
        ijk = np.argwhere(shown.mask) + shown.low
        candidate = Candidate(
            marks=marks,
            shown=shown,
            **locate(shown, self.affine),
            several=_several(shown.mask, self.affine[:3, :3]),
            cut_off=bool((ijk == 0).any() or (ijk == np.array(self.shape) - 1).any()),
        )
        box, mask, shell, ring = self._surround(shown)
        self._rings[id(candidate)] = (box, mask, shell)
        if values is not None:
            inside = values[box]
            candidate.mean_hu = float(inside[mask].mean())
            candidate.contrast_hu = candidate.mean_hu - float(np.median(inside[ring])) if ring.any() else None
        return candidate

    def _surround(self, mark):
        """The mark in a wider box, with the shell its place is read from and the ring its density is."""
        basis = self.affine[:3, :3]
        spacing = np.linalg.norm(basis, axis=0)
        # Steps along a sheared axis are longer than the distance they cover, so the margin follows the planes.
        margin = np.ceil(RING_MM[1] * np.linalg.norm(np.linalg.inv(basis), axis=1)).astype(int) + 1
        low, high = np.maximum(0, mark.low - margin), np.minimum(self.shape, mark.high + margin)
        mask = np.zeros(high - low, bool)
        mask[tuple(slice(a, b) for a, b in zip(mark.low - low, mark.high - low))] = mark.mask
        distance = _distance(~mask, basis, RING_MM[1] + spacing.max())
        shell = (distance > 0) & (distance <= max(SHELL_MM, spacing.max()))
        ring = (distance > RING_MM[0]) & (distance <= RING_MM[1])
        return tuple(slice(a, b) for a, b in zip(low, high)), mask, shell, ring

    def wanted(self, bounds):
        """Whether a mask with these RAS bounds can hold any candidate, so others need no reading."""
        low, high = np.asarray(bounds, float)
        reach = max(SHELL_MM, np.linalg.norm(self.affine[:3, :3], axis=0).max()) + np.abs(self.affine[:3, :3]).sum(axis=1)
        return any(np.all(c.bounds_ras[0] - reach <= high) and np.all(c.bounds_ras[1] + reach >= low) for c in self.candidates)

    def place(self, name, mask):
        """How much of each candidate lies in one named structure. An unread name is unknown, never absent."""
        self.names.add(name)
        for candidate in self.candidates:
            box, inside, shell = self._rings[id(candidate)]
            part = mask[box]
            if part.any():
                candidate.shares[name] = (float(part[inside].mean()), float(part[shell].mean()) if shell.any() else 0.0)

    def absent(self, name):
        """A structure that was segmented and lies nowhere near any candidate."""
        self.names.add(name)

    def vertebra(self, level, centre, low, high):
        self._spine[level] = (np.asarray(centre, float), float(low), float(high))

    def organ(self, name, centre, voxels):
        """Where a structure other than a vertebra lies and how large it is, which tells how the body is rolled."""
        self._organs[name] = (np.asarray(centre, float), int(voxels))

    def level(self, name):
        return self._spine.get(name)

    def nearest_level(self, candidate):
        if not self._spine:
            return None
        name, row = min(self._spine.items(), key=lambda item: abs(item[1][0][2] - candidate.centroid_ras[2]))
        return name if row[1] - 5 <= candidate.centroid_ras[2] <= row[2] + 5 else None

    def fraction(self, candidate, names):
        """Share of a candidate in the union of these structures, or None if one was not segmented."""
        if any(name not in self.names for name in names):
            return None
        parts = [candidate.shares[name] for name in names if name in candidate.shares]
        # One model's structures do not overlap, so a union's share is the sum.
        return max(min(1.0, sum(inside for inside, _ in parts)), min(1.0, sum(ring for _, ring in parts)))

    def where(self, candidate):
        """The structure that best names a candidate's place, the finer of two that both hold it."""
        shares = {name: max(value) for name, value in candidate.shares.items() if max(value) >= 0.1}
        if not shares:
            return None
        segments = {name: share for name, share in shares.items() if name.startswith("liver_segment_")}
        chosen = segments if segments and sum(segments.values()) >= IN_PLACE else shares
        return max(chosen, key=chosen.get)

    def settle_sides(self):
        """Every candidate's side once the anatomy is placed."""
        for candidate in self.candidates:
            candidate.side = self._side(candidate)

    def _vertebra_at(self, height):
        return min(self._spine.values(), key=lambda row: abs(row[0][2] - height))

    def _across(self, height):
        """The way from the body's left to its right at this height, by its paired organs, and by how many degrees
        it can be off. The way is None when none tells."""
        found = []
        for pair in _level_pairs(self._organs):
            (left, some), (right, others) = (self._organs[name] for name in pair)
            way = (right - left)[:2]
            # One side cut off by the scan, or a speck in place of a missing kidney, has its centre anywhere.
            if 2 * min(some, others) > max(some, others) and way.any():
                found.append((abs((left[2] + right[2]) / 2 - height), pair, way / np.linalg.norm(way)))
        if not found:
            return None, ROLL_ERROR
        ways = np.array([way for _, _, way in sorted(found, key=lambda entry: entry[:2])[:ROLL_PAIRS]])
        # Each can be off by the error, to either side, so two that agree are at most twice that apart.
        alike = ways @ ways.T >= np.cos(np.radians(2 * ROLL_ERROR))
        most = alike[np.argmax(alike.sum(axis=1))]
        if 2 * most.sum() <= len(ways):
            return None, ROLL_ERROR
        way = ways[most].sum(axis=0)
        return way / np.linalg.norm(way), AGREED_ERROR if most.sum() > 1 else ROLL_ERROR

    def _ahead(self):
        """The way from the spine to the organs in front of it, or None without one. Rough, but no name can turn it round."""
        ways = [(self._organs[name][0] - self._vertebra_at(self._organs[name][0][2])[0])[:2] for name in sorted(_IN_FRONT & self._organs.keys())]
        total = sum((way / np.linalg.norm(way) for way in ways if way.any()), np.zeros(2))
        return total if total.any() else None

    def _side(self, candidate):
        """The patient's side: a paired organ says it outright, else the spine gives the midline.

        The scanner's x = 0 is not the patient's midline, and its x axis is not the patient's left to right in
        a rolled body. Paired organs tell the roll. In a body recorded back to front, TotalSegmentator can take
        left for right, and then the organs lie behind the spine. Where anything is missing or contradicts, or
        an error of the roll could put the lesion on the other side, the side stays unknown. The one exception is
        a small roll that several pairs agree on: there a lesion near the midline can, rarely, get the wrong side.
        """
        for name, share in sorted(candidate.shares.items(), key=lambda item: -max(item[1])):
            if max(share) >= IN_PLACE and (paired := _PAIRED.fullmatch(name)):
                return paired.group(1)
        if not self._spine:
            return None
        s = candidate.centroid_ras[2]
        centre, low, high = self._vertebra_at(s)
        if not low - SPINE_REACH_MM <= s <= high + SPINE_REACH_MM:
            return None
        (across, error), ahead = self._across(s), self._ahead()
        if across is None or ahead is None or across[0] * ahead[1] - across[1] * ahead[0] <= 0:
            return None
        x, y = (candidate.centroid_ras - centre)[:2]
        right, front = x * across[0] + y * across[1], y * across[0] - x * across[1]
        # The organs of a body that lies flat differ by this much too, so here the scanner's axis gives the distance
        # from the midline. A body rolled further can look like this as well, and then both axes are wrong together.
        flat = across[0] >= np.cos(np.radians(ROLL_ERROR))
        if abs(x if flat else right) < MIDLINE_MM:
            return "midline"
        # Doubting a small roll that pairs agree on would cost bodies that do lie flat a tenth of their words.
        agreed_flat = error < ROLL_ERROR and across[0] >= np.cos(np.radians(FLAT_ROLL))
        certain = agreed_flat or abs(right) > abs(front) * np.tan(np.radians(error))
        if certain and right * (x if flat else x * ahead[1] - y * ahead[0]) > 0:
            return "right" if right > 0 else "left"
        return "midline" if abs(right) < MIDLINE_MM else None


def save_marks(path, marks):
    """Each mark packed to bits in one file, because a full-grid mask each would cost a scan's decode."""
    np.savez_compressed(
        path,
        low=np.array([mark.low for mark in marks], dtype=np.int32).reshape(-1, 3),
        shape=np.array([mark.mask.shape for mark in marks], dtype=np.int32).reshape(-1, 3),
        **{f"mask_{index}": np.packbits(mark.mask) for index, mark in enumerate(marks)},
    )


def load_mark(path, index, shape):
    """One saved mark on the scan's whole grid."""
    with np.load(path, allow_pickle=False) as data:
        if not 0 <= index < len(data["low"]):
            raise IndexError("No such candidate")
        low, extent, packed = data["low"][index], data["shape"][index], data[f"mask_{index}"]
    if np.any(low < 0) or np.any(low + extent > np.asarray(shape)):
        raise ValueError("The candidate does not fit the reference image")
    result = np.zeros(shape, dtype=np.uint8)
    result[tuple(slice(a, a + n) for a, n in zip(low, extent))] = np.unpackbits(packed, count=int(np.prod(extent))).reshape(extent)
    return result
