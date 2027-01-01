"""One run of Disease Foundation, in a child process that may import PyTorch.

Upstream's code and weights are CC BY-NC-ND 4.0, so none of it is in this repository, copied or
rewritten. This calls the pinned, unchanged files in the model folder, whose hashes the parent checked.

Upstream saves masks without their position. This finds where each crop lies by sending position maps
through upstream's own crop code, and then checks the answer on its own: each organ mask goes the same
way there and back, and has to land on itself. An organ that does not gets no masks.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import time

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from .imaging import _binary, _image
from .lesion_candidates import Mark, save_marks, slice_axis, world

THREADS = 8
RIGHT_ANGLE = 1e-4  # cosine between two axes under which they count as square: 0.05 mm over a 500 mm scan
ROUNDING = 1e-6  # voxels, far above the error of the arithmetic and far below anything that shows
# An organ put back in the right place overlapped itself by 0.91 or more on ten public scans.
SAME_ORGAN = 0.8


class Unplaced(Exception):
    """A crop's place on the scan is not certain, so nothing from it may be drawn there."""


# ---------------------------------------------------------------- the scan as upstream can read it


def upright(affine, shape):
    """A right-angled grid over a sheared scan, as (affine, shape). None when the scan's axes are square.

    SimpleITK, which upstream reads with, cannot hold a sheared grid. The acquired slices keep their
    planes, so a tilted gantry's are only shifted within themselves.
    """
    basis = affine[:3, :3]
    spacing = np.linalg.norm(basis, axis=0)
    if np.allclose((basis / spacing).T @ (basis / spacing), np.eye(3), atol=RIGHT_ANGLE):
        return None
    stack = slice_axis(affine)
    first, second = (axis for axis in range(3) if axis != stack)
    axes = np.empty((3, 3))
    axes[:, first] = basis[:, first] / spacing[first]
    across = basis[:, second] - axes[:, first] * (axes[:, first] @ basis[:, second])
    axes[:, second] = across / np.linalg.norm(across)
    normal = np.cross(axes[:, first], axes[:, second])
    axes[:, stack] = normal * np.sign(normal @ basis[:, stack])
    steps = np.abs((axes * basis).sum(axis=0))
    corners = world(affine, np.array(np.meshgrid(*[(0, n - 1) for n in shape])).reshape(3, -1).T) @ axes
    low, high = corners.min(axis=0), corners.max(axis=0)
    result = np.eye(4)
    result[:3, :3] = axes * steps
    result[:3, 3] = axes @ low
    return result, tuple(int(n) for n in np.ceil((high - low) / steps - 1e-6) + 1)


def _sample(values, matrix, shape, order, outside):
    """The values on another grid, and `outside` beyond the centres of the scan's first and last voxels.

    The two grids share their end slices, which rounding puts up to 1e-14 of a voxel outside. SciPy's own
    "constant" drops such a slice whole, so this samples up to the edge and then cuts by position.
    """
    result = ndi.affine_transform(values, matrix[:3, :3], matrix[:3, 3], output_shape=shape, order=order, mode="nearest", prefilter=False)
    second, third = np.ogrid[: shape[1], : shape[2]]
    for first, plane in enumerate(result):
        for (a, b, c, start), size in zip(matrix[:3], values.shape):
            place = a * first + b * second + c * third + start
            plane[(place < -ROUNDING) | (place > size - 1 + ROUNDING)] = outside
    return result


class Scan:
    """The scan and its organ masks as files upstream can read, and the way from a scan voxel to a file voxel."""

    def __init__(self, path, organs, folder):
        self.image, self.affine = _image(path)
        self.shape = self.image.shape
        values = np.asanyarray(self.image.dataobj)
        if values.dtype.kind not in "iu" or values.dtype.itemsize > 4:
            values = np.asarray(values, dtype=np.float32)
            if not np.isfinite(values).all():
                raise ValueError("The scan contains nonfinite intensities")
        grid = upright(self.affine, self.shape)
        self.sheared = grid is not None
        if self.sheared:
            self.file_affine, self.file_shape = grid
            whole = values.dtype.kind in "iu"
            values = _sample(values.astype(np.float32), np.linalg.inv(self.affine) @ self.file_affine, self.file_shape, 1, float(values.min()))
            values = np.rint(values).astype(np.int32) if whole else values
            self.to_file = np.linalg.inv(self.file_affine) @ self.affine
        else:
            # The nearest axes that are exactly square, because a header rounds them.
            spacing = np.linalg.norm(self.affine[:3, :3], axis=0)
            left, _, right = np.linalg.svd(self.affine[:3, :3] / spacing)
            self.file_affine, self.file_shape = self.affine.copy(), self.shape
            self.file_affine[:3, :3] = left @ right * spacing
            self.to_file = np.eye(4)
        self.organs, self.masks = organs, {}
        self.path = self._save(values, folder / "ct.nii")
        for name in organs:
            mask = self.organ(name).astype(np.uint8)
            if self.sheared:
                mask = _sample(mask, np.linalg.inv(self.affine) @ self.file_affine, self.file_shape, 0, 0)
            self.masks[name] = self._save(mask, folder / f"{name}.nii")

    def organ(self, name):
        """One of upstream's organs on the scan's own grid, from the TotalSegmentator masks it is made of."""
        mask = np.zeros(self.shape, bool)
        for path in self.organs[name]:
            mask |= _binary(Path(path), self.image, self.affine)[0]
        return mask

    def _save(self, values, path):
        image = nib.Nifti1Image(values, self.file_affine)
        image.header.set_xyzt_units("mm")
        image.set_sform(self.file_affine, 1)
        image.set_qform(self.file_affine, 1)
        nib.save(image, path)
        return str(path)


# ---------------------------------------------------------------- where upstream's crops lie


def _physical(image):
    """A SimpleITK image's own voxel-to-patient transform, in LPS."""
    result = np.eye(4)
    result[:3, :3] = np.reshape(image.GetDirection(), (3, 3)) * image.GetSpacing()
    result[:3, 3] = image.GetOrigin()
    return result


def to_grid(scan, preprocess, shape):
    """The map from a scan voxel (i, j, k) to upstream's 1 mm grid (z, y, x), from the grid upstream itself makes."""
    import SimpleITK as sitk

    image = sitk.ReadImage(scan.path)
    read = np.diag([-1.0, -1.0, 1.0, 1.0]) @ _physical(image)
    if image.GetSize() != tuple(scan.file_shape) or not np.allclose(read, scan.file_affine, rtol=0, atol=1e-2):
        raise Unplaced("SimpleITK read the scan's position differently")
    # The grid depends on size and spacing only, so an empty image shows it without resampling the scan.
    empty = sitk.Image(image.GetSize(), sitk.sitkUInt8)
    empty.CopyInformation(image)
    turned = preprocess._rai(empty)
    flat = preprocess._resample(turned, (1.0, 1.0, turned.GetSpacing()[2]), sitk.sitkNearestNeighbor)
    grid = preprocess._resample(flat, (1.0, 1.0, 1.0), sitk.sitkNearestNeighbor)
    if grid.GetSize()[::-1] != tuple(shape):
        raise Unplaced("the 1 mm grid has another size than expected")
    return np.eye(4)[[2, 1, 0, 3]] @ np.linalg.inv(_physical(grid)) @ _physical(image) @ scan.to_file


@dataclass
class Axis:
    start: float  # the image voxel under the crop's first
    step: float  # image voxels from one crop voxel to the next


def axis_line(positions, step):
    """Where one crop axis starts, from (crop voxel, image voxel) pairs that lie wholly inside the image.

    Upstream averages whole voxels, so a shrunk axis is uneven by up to half of one.
    """
    index, found = np.asarray(positions, float).reshape(-1, 2).T
    rest = found - step * index
    if len(rest) < 12 or np.ptp(index) != len(index) - 1 or np.abs(rest - rest.mean()).max() > 0.8:
        raise Unplaced("the position maps do not lie on a line")
    return Axis(float(rest.mean()), float(step))


def crop_axes(cropped, shape, crops):
    """Each crop's three axes. `cropped(image)` is upstream's crop step, which places crops by the masks alone,
    so an image of positions comes back as the position of every crop voxel."""

    def images(values):
        again = cropped(np.broadcast_to(values, shape).astype(np.float32))
        if len(again) != len(crops) or not all(np.array_equal(a["organ_mask"], b["organ_mask"]) for a, b in zip(again, crops)):
            raise Unplaced("the same organs were cropped differently")
        return [crop["image"] for crop in again]

    # Beyond the image a crop is filled with zeros, which a position map cannot tell from voxel 0.
    inside = [[np.flatnonzero((ones > 0.999).any(axis=tuple(a for a in range(3) if a != axis))) for axis in range(3)] for ones in images(np.ones((1, 1, 1)))]
    if not all(len(part) for parts in inside for part in parts):
        raise Unplaced("a crop lies outside the scan")
    axes = [[] for _ in crops]
    for axis in range(3):
        ramp = np.arange(shape[axis]).reshape([-1 if other == axis else 1 for other in range(3)])
        for number, positions in enumerate(images(ramp)):
            line = tuple(part if other == axis else part[len(part) // 2] for other, part in enumerate(inside[number]))
            axes[number].append(axis_line(np.stack((inside[number][axis], positions[line]), axis=1), crops[number]["spacing"][axis]))
    return axes


def to_crop(grid, box, pad, axes):
    """The map from a scan voxel to one crop's voxel: the 1 mm grid, cut to the organs' box, padded, then cropped."""
    cut = np.eye(4)
    for axis, line in enumerate(axes):
        cut[axis, axis] = 1 / line.step
        cut[axis, 3] = (pad[axis][0] - box[2 * axis] - line.start) / line.step
    return cut @ grid


def put_back(values, matrix, shape):
    """A crop's 0/1 mask on the scan's own grid, as (low corner, mask cropped to what it marks), or None."""
    extent = [np.flatnonzero(values.any(axis=tuple(other for other in range(3) if other != axis))) for axis in range(3)]
    if not len(extent[0]):
        return None
    corners = np.array(np.meshgrid(*[(part[0] - 1, part[-1] + 1) for part in extent])).reshape(3, -1).T
    reach = world(np.linalg.inv(matrix), corners)
    low = np.maximum(np.floor(reach.min(axis=0)).astype(int), 0)
    high = np.minimum(np.ceil(reach.max(axis=0)).astype(int) + 1, shape)
    if np.any(high <= low):
        return None
    # grid-constant: past the last voxel's centre a mask still covers that voxel's other half.
    sampled = ndi.affine_transform(
        values.astype(np.float32),
        matrix[:3, :3],
        matrix[:3, :3] @ low + matrix[:3, 3],
        output_shape=tuple(high - low),
        order=1,
        mode="grid-constant",
        prefilter=False,
    )
    return tighten(low, sampled > 0.5)


def tighten(low, mask):
    extent = [np.flatnonzero(mask.any(axis=tuple(other for other in range(3) if other != axis))) for axis in range(3)]
    if not len(extent[0]):
        return None
    return low + [part[0] for part in extent], mask[tuple(slice(part[0], part[-1] + 1) for part in extent)].copy()


def union(parts):
    """Several crops' pieces of one mask, as one piece. None when there is none."""
    parts = [part for part in parts if part is not None]
    if len(parts) < 2:
        return parts[0] if parts else None
    low = np.min([start for start, _ in parts], axis=0)
    high = np.max([start + mask.shape for start, mask in parts], axis=0)
    whole = np.zeros(high - low, bool)
    for start, mask in parts:
        whole[tuple(slice(a, a + n) for a, n in zip(start - low, mask.shape))] |= mask
    return low, whole


def agreement(organ, back, affine, step_mm):
    """How well an organ came back onto itself: Dice, and whether moving it `step_mm` along any scan axis fits better.

    Dice alone hardly notices a large organ a few millimetres off, and the distance between centres is
    wrong for a long thin one, whose thin end a coarse crop loses.
    """
    low, mask = back
    shift = np.maximum(1, np.rint(step_mm / np.linalg.norm(affine[:3, :3], axis=0))).astype(int)
    start, stop = low - shift, low + mask.shape + shift
    inside = tuple(slice(max(a, 0), b) for a, b in zip(start, stop))
    around = np.pad(organ[inside], [(max(-a, 0), max(b - n, 0)) for a, b, n in zip(start, stop, organ.shape)])

    def shared(moved):
        return int(np.count_nonzero(mask & around[tuple(slice(a, a + n) for a, n in zip(shift + moved, mask.shape))]))

    here = shared(np.zeros(3, int))
    elsewhere = max(shared(sign * shift * (np.arange(3) == axis)) for axis in range(3) for sign in (-1, 1))
    return 2 * here / (int(np.count_nonzero(organ)) + int(np.count_nonzero(mask))), elsewhere > here


def check_place(organ, back, affine, step_mm):
    """Raise unless the organ came back onto itself. Returns the overlap."""
    if back is None:
        raise Unplaced("the organ came back outside the scan")
    dice, displaced = agreement(organ, back, affine, step_mm)
    if dice < SAME_ORGAN or displaced:
        raise Unplaced(f"its organ came back {'displaced' if displaced else 'changed'}, with an overlap of {dice:.2f}")
    return round(dice, 3)


# ---------------------------------------------------------------- upstream


def load_upstream(folder):
    """Upstream's modules, from the pinned folder and nowhere else."""
    import torch

    # Upstream asks for the loader that can run code from a file. Its checkpoint does not need that.
    load = torch.load
    torch.load = lambda *args, **options: load(*args, **{**options, "weights_only": True})
    code = Path(folder).resolve() / "code"
    sys.path.append(str(code))  # Last, so a file there can never stand in for an installed package.
    import infer
    from disease_foundation import crops, model, preprocess, prompts

    for module in (infer, crops, model, preprocess, prompts):
        if code not in Path(module.__file__).resolve().parents:
            raise RuntimeError("Disease Foundation's code was not loaded from its pinned folder")
    return infer, crops, model, preprocess, prompts


def _measure(part, affine):
    low, mask = part
    ijk = np.argwhere(mask) + low
    ras = world(affine, ijk)
    centre, half = ras.mean(axis=0), np.abs(affine[:3, :3]).sum(axis=1) / 2
    nearest = ras[np.argmin(((ras - centre) ** 2).sum(axis=1))]
    bounds = np.stack((ras.min(axis=0) - half, ras.max(axis=0) + half))
    return {
        "voxel_count": len(ijk),
        "volume_ml": round(len(ijk) * abs(float(np.linalg.det(affine[:3, :3]))) / 1000, 3),
        "centroid_ras": centre.round(3).tolist(),
        "point_ras": nearest.round(3).tolist(),
        "bounds_ras": bounds.round(3).tolist(),
    }


NO_MASK = {"voxel_count": 0, "volume_ml": 0.0, "centroid_ras": None, "point_ras": None, "bounds_ras": None}


def run(args, step):
    """Score every disease of every organ, and give back (organs, marks, what it ran on)."""
    infer, crop_code, model_code, preprocess, prompt_code = load_upstream(args.model_folder)
    import torch

    card = int(args.device.partition(":")[2] or 0)
    device = torch.device("cuda", card)
    # Full precision, as upstream evaluated it.
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    code = Path(args.model_folder) / "code"
    listed = str(code / "prompts" / "merlin_test.yaml")
    diseases = prompt_code.load_diseases(listed)
    wanted = list(diseases)

    step("Preparing the scan")
    scan = Scan(args.image, json.loads(args.organs.read_text()), args.work)
    hu, masks, _ = preprocess.load_ct(scan.path, scan.masks)
    made = infer.crop_case(args.case_name, hu, masks, wanted, True)
    crops, box = made["crops"], made["box"]

    step("Finding where each organ crop lies")
    unplaced, axes, grid, pad = None, [], None, None
    if crops:
        _, padded, pad = preprocess.normalize(hu, masks, box)
        shape = next(iter(padded.values())).shape
        try:
            grid = to_grid(scan, preprocess, hu.shape)
            axes = crop_axes(lambda image: crop_code.organ_crops(args.case_name, image, padded, wanted)[0], shape, crops)
        except Unplaced as error:
            unplaced = str(error)
        del padded
    del hu, masks

    results, prompt_z = [], {}
    if crops:
        step("Loading the model")
        model, keep_mm, heads = model_code.load_model(str(Path(args.model_folder) / "disease_foundation.pt"), device)
        bank = prompt_code.PromptBank(str(Path(args.model_folder) / "prompt_bank.npz"))
        for organ in wanted:
            prompts = [prompt for prompt in prompt_code.organ_prompts(diseases[organ]) if prompt in bank]
            vectors, families = bank(prompts, device)
            with torch.no_grad():
                prompt_z[organ] = (prompts, model.encode_prompts(vectors, families))
        step(f"Scoring {len(crops)} organ crops")
        results = infer.score_crops(model, keep_mm, heads, crops, prompt_z, device, 128, str(args.work), False, True)
        fits = prompt_code.load_fits(str(code / "fits" / "disease_foundation_ensemble.json"), prompt_code.released_diseases(listed))
        infer.write_case(str(args.work), args.case_name, crops, made["issues"], results, prompt_z, diseases, fits, {"box": box})
    rows = list(csv.DictReader((args.work / "diseases.csv").open())) if crops else []

    step("Putting the masks back on the scan")
    organs, marks = [], []
    numbers = {}
    for number, crop in enumerate(crops):
        numbers.setdefault((crop["organ"], crop["leaf"]), []).append(number)
    rows = iter(rows)
    with ThreadPoolExecutor(THREADS) as pool:
        for organ, own in numbers.items():
            matrices = None if unplaced else [to_crop(grid, box, pad, axes[number]) for number in own]
            entry, found = _organ(scan, infer, organ, [crops[n] for n in own], own, matrices, unplaced, diseases, prompt_z, rows, args.work, pool)
            for finding, part in found:
                finding["mark"] = len(marks) if part else None
                marks += [Mark(finding["code"], part[1], part[0])] if part else []
            organs.append(entry | {"findings": [finding for finding, _ in found]})
    if next(rows, None) is not None:
        raise RuntimeError("Disease Foundation scored more than its organ crops hold")
    for organ in wanted:
        for leaf in crop_code.leaves(organ):
            if (organ, leaf) not in numbers:
                unscored = {"organ": organ, "id": leaf, "region": infer.region(leaf), "state": "not_scored", "reason": _why(leaf, organ, scan, made)}
                organs.append({**unscored, "spacing_mm": None, "overlap": None, "findings": []})
    ran = {"torch": torch.__version__, "hip": torch.version.hip, "cuda": torch.version.cuda, "gpu_name": torch.cuda.get_device_name(card)}
    ran["peak_gpu_bytes"] = torch.cuda.max_memory_reserved(card)
    return organs, marks, {**ran, "sheared": scan.sheared}


def _why(leaf, organ, scan, made):
    if leaf not in scan.organs:
        return "TotalSegmentator marked none in this scan."
    issue = next((issue["error"] for issue in made["issues"] if issue["organ"] == organ and issue.get("leaf", leaf) == leaf), "no crop was made")
    return f"Disease Foundation could not use TotalSegmentator's mask: {issue}."


def _organ(scan, infer, organ, crops, numbers, matrices, unplaced, diseases, prompt_z, rows, work, pool):
    """One organ's entry, and its findings with the piece of the scan each marks."""
    organ, leaf = organ
    entry = {"organ": organ, "id": leaf, "region": infer.region(leaf), "state": "scored", "reason": None}
    entry["spacing_mm"] = round(max(max(crop["spacing"]) for crop in crops), 2)
    entry["overlap"] = None
    if matrices:
        back = union([put_back(crop["organ_mask"], matrix, scan.shape) for crop, matrix in zip(crops, matrices)])
        try:
            entry["overlap"] = check_place(scan.organ(leaf), back, scan.affine, entry["spacing_mm"])
        except Unplaced as error:
            matrices, unplaced = None, str(error)
    prompts = prompt_z[organ][0]
    parts, marked = [[] for _ in diseases[organ]], [False] * len(diseases[organ])
    for number, crop, matrix in zip(numbers, crops, matrices or [None] * len(crops)):
        with np.load(work / "masks" / f"crop{number}.npz", allow_pickle=False) as saved:
            index, count, bits = saved["keep_index"], int(saved["n"]), saved["masks"]

        def one(disease):
            values = np.zeros(crop["organ_mask"].size, bool)
            values[index] = np.unpackbits(bits[prompts.index(disease["name"])], count=count)
            return bool(values.any()), put_back(values.reshape(crop["organ_mask"].shape), matrix, scan.shape) if matrix is not None else None

        for place, (any_voxel, part) in enumerate(pool.map(one, diseases[organ])):
            marked[place] |= any_voxel
            parts[place].append(part)
    found = []
    for disease, pieces, any_voxel in zip(diseases[organ], parts, marked):
        row = next(rows, None)
        if row is None or (row["organ"], row["region"], row["code"]) != (organ, entry["region"], disease["code"]):
            raise RuntimeError("Disease Foundation did not score every disease of an organ")
        part, reason = union(pieces), None
        if not any_voxel:
            reason = "The model scored this and marked no voxel."
        elif matrices is None:
            reason = f"Where its mask lies on this scan is not certain: {unplaced}."
        elif part is None:
            reason = "What the model marked is too small for this scan's voxels."
        finding = {"code": disease["code"], "disease": disease["disease"], "prompt": disease["name"], "score": float(row["score"]), "no_mask_reason": reason}
        found.append((finding | (_measure(part, scan.affine) if part else NO_MASK), part))
    return entry, found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--organs", type=Path, required=True, help="JSON: upstream's organ name to the mask files it is made of")
    parser.add_argument("--model-folder", type=Path, required=True)
    parser.add_argument("--case-name", required=True, help="Seeds where upstream places its crops, so the same name repeats a run")
    parser.add_argument("--device", required=True)
    parser.add_argument("--work", type=Path, required=True, help="A scratch folder the caller removes")
    parser.add_argument("--marks", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--progress", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()

    def step(text):
        pending = args.progress.with_name(args.progress.name + ".tmp")
        pending.write_text(text)
        os.replace(pending, args.progress)

    organs, marks, ran = run(args, step)
    save_marks(args.marks, marks)
    args.report.write_text(json.dumps({"organs": organs, "runtime": ran, "seconds": round(time.monotonic() - started, 1)}, allow_nan=False))


if __name__ == "__main__":
    main()
