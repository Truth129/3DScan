"""One run of one pinned nnU-Net model, in a child process that may import PyTorch.

Writes one mask per label on the reference grid, and the same report fields as
TotalSegmentator's --report, so segmentation.segment checks both engines alike.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
import json
import os
from pathlib import Path
import tempfile
import time

import nibabel as nib
from nibabel import orientations
import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit

from . import liver_crop, panther
from .imaging import _image, _save_mask
from .nnunet_models import MODELS


def model_input(image, affine, axes="LPS", lengths=None):
    """The voxels as nnU-Net was trained on them, with the transform that undoes this.

    The models read images with SimpleITK, which gives a z, y, x array of the training
    files' voxel axes. Axes are only reordered and flipped, so an oblique grid keeps every
    voxel value. lengths are the file's voxel sizes, when not simply the affine's.
    """
    model_axes = orientations.axcodes2ornt(tuple(axes))
    native = orientations.io_orientation(affine)
    forward = orientations.ornt_transform(native, model_axes)
    values = orientations.apply_orientation(np.asarray(image.dataobj, dtype=np.float32), forward)
    spacing = np.empty(3)
    spacing[forward[:, 0].astype(int)] = np.linalg.norm(affine[:3, :3], axis=0) if lengths is None else lengths
    return values.transpose(2, 1, 0)[np.newaxis], spacing[::-1].tolist(), orientations.ornt_transform(model_axes, native)


def native_labels(labels, back):
    return orientations.apply_orientation(labels.transpose(2, 1, 0), back)


def header_lengths(image, affine):
    """The voxel sizes SimpleITK reads: the header's, unless they are not the affine's to within rounding, as in other units.

    nnU-Net rounds its grid at exact halves, which a 2 mm model meets on every other 2.5 mm series, so on
    an oblique scan the affine's last digits can move the grid by a slice from upstream's.
    """
    exact = np.linalg.norm(affine[:3, :3], axis=0)
    stored = np.asarray(image.header.get_zooms()[:3], dtype=np.float64)
    return stored if np.allclose(stored, exact, rtol=1e-3, atol=0) else exact


def toolbox_spacing(zooms):
    """The Spinal Cord Toolbox's spacing: each float32 header zoom rounded to that float's own precision.

    Upstream gives nnU-Net these, not the affine's float64 column norms, and nnU-Net's resampled
    shape rounds at exact halves, so the two can differ by a voxel.
    """
    return [round(float(zoom), -int(np.floor(np.log10(np.spacing(zoom)))) - 1) for zoom in np.asarray(zooms, dtype=np.float32)]


def skull_stripped(image, labels):
    """The model input with every voxel outside label 1 at zero, as in skull-stripped training images."""
    return np.where(labels == 1, image, np.float32(0))


def without_small_pieces(mask, smallest):
    # As ImageCAS-X's cleanup, which labels with scipy's default: only voxels sharing a face join a piece.
    if not smallest:
        return mask
    pieces, _ = ndi.label(mask)
    keep = np.bincount(pieces.ravel()) >= smallest
    keep[0] = False
    return keep[pieces]


def largest_piece(mask, largest):
    # As the Spinal Cord Toolbox's keep_largest_object, on the mask in the file's voxel order: scipy's default
    # labelling joins only face neighbours, and numbers pieces by their first voxel in C order, so argmax's
    # first maximum keeps, of equal pieces, the one that starts first. Its zeroing under 0.001 does nothing to a mask.
    if not largest:
        return mask
    pieces, count = ndi.label(mask)
    if count < 2:
        return mask
    return pieces == np.bincount(pieces.ravel())[1:].argmax() + 1


EXPORT_THREADS = 8


def free_memory():
    """Bytes this process may still take: Linux's MemAvailable, under a cgroup v2 limit if one is set."""
    try:
        with open("/proc/meminfo") as meminfo:
            free = next(int(line.split()[1]) * 1024 for line in meminfo if line.startswith("MemAvailable:"))
    except (OSError, StopIteration, ValueError):
        return 0
    try:
        limit = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if limit != "max":
            free = min(free, int(limit) - int(Path("/sys/fs/cgroup/memory.current").read_text()))
    except (OSError, ValueError):
        pass
    return free


def export_threads(configuration, source_spacing, target_spacing, voxels):
    """How many channels to resample at once, within a quarter of the free memory.

    Each resampling holds nnU-Net's temporaries: 7 to 15 bytes per output voxel, or 4 to 16 on
    its separate-z path, measured on nnU-Net 2.9.2, and more as the network's grid outgrows the
    output's. This budgets 16 and 96, chosen for the larger temporaries before 2.9. An unknown
    function counts as separate z, and unknown free memory gives one.
    """
    from nnunetv2.preprocessing.resampling.default_resampling import ANISO_THRESHOLD, determine_do_sep_z_and_axis

    settings = getattr(configuration, "configuration", {})
    separate = True
    if settings.get("resampling_fn_probabilities") == "resample_data_or_seg_to_shape":
        kwargs = settings["resampling_fn_probabilities_kwargs"]
        separate, _ = determine_do_sep_z_and_axis(
            kwargs.get("force_separate_z", False),
            source_spacing,
            target_spacing,
            kwargs.get("separate_z_anisotropy_threshold", ANISO_THRESHOLD),
        )
    return int(max(1, min(EXPORT_THREADS, free_memory() // 4 // ((96 if separate else 16) * max(voxels, 1)))))


def resampled_channels(logits, resample, threads=1):
    """Each channel resampled, in channel order, `threads` at a time.

    nnU-Net resamples a channel on one core, which was most of a 41-channel export.
    scipy releases the GIL, so threads run in parallel; at most one window of
    channels is in flight, and the order keeps the caller's result exact.
    """

    def one(channel):
        return np.asarray(resample(logits[channel : channel + 1]), dtype=np.float32)[0]

    with ThreadPoolExecutor(threads) as pool:
        for start in range(0, len(logits), threads):
            yield from pool.map(one, range(start, min(start + threads, len(logits))))


def full_size_labels(logits, resample, properties, transpose_backward, threads=1, probability=False):
    """nnU-Net's export, a few channels at a time.

    Upstream resamples all channels together, which takes tens of GB for 41 channels on a
    large CT. The result is the same, because the argmax needs only a running best.

    With `probability`, for a network of background and one label, this also gives that label's softmax where
    it wins, and 0 elsewhere. Of two channels it is the logistic of their difference, so the running best is
    enough for it too, and its array takes the result.
    """
    if probability and len(logits) != 2:
        raise ValueError("Only a network of background and one label gives one probability")
    shape = properties["shape_after_cropping_and_before_resampling"]
    best = np.full(shape, -np.inf, dtype=np.float32)
    labels = np.zeros(shape, dtype=np.uint8)
    for channel, values in enumerate(resampled_channels(logits, resample, threads)):
        winners = values > best
        labels[winners] = channel
        if probability and channel:
            chances = expit(values[winners].astype(np.float64) - best[winners])
            best.fill(0)
            best[winners] = chances
        else:
            best[winners] = values[winners]
    del values, winners

    def uncropped(cropped):
        restored = np.zeros(properties["shape_before_cropping"], dtype=cropped.dtype)
        restored[tuple(slice(*limits) for limits in properties["bbox_used_for_cropping"])] = cropped
        return restored.transpose(transpose_backward)

    return (uncropped(labels), uncropped(best)) if probability else uncropped(labels)


def region_labels(logits, resample, properties, transpose_backward, order, above_half, threads=1):
    """nnU-Net's export for a region-based model, a few channels at a time.

    A voxel takes the value of the last region, in output order, that above_half marks.
    """
    shape = properties["shape_after_cropping_and_before_resampling"]
    labels = np.zeros(shape, dtype=np.uint8)
    for value, values in zip(order, resampled_channels(logits, resample, threads)):
        labels[above_half(values)] = value
    restored = np.zeros(properties["shape_before_cropping"], dtype=np.uint8)
    restored[tuple(slice(*limits) for limits in properties["bbox_used_for_cropping"])] = labels
    return restored.transpose(transpose_backward)


def check_labels(model, labels, has_regions, regions_class_order):
    """Refuse a dataset.json whose labels are not the pinned ones in the pinned order.

    A wrong order would silently mislabel anatomy.
    """
    if has_regions:
        # JSON object order is the output order, so this pins which output is which region.
        names = tuple(name for name in labels if name != "background")
        order = [int(value) for value in regions_class_order]
        if names != model.dataset_labels or order != list(range(1, len(names) + 1)):
            raise RuntimeError(f"{model.name} labels do not match the pinned list")
        if model.vote:
            raise RuntimeError(f"{model.name} is region-based, which this worker does not vote on")
        return
    expected = model.dataset_labels or model.labels
    if model.label_values:
        # A helper with many labels, of which only these are read.
        if [labels.get(name) for name in expected] != list(model.label_values):
            raise RuntimeError(f"{model.name} labels do not match the pinned list")
        return
    named = sorted((value, name) for name, value in labels.items() if value)
    if tuple(name for _, name in named) != expected or [value for value, _ in named] != list(range(1, len(model.labels) + 1)):
        raise RuntimeError(f"{model.name} labels do not match the pinned list")


def fold_weights(model, model_folder):
    """Each fold's checkpoint in turn, loaded only when asked for, so folds are never all in memory at once."""
    from nnunetv2.utilities.serialization import torch_load_restricted

    for fold in model.folds:
        # A pickle, checked against its pin before this child started. This, nnU-Net's own loader for old
        # checkpoints, rebuilds only tensors, plain data and NumPy scalars, and refuses a file that asks for more.
        checkpoint = torch_load_restricted(str(Path(model_folder) / f"fold_{fold}" / model.checkpoint), map_location="cpu")
        kept = {key: checkpoint.get(key) for key in ("network_weights", "trainer_name", "init_args", "inference_allowed_mirroring_axes")}
        del checkpoint
        yield kept


def initialize(predictor, model, model_folder, first):
    """As initialize_from_trained_model_folder, with the registry's stock trainer building the network.

    Upstream looks the checkpoint's trainer up by name, and a trainer nnU-Net lacks would fail.
    """
    from nnunetv2.utilities.find_objects import recursive_find_trainer_class_by_name
    from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    dataset_json = json.loads((Path(model_folder) / "dataset.json").read_text())
    plans = PlansManager(json.loads((Path(model_folder) / "plans.json").read_text()))
    configuration = plans.get_configuration(first["init_args"]["configuration"])
    network = recursive_find_trainer_class_by_name(model.trainer).build_network_architecture(
        plans,
        configuration,
        determine_num_input_channels(plans, configuration, dataset_json),
        plans.get_label_manager(dataset_json).num_segmentation_heads,
        enable_deep_supervision=False,
    )
    network.load_state_dict(first["network_weights"])
    predictor.manual_initialization(
        network, plans, configuration, [first["network_weights"]], dataset_json, first["trainer_name"], first["inference_allowed_mirroring_axes"]
    )


def predict(model, model_folder, image, spacing, device, step=lambda _: None, probability=False):
    """Labels and the PyTorch version, with full_size_labels' probability between them when asked for."""
    import torch
    from nnunetv2.inference.data_iterators import PreprocessAdapterFromNpy
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    selected = torch.device("cpu") if device == "cpu" else torch.device("cuda", int(device.partition(":")[2] or 0))
    predictor = nnUNetPredictor(tile_step_size=model.tile_step_size, use_gaussian=True, use_mirroring=model.mirror, device=selected, allow_tqdm=False)
    if model.trainer:
        weights = fold_weights(model, model_folder)
        initialize(predictor, model, model_folder, next(weights))
        if not model.vote:
            predictor.list_of_parameters += [fold["network_weights"] for fold in weights]
    else:
        predictor.initialize_from_trained_model_folder(str(model_folder), use_folds=model.folds, checkpoint_name=model.checkpoint)
        weights = iter(())
    manager = predictor.label_manager
    check_labels(model, predictor.dataset_json["labels"], manager.has_regions, manager.regions_class_order)
    if probability and (model.vote or manager.has_regions):
        raise RuntimeError(f"{model.name} votes or is region-based, so its label has no single probability")
    plans, configuration = predictor.plans_manager, predictor.configuration_manager
    step("preparing the scan")
    adapter = PreprocessAdapterFromNpy([image], None, [{"spacing": spacing}], None, plans, predictor.dataset_json, configuration)
    prepared = next(adapter)
    properties = prepared["data_properties"]
    # Upstream runs each fold through this once, so counting calls shows a long run is moving.
    sliding_window, folds_started = predictor.predict_sliding_window_return_logits, []

    def counted(data):
        folds_started.append(None)
        step(f"fold {len(folds_started)} of {len(model.folds)}")
        return sliding_window(data)

    predictor.predict_sliding_window_return_logits = counted
    shape = properties["shape_after_cropping_and_before_resampling"]
    target = [spacing[axis] for axis in plans.transpose_forward]

    def resample(channel):
        return configuration.resampling_fn_probabilities(channel, shape, configuration.spacing, target)

    def above_half(values):
        # nnU-Net's own rule, on float32: sigmoid(x) > 0.5 and x > 0 differ for tiny half-precision logits.
        return (torch.sigmoid(torch.from_numpy(values)) > 0.5).numpy()

    def export(logits):
        # Measured when the logits are already held, so the budget leaves room for them.
        threads = export_threads(configuration, configuration.spacing, target, int(np.prod(shape)))
        if manager.has_regions:
            return region_labels(logits, resample, properties, plans.transpose_backward, manager.regions_class_order, above_half, threads)
        return full_size_labels(logits, resample, properties, plans.transpose_backward, threads, probability)

    if not model.vote:
        logits = predictor.predict_logits_from_preprocessed_data(prepared["data"]).cpu()
        del prepared
        step("saving the masks")
        exported = export(logits)
        return (*exported, torch.__version__) if probability else (exported, torch.__version__)
    # As the Spinal Cord Toolbox: each fold's own mask, then the voxels more than half the folds mark.
    votes = None
    for fold in range(len(model.folds)):
        if fold:
            predictor.list_of_parameters = [next(weights)["network_weights"]]
        labels = export(predictor.predict_logits_from_preprocessed_data(prepared["data"]).cpu())
        predictor.list_of_parameters = []
        if votes is None:
            votes = np.zeros((len(model.labels), *labels.shape), dtype=np.uint8)
        for value, count in enumerate(votes, 1):
            count += labels == value
    del prepared
    step("saving the masks")
    labels = np.zeros(votes.shape[1:], dtype=np.uint8)
    for value, count in enumerate(votes, 1):
        labels[count > len(model.folds) / 2] = value
    return labels, torch.__version__


def run(model, model_folder, image, spacing, device, step=lambda _: None):
    """Labels, the PyTorch version, and a probability: CAS-Net's in uint8, a scored model's in float32, or None."""
    if model.engine == "cas_net":
        from . import cas_net  # Imports PyTorch, which only this child may do.

        return cas_net.predict(model, model_folder, image, spacing, device, step)
    if model.candidate_scores:
        labels, probability, torch_version = predict(model, model_folder, image, spacing, device, step, probability=True)
        return labels, torch_version, probability
    return *predict(model, model_folder, image, spacing, device, step), None


def liver_box(model, reference, affine, args, step):
    """The box around the liver as slices, and the report's record of it (scan3d/liver_crop.py)."""
    finder = MODELS[model.crop]
    step("finding the liver")

    def network(image, spacing):
        return predict(finder, args.crop_folder, image, spacing, args.device, lambda text: step(f"finding the liver, {text}"))[0]

    try:
        bounds, volume, warnings = liver_crop.crop(reference, affine, model.crop_padding["all"], network, *finder.label_values)
    except liver_crop.Unusable as error:
        # Only this: PyTorch's out-of-memory error is a RuntimeError and keeps its own failure text.
        args.report.write_text(json.dumps({"error": str(error)}))
        raise SystemExit(1) from error
    return tuple(slice(*limits) for limits in bounds), {"crop": {"model": finder.id, "liver_ml": round(volume, 1), "box": bounds}, "warnings": warnings}


def one_pass(model, reference, affine, args, step):
    """Labels on the reference grid, in the image's voxel order, the PyTorch version, and the report's record of a liver crop or of scores."""
    source, box, record = reference, (), {}
    if model.crop and not args.crop_folder:
        raise RuntimeError(f"{model.name} needs --crop-folder")
    cord = model.crop and MODELS[model.crop].engine == "sc_crop"
    if cord:
        from . import sc_crop  # Imports onnxruntime, which only this child may do.

        step("finding the spinal cord")
        try:
            box = tuple(slice(*bounds) for bounds in sc_crop.crop_box(reference, args.crop_folder, model.crop_padding))
        except RuntimeError as error:
            # No cord found, or a scan or install the search cannot use: a sentence the reader can act on.
            args.report.write_text(json.dumps({"error": str(error)}))
            raise SystemExit(1) from error
        # As upstream, the model sees only the box. Upstream first saves the crop in the file's integer type,
        # which rounds a scaled image and, when it has negative values, leaves nnU-Net's nonzero crop no exact
        # zeros; these are the file's own values, so zero margins are still cropped.
        source = reference.slicer[box]
    elif model.crop:
        box, record = liver_box(model, reference, affine, args, step)
        # Upstream saves its crop as whole Hounsfield units.
        source = nib.Nifti1Image(np.asanyarray(reference.dataobj)[box].astype(np.int32), affine)
    image, spacing, back = model_input(source, affine, model.axes, header_lengths(source, affine) if model.header_spacing else None)
    if cord:
        # The toolbox writes the crop with a new affine, which resets the zooms to its column norms; the
        # file's own zooms survive only a crop at the origin of an image already in the model's axes.
        kept = not any(part.start for part in box) and np.array_equal(orientations.io_orientation(affine), orientations.axcodes2ornt(tuple(model.axes)))
        spacing = toolbox_spacing(reference.header.get_zooms()[2::-1] if kept else spacing)
    elif model.crop:
        # nnU-Net's reader takes the crop's spacing from its header, which holds float32.
        spacing = [float(np.float32(size)) for size in spacing]
    if model.skull_strip:
        if not args.skull_strip_folder:
            raise RuntimeError(f"{model.name} needs --skull-strip-folder")
        # The registry gives both models the same voxel order, so the mask fits this array as it is.
        brain, _, _ = run(MODELS[model.skull_strip], args.skull_strip_folder, image, spacing, args.device, lambda text: step(f"removing the skull, {text}"))
        image = skull_stripped(image, brain)
    labels, torch_version, probability = run(model, args.model_folder, image, spacing, args.device, step)
    labels = native_labels(labels, back)
    if box:
        full = np.zeros(reference.shape, dtype=np.uint8)
        full[box] = labels
        labels = full
    if args.probability and probability is not None:
        # Saved like a mask, on the reference grid; Grow branch reads it, and nothing else does.
        full = np.zeros(reference.shape, dtype=np.uint8)
        full[box] = native_labels(probability, back)
        _save_mask(full, reference, args.probability)
        del full, probability
    elif model.candidate_scores:
        # Back to the scan as the mask goes, so each value stays with its voxel. Such a model has no crop.
        record = {**record, "candidate_scores": panther.candidate_scores(labels == 1, native_labels(probability, back))}
    return labels, torch_version, record


def two_passes(model, reference, args, step):
    """TotalSpineSeg's two networks around its own grids and numbering (scan3d/totalspineseg.py)."""
    if not args.step1_folder:
        raise RuntimeError(f"{model.name} needs --step1-folder")
    from . import totalspineseg  # Imports SimpleITK, which only this child needs.

    versions = []

    def network(part, folder, words):
        def labels(image, spacing):
            found, version = predict(part, folder, image, spacing, args.device, lambda text: step(f"{words}, {text}"))
            versions.append(version)
            return found

        return labels

    # Beside the report, never in the output folder, whose every NIfTI is read as a mask.
    with tempfile.TemporaryDirectory(prefix="totalspineseg-", dir=args.report.parent) as scratch:
        try:
            labels = totalspineseg.segment(
                reference,
                network(MODELS[model.step1], args.step1_folder, "first pass"),
                network(model, args.model_folder, "second pass"),
                Path(scratch),
                step,
            )
        except totalspineseg.Unusable as error:
            # Only this: PyTorch's out-of-memory error is a RuntimeError and keeps its own failure text.
            args.report.write_text(json.dumps({"error": str(error)}))
            raise SystemExit(1) from error
    return labels, versions[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", dest="image", type=Path, required=True)
    parser.add_argument("-o", dest="output", type=Path, required=True)
    parser.add_argument("--task", required=True, choices=sorted(MODELS))
    parser.add_argument("--model-folder", type=Path, required=True)
    parser.add_argument("--skull-strip-folder", type=Path, help="The folder of the model named by the model's skull_strip")
    parser.add_argument("--crop-folder", type=Path, help="The folder of the helper named by the model's crop")
    parser.add_argument("--step1-folder", type=Path, help="The folder of the model named by the model's step1")
    parser.add_argument("--device", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--progress", type=Path, help="A file that always holds the current step, for the parent to show")
    parser.add_argument("--probability", type=Path, help="Where CAS-Net saves its uint8 lumen probability on the reference grid")
    args = parser.parse_args()
    model = MODELS[args.task]
    started = time.monotonic()

    def step(text):
        if args.progress:
            pending = args.progress.with_name(args.progress.name + ".tmp")
            pending.write_text(text)
            os.replace(pending, args.progress)

    reference, affine = _image(args.image)
    record = {}
    if model.step1:
        labels, torch_version = two_passes(model, reference, args, step)
    else:
        labels, torch_version, record = one_pass(model, reference, affine, args, step)
    values = model.label_values or range(1, len(model.labels) + 1)
    for value, name in zip(values, model.labels):
        mask = without_small_pieces(largest_piece(labels == value, model.keep_largest), model.smallest_piece)
        _save_mask(mask, reference, args.output / f"{name}.nii.gz")
    report = {
        "device": "cpu" if args.device == "cpu" else "gpu",
        "fast": False,
        "fastest": False,
        "save_lowres": False,
        "torch_version": torch_version,
        "nnunetv2_version": metadata.version("nnunetv2") if model.engine == "nnunet" else None,
        "runtime_seconds": round(time.monotonic() - started, 3),
        "classes": {str(value): name for value, name in zip(values, model.labels)},
        **record,
    }
    if model.shape_filter:
        # Upstream deletes the mask when this says so. Here it is already saved whole, and this is only recorded.
        report["shape_filter"] = panther.shape_filter(mask, np.linalg.norm(affine[:3, :3], axis=0))
    args.report.write_text(json.dumps(report))


if __name__ == "__main__":
    main()
