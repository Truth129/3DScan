"""PANTHER's lesion candidates: opt-in, all of them kept apart on the scan's own grid, and exactly what nnU-Net itself gives."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient
import nibabel as nib
import numpy as np
import pytest
from scipy import ndimage as ndi
import SimpleITK as sitk

from scan3d import nnunet_models, nnunet_worker, panther, reports, segmentation
from scan3d.acquisition import PROFILE_IDS
from scan3d.api import create_app
from scan3d.config import Settings
from scan3d.segmentation_options import normalize_options, segmentation_catalog, task_ids
from scripts import download_segmentation_model as download

ID = "panther_lesion_candidates"
SEGMENT = f"{ID}:lesion_candidates"
MODEL = nnunet_models.MODELS[ID]


@pytest.fixture
def installed(tmp_path, monkeypatch):
    """The real entry with small stand-in files, fetched by the real script from a stand-in server."""
    monkeypatch.setenv("SCAN3D_SEGMENTATION_MODELS", str(tmp_path / "models"))
    served = {MODEL.url + name: f"stand-in {name}".encode() for name in MODEL.files}
    model = replace(MODEL, files={name: hashlib.sha256(served[MODEL.url + name]).hexdigest() for name in MODEL.files})
    monkeypatch.setitem(nnunet_models.MODELS, ID, model)

    class Response:
        status_code = 200

        def __init__(self, url, **_):
            self.content = served[url]

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, _):
            yield self.content

    monkeypatch.setattr(download.requests, "get", Response)
    monkeypatch.setattr(sys, "argv", ["download", ID])
    assert not nnunet_models.installed(model)
    download.main()
    assert nnunet_models.installed(model)
    return model


def test_every_file_is_pinned_at_one_revision_and_ct_alone_offers_it():
    assert MODEL.url == "https://huggingface.co/jehb4ik/PANTHER-FLARE2026/resolve/6fdd8480c46bd7b31b037baab0bb357f7716beb6/"
    # The published SHA-256 of each fold's file on the hub.
    published = ("ff1933d2", "99793e41", "df43ebc9", "0c845aa3", "4c2980c8")
    assert [MODEL.files[f"fold_{fold}/checkpoint_final.pth"][:8] for fold in range(5)] == list(published)
    assert all(re.fullmatch("[0-9a-f]{64}", digest) for digest in MODEL.files.values())
    assert ID in task_ids("CT") and ID not in task_ids("MR")
    # Upstream's settings: five folds averaged, no mirroring, a 0.7 step.
    assert (MODEL.folds, MODEL.mirror, MODEL.vote, MODEL.tile_step_size) == ((0, 1, 2, 3, 4), False, False, 0.7)
    # Nothing drops a small candidate. The recorded shape filter describes one mask.
    assert not MODEL.smallest_piece and not MODEL.keep_largest and len(MODEL.labels) == 1


def test_it_never_runs_unless_someone_picks_it_alone(installed):
    for profile in PROFILE_IDS:
        for options in (None, {}):
            assert ID not in normalize_options(profile, options)["tasks"]
    assert segmentation_catalog("CT")["defaults"]["task"] != ID
    assert normalize_options("other", {"tasks": [ID]})["tasks"] == [ID]
    with pytest.raises(ValueError, match="PANTHER runs on its own"):
        normalize_options("other", {"tasks": ["total", ID]})
    others = [model for model in nnunet_models.MODELS.values() if model.id != ID]
    assert not any(ID in (part.id for part in nnunet_models.required(model)) for model in others)
    for report in reports._definitions().values():
        assert ID not in report.recipe and ID not in {need.task for need in report.needs}


def test_the_task_and_its_segment_are_named_as_candidates(installed):
    entry = next(item for item in segmentation_catalog("CT")["tasks"] if item["id"] == ID)
    assert entry["available"] and entry["label"] == "Lesion candidates (PANTHER)" == segmentation._structure_name("lesion_candidates", ID)
    for fact in ("Research use only, non-commercial", "about 70% of healthy scans", "no external validation was found"):
        assert fact in entry["description"]
    assert MODEL.license.startswith("Non-commercial") and "CC BY-NC 4.0" in MODEL.license
    # A search of the whole body, so its candidates never sit under one organ's heading.
    assert segmentation._appearance("lesion_candidates", ID)[0] == entry["group"] == "Body"


def run_worker(tmp_path, monkeypatch):
    # CI installs no nnU-Net, whose version the report names.
    monkeypatch.setattr(nnunet_worker, "metadata", SimpleNamespace(version=lambda _: "test"))
    arguments = f"-i {tmp_path}/image.nii.gz -o {tmp_path} --task {ID} --model-folder model --device cpu --report {tmp_path}/report.json"
    monkeypatch.setattr(sys, "argv", ["worker", *arguments.split()])
    nnunet_worker.main()


GRIDS = {
    "oblique and anisotropic": [[-0.69, 0.12, 0.35, 34.0], [-0.11, -0.69, 0.52, -71.0], [0.06, 0.07, 4.95, 14.0]],
    "reflected": [[0.7, 0.0, 0.0, -20.0], [0.0, 0.9, 0.0, 5.0], [0.0, 0.0, -2.5, 90.0]],
    "sagittal": [[0.0, 0.0, 3.0, -40.0], [-0.8, 0.0, 0.0, 60.0], [0.0, -0.8, 0.0, 70.0]],
    "sheared": [[-0.7, -0.15, 0.0, 34.0], [0.0, 0.8, 0.9, -71.0], [0.0, 0.1, 2.4, 14.0]],
}


@pytest.mark.parametrize("grid", GRIDS)
def test_candidates_return_voxel_for_voxel_on_the_scans_own_grid(tmp_path, monkeypatch, grid):
    affine = np.array([*GRIDS[grid], [0.0, 0.0, 0.0, 1.0]])
    shape = (7, 8, 9)
    # Every value once, so each voxel of the network's input can be traced back to its place in the patient.
    values = (np.random.default_rng(5).permutation(np.prod(shape)).reshape(shape) * 3 - 700).astype(np.int16)
    nib.save(nib.Nifti1Image(values, affine), tmp_path / "image.nii.gz")
    stored = nib.load(tmp_path / "image.nii.gz").affine
    seen = []

    def predict(model, folder, image, spacing, device, step):
        seen.append((image[0], spacing))
        return (image[0] > 400).astype(np.uint8), "test"

    monkeypatch.setattr(nnunet_worker, "predict", predict)
    run_worker(tmp_path, monkeypatch)
    mask = nib.load(tmp_path / "lesion_candidates.nii.gz")
    assert np.array_equal(np.asarray(mask.dataobj), values > 400) and np.array_equal(mask.affine, stored)
    # The network's axes run foot to head, then back to front, then right to left, whatever the file's order.
    array, spacing = seen[0]
    where = {float(value): stored[:3, :3] @ index + stored[:3, 3] for index, value in np.ndenumerate(values)}
    world = np.array([[[where[float(value)] for value in row] for row in plane] for plane in array])
    steps = [np.diff(world, axis=axis).reshape(-1, 3).mean(0) for axis in range(3)]
    assert steps[0][2] > 0 and steps[1][1] > 0 and steps[2][0] < 0
    np.testing.assert_allclose([np.linalg.norm(step) for step in steps], spacing, rtol=1e-5)


@pytest.mark.parametrize("degrees", [0, 7, 19])
def test_the_network_gets_the_spacing_upstreams_reader_gives(tmp_path, monkeypatch, degrees):
    """46 slices of 2.5 mm are 57.5 of the network's 2 mm ones, so a last-digit difference moves nnU-Net's rounded grid."""
    turn, tilt = np.deg2rad(degrees), np.deg2rad(degrees / 2)
    about_x = np.array([[1, 0, 0], [0, np.cos(turn), -np.sin(turn)], [0, np.sin(turn), np.cos(turn)]])
    about_z = np.array([[np.cos(tilt), -np.sin(tilt), 0], [np.sin(tilt), np.cos(tilt), 0], [0, 0, 1]])
    affine = np.eye(4)
    affine[:3, :3] = about_x @ about_z @ np.diag([-0.6, 0.6, 2.5])
    image = nib.Nifti1Image(np.zeros((5, 6, 46), np.int16), affine)
    image.set_qform(affine, 1)
    # dcm2niix's oblique affines miss the header by about this much, from the decimals DICOM keeps of a direction.
    image.set_sform(affine @ np.diag([1, 1, 1 - 1.5e-5, 1]), 1)
    nib.save(image, tmp_path / "image.nii.gz")
    seen = []
    monkeypatch.setattr(
        nnunet_worker, "predict", lambda model, folder, image, spacing, *_: (seen.append(spacing), (np.zeros(image.shape[1:], np.uint8), "test"))[1]
    )
    run_worker(tmp_path, monkeypatch)
    assert seen == [list(sitk.ReadImage(str(tmp_path / "image.nii.gz")).GetSpacing())[::-1]]


def through_the_worker(tmp_path, monkeypatch, mask, affine):
    """The real worker around a network that marks exactly mask: the saved mask and the report."""
    nib.save(nib.Nifti1Image(mask.astype(np.int16), affine), tmp_path / "image.nii.gz")
    monkeypatch.setattr(nnunet_worker, "predict", lambda model, folder, image, *_: (image[0].astype(np.uint8), "test"))
    run_worker(tmp_path, monkeypatch)
    return np.asarray(nib.load(tmp_path / "lesion_candidates.nii.gz").dataobj) > 0, json.loads((tmp_path / "report.json").read_text())


def ball(centre, radius, shape=(60, 50, 40), spacing=(0.8, 0.8, 2.5)):
    grid = np.indices(shape)
    return sum(((grid[axis] - centre[axis]) * spacing[axis]) ** 2 for axis in range(3)) <= radius**2


# Squared distances read from upstream's own apply_maha_gate, run unmodified on these masks.
SHAPES = {
    "one 11 mm ball": (ball((20, 25, 20), 5.5), 0.7772070413522046),
    "two balls": (ball((20, 25, 20), 5.5) | ball((45, 12, 8), 3.5), 1.6013732643174816),
    "one 36 mm ball": (ball((30, 25, 20), 18), 22.371127347866246),
    "cut by two scan edges": (ball((0, 25, 39), 6), 1.8353999002798418),
}


@pytest.mark.parametrize("name", SHAPES)
def test_the_healthy_pattern_is_upstreams_own_distance_in_any_voxel_order(name):
    mask, expected = SHAPES[name]
    assert panther.healthy_distance(mask, (0.8, 0.8, 2.5)) == pytest.approx(expected, rel=1e-5)
    turned = mask.transpose(2, 0, 1)[::-1, :, ::-1]
    assert panther.healthy_distance(turned, (2.5, 0.8, 0.8)) == pytest.approx(expected, rel=1e-5)
    assert panther.healthy_distance(np.zeros((4, 5, 6), bool), (1, 1, 1)) is None


@pytest.mark.parametrize(("name", "deletes"), [("one 11 mm ball", True), ("one 36 mm ball", False), ("nothing", False)])
def test_the_shape_filter_is_recorded_and_the_mask_stays_whole(tmp_path, monkeypatch, name, deletes):
    mask = SHAPES[name][0] if name in SHAPES else np.zeros((60, 50, 40), bool)
    found, report = through_the_worker(tmp_path, monkeypatch, mask, np.diag([-0.8, 0.8, 2.5, 1.0]))
    assert np.array_equal(found, mask)
    expected = {"distance": SHAPES[name][1] if name in SHAPES else None, "limit": 7.0, "upstream_would_delete": deletes}
    assert report["shape_filter"] == pytest.approx(expected, rel=1e-5)


def test_neighbouring_and_single_voxel_candidates_stay_separate(tmp_path, monkeypatch):
    mask = np.zeros((12, 13, 14), bool)
    mask[2:5, 2:5, 2:5] = mask[6:9, 2:5, 2:5] = True  # One empty voxel apart.
    mask[9:11, 5:7, 5:7] = True  # Touches the second only at a corner.
    mask[1, 11, 12] = mask[11, 12, 13] = True  # One voxel each, the last in the scan's corner.
    found, _ = through_the_worker(tmp_path, monkeypatch, mask, np.array([*GRIDS["sheared"], [0.0, 0.0, 0.0, 1.0]]))
    pieces, count = ndi.label(found)  # As the Refine tab splits a segment: only voxels sharing a face join.
    assert np.array_equal(found, mask) and count == 5 and sorted(np.bincount(pieces.ravel())[1:]) == [1, 1, 8, 27, 27]


WOULD_DELETE = {"distance": 1.6, "limit": 7.0, "upstream_would_delete": True}


def stand_in_worker(marked):
    """The child process, replaced: it writes the mask and report the real worker would."""

    class Worker:
        pid = None  # Completed in-process fixture; no native worker to sample.
        returncode = 0

        def __init__(self, command, **_):
            assert command[command.index("--task") + 1] == ID
            source = nib.load(command[command.index("-i") + 1])
            mask = np.zeros(source.shape, np.uint8)
            if marked:
                mask[20:24, 20:24, 30:33] = mask[50:53, 40:43, 60:62] = 1
            nib.save(nib.Nifti1Image(mask, source.affine), Path(command[command.index("-o") + 1]) / "lesion_candidates.nii.gz")
            report = {"device": "cpu", "classes": {"1": "lesion_candidates"}, "shape_filter": WOULD_DELETE}
            Path(command[command.index("--report") + 1]).write_text(json.dumps(report))

        def poll(self):
            return 0

    return Worker


def finished(http, response):
    assert response.status_code == 200, response.text
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        job = http.get(f"/api/jobs/{response.json()['id']}").json()
        if job["status"] not in ("queued", "running"):
            return job
        time.sleep(0.05)
    pytest.fail("The job did not finish")


@pytest.fixture
def workbench(tmp_path, monkeypatch, installed):
    monkeypatch.setattr(segmentation, "_resolve_device", lambda *_: {"selected_device": "cpu", "torch": "test"})
    with TestClient(create_app(Settings(tmp_path / "data", (tmp_path,), web_dir=tmp_path / "dist")), base_url="http://127.0.0.1") as http:
        case = http.post("/api/cases/demo").json()
        yield http, f"/api/cases/{case['id']}", case["active_revision_id"]


def test_a_reader_can_remove_one_candidate_and_the_rest_outlive_a_whole_body_run(workbench, monkeypatch):
    http, prefix, start = workbench
    service = http.app.state.service
    monkeypatch.setattr(segmentation.subprocess, "Popen", stand_in_worker(marked=True))
    job = finished(http, http.post(f"{prefix}/segment", json={"revision_id": start, "task": ID}))
    assert job["status"] == "completed", job

    def candidates(revision_id):
        revision = service.store.revision(prefix.rpartition("/")[2], revision_id)
        segment = next(item for item in revision["structures"] if item["id"] == SEGMENT)
        pieces, _ = ndi.label(np.asarray(nib.load(segment["mask_file"]).dataobj))
        return revision, segment, sorted(np.bincount(pieces.ravel())[1:].tolist())

    revision, segment, sizes = candidates(job["revision_id"])
    assert segment["name"] == "Lesion candidates (PANTHER)" and sizes == [18, 48]
    # The filter would delete this mask upstream. The run records that and keeps every candidate, with no note to read.
    (task,) = revision["inference_manifest"]["tasks"]
    assert task["shape_filter"] == WOULD_DELETE and "PANTHER" not in " ".join([*revision["qc"], *segment["qc"]])
    # The Refine tab's Remove component at seed: a click inside one candidate, in patient millimetres.
    seed = {"type": "remove_component", "seed_ras": [3 * 51 - 120, 3 * 41 - 120, 3 * 60 - 168]}
    job = finished(http, http.post(f"{prefix}/refinements", json={"revision_id": job["revision_id"], "structure_id": SEGMENT, "operation": seed}))
    assert job["status"] == "completed" and candidates(job["revision_id"])[2] == [48]

    def whole_body(ct_path, output_dir, *_, options=None, **__):
        source = nib.load(ct_path)
        run = Path(output_dir) / "run-1"
        run.mkdir(parents=True)
        mask = np.zeros(source.shape, np.uint8)
        mask[10:40, 10:40, 20:50] = 1
        nib.save(nib.Nifti1Image(mask, source.affine), run / "liver.nii.gz")
        manifest = {"engine": "TotalSegmentator", "run_id": run.name, "options": options, "qc": [], "tasks": [], "model_fingerprint": {"digest": "x"}}
        (Path(output_dir) / "inference.json").write_text(json.dumps(manifest))
        return [
            {"id": "total:liver", "name": "Liver", "task": "total", "group": "Abdominal organs", "color": "#d88a72", "mask_file": str(run / "liver.nii.gz")}
        ]

    # Whole body next, to see which organ a candidate is in.
    monkeypatch.setattr(segmentation, "segment", whole_body)
    job = finished(http, http.post(f"{prefix}/segment", json={"revision_id": job["revision_id"], "task": "total"}))
    assert job["status"] == "completed" and candidates(job["revision_id"])[2] == [48]


def test_an_empty_result_says_only_that_the_model_marked_nothing(workbench, monkeypatch):
    http, prefix, start = workbench
    monkeypatch.setattr(segmentation.subprocess, "Popen", stand_in_worker(marked=False))
    job = finished(http, http.post(f"{prefix}/segment", json={"revision_id": start, "task": ID}))
    assert job["error"] == "PANTHER marked nothing in this scan." and http.get(prefix).json()["active_revision_id"] == start


PLANS = {
    "dataset_name": "Dataset500_FLAREPanCancer",
    "plans_name": "nnUNetPlans_tr",
    "original_median_spacing_after_transp": [2.5, 0.78, 0.78],
    "original_median_shape_after_transp": [132, 512, 512],
    "image_reader_writer": "SimpleITKIO",
    "transpose_forward": [0, 1, 2],
    "transpose_backward": [0, 1, 2],
    "experiment_planner_used": "ExperimentPlanner",
    "label_manager": "LabelManager",
    "foreground_intensity_properties_per_channel": {
        "0": {"max": 20141.0, "mean": 16.36, "median": 53.0, "min": -1741.0, "percentile_00_5": -838.0, "percentile_99_5": 579.0, "std": 189.41}
    },
}


@pytest.fixture
def small_model(tmp_path, monkeypatch):
    """A two-fold folder with PANTHER's plans, resampler and unknown trainer, around a tiny random network."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("nnunetv2", reason="CI installs no nnU-Net")
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    resampling = {"is_seg": False, "force_separate_z": None, "num_threads": 8}
    architecture = {
        "n_stages": 2,
        "features_per_stage": [4, 8],
        "conv_op": "torch.nn.modules.conv.Conv3d",
        "kernel_sizes": [[3, 3, 3]] * 2,
        "strides": [[1, 1, 1], [2, 2, 2]],
        "n_conv_per_stage": [1, 1],
        "n_conv_per_stage_decoder": [1],
        "conv_bias": True,
        "norm_op": "torch.nn.modules.instancenorm.InstanceNorm3d",
        "norm_op_kwargs": {"eps": 1e-05, "affine": True},
        "dropout_op": None,
        "dropout_op_kwargs": None,
        "nonlin": "torch.nn.LeakyReLU",
        "nonlin_kwargs": {"inplace": True},
    }
    configuration = {
        "data_identifier": "nnUNetPlans_tr_3d_fullres",
        "preprocessor_name": "DefaultPreprocessor",
        "batch_size": 2,
        "patch_size": [16, 24, 24],
        "median_image_size_in_voxels": [140.0, 259.0, 261.0],
        "spacing": [2.0, 1.5, 1.5],
        "normalization_schemes": ["CTNormalization"],
        "use_mask_for_norm": [False],
        "resampling_fn_data": "resample_torch_fornnunet",
        "resampling_fn_seg": "resample_torch_fornnunet",
        "resampling_fn_data_kwargs": resampling,
        "resampling_fn_seg_kwargs": {**resampling, "is_seg": True},
        "resampling_fn_probabilities": "resample_torch_fornnunet",
        "resampling_fn_probabilities_kwargs": resampling,
        "architecture": {
            "network_class_name": "dynamic_network_architectures.architectures.unet.PlainConvUNet",
            "arch_kwargs": architecture,
            "_kw_requires_import": ["conv_op", "norm_op", "dropout_op", "nonlin"],
        },
        "batch_dice": False,
    }
    plans, trainer = {**PLANS, "configurations": {"3d_fullres": configuration}}, "nnUNetTrainer_Epoch5000_Lr1e3"
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "plans.json").write_text(json.dumps(plans))
    (folder / "dataset.json").write_text(
        json.dumps({"channel_names": {"0": "CT"}, "labels": {"background": 0, "lesion": 1}, "numTraining": 1, "file_ending": ".nii.gz"})
    )
    manager = PlansManager(plans)
    for fold in (0, 1):
        torch.manual_seed(fold)
        network = nnUNetTrainer.build_network_architecture(manager, manager.get_configuration("3d_fullres"), 1, 2, enable_deep_supervision=False)
        path = folder / f"fold_{fold}" / "checkpoint_final.pth"
        path.parent.mkdir()
        saved = {
            "network_weights": network.state_dict(),
            "trainer_name": trainer,
            "init_args": {"configuration": "3d_fullres"},
            "inference_allowed_mirroring_axes": (0, 1, 2),
        }
        torch.save(saved, path)
    # As upstream's image does: a stand-in class under the trainer's name, so nnU-Net can load the folder.
    (tmp_path / "trainers").mkdir()
    (tmp_path / "trainers" / f"{trainer}.py").write_text(
        f"from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer\n\n\nclass {trainer}(nnUNetTrainer):\n    pass\n"
    )
    monkeypatch.setenv("nnUNet_extTrainer", str(tmp_path / "trainers"))
    return folder


# Thick slices resample in plane and then by nearest slice; the others in one trilinear step.
@pytest.mark.parametrize("spacing", [(5.0, 0.8, 0.8), (2.5, 0.703125, 0.703125), (1.0, 0.7, 0.7), (2.0, 1.5, 1.5)])
@pytest.mark.parametrize("free_gib", [0, 1024], ids=["one-channel-at-a-time", "both-channels-at-once"])
def test_the_worker_gives_nnunets_own_mask_with_its_torch_resampler(small_model, monkeypatch, spacing, free_gib):
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    # Tall enough that upstream's 0.7 step places fewer tiles than nnU-Net's usual 0.5.
    shape = tuple(round(extent / step) for extent, step in zip((52.0, 48.0, 51.0), spacing))
    scan = np.random.default_rng(7).normal(0, 300, (1, *shape)).astype(np.float32)

    def upstream(tile_step_size):
        predictor = nnUNetPredictor(tile_step_size=tile_step_size, use_gaussian=True, use_mirroring=False, device=torch.device("cpu"), allow_tqdm=False)
        predictor.initialize_from_trained_model_folder(str(small_model), use_folds=(0, 1), checkpoint_name="checkpoint_final.pth")
        return predictor.predict_single_npy_array(scan.copy(), {"spacing": list(spacing)})

    expected = upstream(0.7)
    assert not np.array_equal(upstream(0.5), expected)
    monkeypatch.setattr(nnunet_worker, "free_memory", lambda: free_gib * 1024**3)
    labels, _ = nnunet_worker.predict(replace(MODEL, folds=(0, 1)), small_model, scan.copy(), list(spacing), "cpu")
    # Random weights mark a good part of a random scan, so an empty mask cannot pass for agreement.
    assert 0.05 < expected.mean() < 0.95 and np.array_equal(labels, expected)
