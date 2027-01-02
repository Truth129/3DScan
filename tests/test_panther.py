"""PANTHER's lesion candidates: opt-in, all of them kept apart on the scan's own grid, and exactly what nnU-Net itself gives."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import struct
import sys
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient
import nibabel as nib
import numpy as np
import pytest
from scipy import ndimage as ndi
import SimpleITK as sitk

from scan3d import candidate_scores, nnunet_models, nnunet_worker, panther, reports, saved_runs, segmentation
from scan3d.acquisition import PROFILE_IDS
from scan3d.api import create_app
from scan3d.candidate_scores import fingerprint
from scan3d.config import Settings
from scan3d.lesion_candidates import SMALLEST, slice_axis, split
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
    # The scores are of the network's own pieces on the whole scan, so nothing may crop, vote or renumber.
    for model in nnunet_models.MODELS.values():
        if model.candidate_scores:
            assert len(model.labels) == 1 and not (model.crop or model.step1 or model.skull_strip or model.vote or model.label_values or model.keep_largest)
    assert [nnunet_models.scorer(task) for task in (ID, "total", "custom", None)] == ["PANTHER", None, None, None]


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

    def predict(model, folder, image, spacing, device, step, probability):
        seen.append((image[0], spacing))
        marked = image[0] > 400
        # A probability that names its voxel, as the value it came from does.
        return marked.astype(np.uint8), np.where(marked, 0.5 + image[0] / 2000, 0).astype(np.float32), "test"

    monkeypatch.setattr(nnunet_worker, "predict", predict)
    run_worker(tmp_path, monkeypatch)
    mask = nib.load(tmp_path / "lesion_candidates.nii.gz")
    assert np.array_equal(np.asarray(mask.dataobj), values > 400) and np.array_equal(mask.affine, stored)
    # Each piece's score is the mean over its own voxels, worked out here on the scan's grid alone.
    pieces, count = ndi.label(values > 400)
    expected = {number: (0.5 + values[pieces == number] / 2000).mean() for number in range(1, count + 1) if (pieces == number).sum() >= SMALLEST}
    saved = json.loads((tmp_path / "report.json").read_text())["candidate_scores"]
    assert len(expected) > 3 and saved["small"] == count - len(expected)
    marks, _ = split("", np.asarray(mask.dataobj) > 0)
    found = {pieces[tuple(mark.low + np.argwhere(mark.mask)[0])]: recorded(saved)[fingerprint(mark)] for mark in marks}
    assert found == pytest.approx(expected, abs=1e-6)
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
    empty = np.zeros((46, 6, 5), np.uint8)
    monkeypatch.setattr(
        nnunet_worker, "predict", lambda model, folder, image, spacing, *_, probability: (seen.append(spacing), (empty, empty.astype(np.float32), "test"))[1]
    )
    run_worker(tmp_path, monkeypatch)
    assert seen == [list(sitk.ReadImage(str(tmp_path / "image.nii.gz")).GetSpacing())[::-1]]


def recorded(scores):
    return {piece["fingerprint"]: piece["score"] for piece in scores["pieces"]}


def through_the_worker(tmp_path, monkeypatch, mask, affine):
    """The real worker around a network that marks exactly mask, whose values in hundredths are its probability."""
    nib.save(nib.Nifti1Image(mask.astype(np.int16), affine), tmp_path / "image.nii.gz")
    monkeypatch.setattr(
        nnunet_worker, "predict", lambda model, folder, image, *_, probability: ((image[0] > 0).astype(np.uint8), (image[0] / 100).astype(np.float32), "test")
    )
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
    distance = pytest.approx(SHAPES[name][1], rel=1e-5) if name in SHAPES else None
    assert report["shape_filter"] == {"distance": distance, "limit": 7.0, "upstream_would_delete": deletes}


@pytest.mark.parametrize("grid", GRIDS)
def test_the_point_slice_is_the_slice_the_reader_lands_on(grid):
    affine = np.array([*GRIDS[grid], [0.0, 0.0, 0.0, 1.0]])
    axis = slice_axis(affine)
    # A cone along the acquired slices: widest on one of them, with its centroid on another.
    shape = np.insert([21, 23], axis, 15)
    mask = np.zeros(shape, bool)
    planes = np.moveaxis(mask, axis, 0)
    for index, half in zip(range(3, 12), (9, 8, 7, 6, 5, 4, 3, 2, 1)):
        planes[index, 10 - half : 11 + half, 11 - half : 12 + half] = True
    (mark,), _ = split("", mask)
    row = candidate_scores._measured(mark, affine)
    voxel = np.linalg.solve(affine[:3, :3], np.array(row["point_ras"]) - affine[:3, 3])
    assert row["point_slice"] == round(voxel[axis]) != row["slice"] == 3
    assert mask[tuple(np.rint(voxel).astype(int))]


@pytest.mark.parametrize("grid", GRIDS)
def test_a_score_stays_with_its_own_piece_at_every_end_of_the_scan(tmp_path, monkeypatch, grid):
    """One piece at each corner of the grid, so on the first and last slice of all three axes, and one inside."""
    affine = np.array([*GRIDS[grid], [0.0, 0.0, 0.0, 1.0]])
    affine[:3, 3] += (431.7, -212.3, 1187.9)
    marked = np.zeros((11, 12, 13), np.int16)
    corners = [tuple(slice(0, 3) if first else slice(-3, None) for first in ends) for ends in np.ndindex(2, 2, 2)]
    boxes = {51 + 5 * number: box for number, box in enumerate([*corners, (slice(4, 7), slice(5, 8), slice(5, 7))])}
    for hundredths, box in boxes.items():
        marked[box] = hundredths
    found, report = through_the_worker(tmp_path, monkeypatch, marked, affine)
    marks, _ = split("", found)
    assert len(marks) == len(boxes) == len(report["candidate_scores"]["pieces"])
    saved = candidate_scores.saved(MODEL, "run", report["candidate_scores"])
    for mark in marks:
        hundredths = marked[tuple(mark.low + np.argwhere(mark.mask)[0])]
        shown = candidate_scores.score({"candidate_scores": saved}, mark)
        assert shown == {"score": pytest.approx(hundredths / 100, abs=1e-6), "score_missing": None}


def test_a_fingerprint_never_changes_and_tells_shape_and_place_apart():
    mask = np.zeros((2, 3, 4), bool)
    mask[0, 1:, 2] = mask[1, 1, 2] = True
    (mark,), _ = split("", mask)
    # Six little-endian 64-bit numbers, where the piece's box starts and its size, then its voxels as bits, last axis
    # fastest. Revisions hold these, so with another value here every score saved before is lost.
    assert fingerprint(mark) == hashlib.sha256(struct.pack("<6q", 0, 1, 2, 2, 2, 1) + b"\xe0").hexdigest()
    moved = np.zeros((9, 9, 9), bool)
    moved[3:5, 3:6, 3:7] = mask
    # As many voxels in the same box.
    other = np.zeros((2, 3, 4), bool)
    other[0, 1, 2] = other[1, 1:, 2] = True
    variants = (mask, moved, other, mask[:, :, ::-1], mask.transpose(1, 0, 2))
    assert len({fingerprint(split("", variant)[0][0]) for variant in variants}) == len(variants)


def test_neighbouring_and_single_voxel_candidates_stay_separate(tmp_path, monkeypatch):
    mask = np.zeros((12, 13, 14), bool)
    mask[2:5, 2:5, 2:5] = mask[6:9, 2:5, 2:5] = True  # One empty voxel apart.
    mask[9:11, 5:7, 5:7] = True  # Touches the second only at a corner.
    mask[1, 11, 12] = mask[11, 12, 13] = True  # One voxel each, the last in the scan's corner.
    found, _ = through_the_worker(tmp_path, monkeypatch, mask, np.array([*GRIDS["sheared"], [0.0, 0.0, 0.0, 1.0]]))
    pieces, count = ndi.label(found)  # As the Refine tab splits a segment: only voxels sharing a face join.
    assert np.array_equal(found, mask) and count == 5 and sorted(np.bincount(pieces.ravel())[1:]) == [1, 1, 8, 27, 27]


WOULD_DELETE = {"distance": 1.6, "limit": 7.0, "upstream_would_delete": True}


def stand_in_worker(marked, scored=True):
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
            if scored:
                # By the real code: 0.9 for the first piece and 0.55 for the second.
                chance = np.where(np.arange(source.shape[0]) < 40, 0.9, 0.55)[:, None, None] * mask
                report["candidate_scores"] = panther.candidate_scores(mask > 0, chance)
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


def candidates_of(http, prefix, revision_id, structure_id=SEGMENT):
    return http.get(f"{prefix}/revisions/{revision_id}/lesion-candidates", params={"structure_id": structure_id})


def scores_of(http, prefix, revision_id):
    """Each candidate's voxels, score and missing code."""
    listed = candidates_of(http, prefix, revision_id).json()["candidates"]
    return [(row["voxel_count"], row["score"] and round(row["score"], 6), row["score_missing"]) for row in listed]


def test_each_candidate_is_read_with_its_score_and_keeps_it_until_it_is_edited(workbench, monkeypatch):
    http, prefix, start = workbench
    service, case_id = http.app.state.service, prefix.rpartition("/")[2]
    monkeypatch.setattr(segmentation.subprocess, "Popen", stand_in_worker(marked=True))
    ran = finished(http, http.post(f"{prefix}/segment", json={"revision_id": start, "task": ID}))["revision_id"]
    body = candidates_of(http, prefix, ran).json()
    affine, shape = nib.load(service.store.revision(case_id, ran)["ct_file"]).affine, service.store.revision(case_id, ran)["geometry"]["shape"]
    assert {key: body[key] for key in ("revision_id", "structure_id", "scored_by", "model_version", "slice_count", "small")} == {
        "revision_id": ran,
        "structure_id": SEGMENT,
        "scored_by": "PANTHER",
        "model_version": MODEL.version,
        "slice_count": shape[2],
        "small": 0,
    }
    first, second = body["candidates"]
    # Unrounded, because the reader sorts by it.
    assert (first["number"], first["score"], first["score_missing"], first["voxel_count"]) == (1, pytest.approx(0.9, abs=1e-12), None, 48)
    assert (second["number"], second["score"], second["slices"]) == (2, pytest.approx(0.55, abs=1e-12), [60, 61])
    assert first["volume_ml"] == pytest.approx(48 * abs(np.linalg.det(affine[:3, :3])) / 1000, abs=5e-4)
    np.testing.assert_allclose(second["centroid_ras"], affine[:3, :3] @ (51, 41, 60.5) + affine[:3, 3], atol=1e-3)
    voxel = np.linalg.solve(affine[:3, :3], np.array(second["point_ras"]) - affine[:3, 3])
    np.testing.assert_allclose(voxel, np.rint(voxel), atol=1e-3)
    assert np.all((voxel >= (49.9, 39.9, 59.9)) & (voxel <= (52.1, 42.1, 61.1)))

    # The revision says whose segment it is, and keeps the fingerprints to itself.
    shown = http.get(f"{prefix}/revisions/{ran}").json()
    segment = next(item for item in shown["structures"] if item["id"] == SEGMENT)
    assert segment["scored_by"] == "PANTHER" and "candidate_scores" not in segment
    assert [item["id"] for item in shown["structures"] if "scored_by" in item] == [SEGMENT]
    kept = next(item for item in service.store.revision(case_id, ran)["structures"] if item["id"] == SEGMENT)["candidate_scores"]["pieces"]
    for answer in (shown, http.get(f"{prefix}/revisions").json()):
        assert len(kept) == 2 and not any(name in json.dumps(answer) for name in (*kept, "candidate_scores"))

    # One voxel layer off the second piece: it has no score now, and the other keeps its own.
    def voxels(low, high):
        corners = np.array([affine[:3, :3] @ corner + affine[:3, 3] for corner in (np.subtract(low, 0.4), np.add(high, 0.4))])
        return [corners.min(axis=0).tolist(), corners.max(axis=0).tolist()]

    edit = {"type": "erase_region", "bounds_ras": voxels((50, 40, 60), (50, 42, 61))}
    job = finished(http, http.post(f"{prefix}/refinements", json={"revision_id": ran, "structure_id": SEGMENT, "operation": edit}))
    assert job["status"] == "completed", job
    assert scores_of(http, prefix, job["revision_id"]) == [(48, 0.9, None), (12, None, "edited")]
    # The one before still has both, and a renumbered piece still has its own.
    assert scores_of(http, prefix, ran) == [(48, 0.9, None), (18, 0.55, None)]
    http.post(f"{prefix}/activate", json={"revision_id": ran})
    gone = {"type": "remove_component", "seed_ras": (affine[:3, :3] @ (21, 21, 31) + affine[:3, 3]).tolist()}
    job = finished(http, http.post(f"{prefix}/refinements", json={"revision_id": ran, "structure_id": SEGMENT, "operation": gone}))
    assert scores_of(http, prefix, job["revision_id"]) == [(18, 0.55, None)]


def test_a_mask_file_with_another_piece_in_it_borrows_no_score(workbench, monkeypatch):
    http, prefix, start = workbench
    monkeypatch.setattr(segmentation.subprocess, "Popen", stand_in_worker(marked=True))
    ran = finished(http, http.post(f"{prefix}/segment", json={"revision_id": start, "task": ID}))["revision_id"]
    path = next(item for item in http.app.state.service.store.revision(prefix.rpartition("/")[2], ran)["structures"] if item["id"] == SEGMENT)["mask_file"]
    image = nib.load(path)
    # The same shape one voxel along: as many voxels, and another place.
    nib.save(nib.Nifti1Image(np.roll(np.asarray(image.dataobj), 1, axis=0), image.affine, image.header), path)
    assert scores_of(http, prefix, ran) == [(48, None, "edited"), (18, None, "edited")]


@pytest.fixture
def segmented(workbench, monkeypatch):
    """PANTHER run from Segment on one revision, and every run its stand-in worker really made."""
    http, prefix, start = workbench
    service, case_id, runs = http.app.state.service, prefix.rpartition("/")[2], []

    class Counted(stand_in_worker(marked=True)):
        def __init__(self, command, **options):
            runs.append(command)
            super().__init__(command, **options)

    monkeypatch.setattr(segmentation.subprocess, "Popen", Counted)

    def segment(revision_id):
        job = finished(http, http.post(f"{prefix}/segment", json={"revision_id": revision_id, "task": ID}))
        assert job["status"] == "completed", job
        return job["revision_id"]

    def change(revision_id, edit):
        record = service.store.revision(case_id, revision_id)
        edit(record)
        with service.store.connection() as connection:
            connection.execute("UPDATE revisions SET data=? WHERE id=?", (json.dumps(record), revision_id))

    return SimpleNamespace(
        http=http,
        prefix=prefix,
        start=start,
        service=service,
        case_id=case_id,
        runs=runs,
        segment=segment,
        change=change,
        scores=lambda revision_id: scores_of(http, prefix, revision_id),
        records=lambda: list(service.store.case_dir(case_id).glob("inference/*/complete.json")),
    )


BOTH = [(48, 0.9, None), (18, 0.55, None)]
NEITHER = [(48, None, "not_recorded"), (18, None, "not_recorded")]


def as_before(path):
    """A finished run as the version before scores and seals saved it."""
    kept = json.loads(path.read_text())
    for structure in kept["structures"]:
        structure.pop("candidate_scores")
    path.write_text(json.dumps({key: kept[key] for key in ("structures", "model_fingerprint", "manifest")}))
    report = path.parent / kept["manifest"]["run_id"] / f"{ID}-report.json"
    report.write_text(json.dumps({key: value for key, value in json.loads(report.read_text()).items() if key != "candidate_scores"}))


def test_a_run_from_before_scores_opens_says_so_and_segment_runs_it_again(segmented, monkeypatch):
    with monkeypatch.context() as patched:
        patched.setattr(candidate_scores, "identity", lambda tasks: {})
        ran = segmented.segment(segmented.start)
        (path,) = segmented.records()
        as_before(path)
        segmented.change(ran, lambda record: [structure.pop("candidate_scores", None) for structure in record["structures"]])
        assert segmented.scores(ran) == NEITHER
        # The check has nothing to hold against a run without hashes, so wherever one is found it is still used, without scores.
        assert segmented.scores(segmented.segment(ran)) == NEITHER and len(segmented.runs) == 1

    body = candidates_of(segmented.http, segmented.prefix, ran).json()
    assert (body["scored_by"], body["model_version"]) == ("PANTHER", None) and all(row["slice_mm"] > 0 for row in body["candidates"])
    # Segment gives scores, so it runs the model once more, and after that its run is reused with them.
    again = segmented.segment(segmented.http.get(segmented.prefix).json()["active_revision_id"])
    assert len(segmented.runs) == 2 and segmented.scores(again) == BOTH
    assert segmented.scores(segmented.segment(again)) == BOTH and len(segmented.runs) == 2
    assert segmented.scores(ran) == NEITHER


def swap_the_scores(path):
    kept = json.loads(path.read_text())
    pieces = kept["structures"][0]["candidate_scores"]["pieces"]
    kept["structures"][0]["candidate_scores"]["pieces"] = dict(zip(pieces, reversed(pieces.values())))
    path.write_text(json.dumps(kept))


def lose_the_scores(path):
    kept = json.loads(path.read_text())
    kept["structures"][0].pop("candidate_scores")
    path.write_text(json.dumps(kept))


def swap_the_scores_and_lose_the_seal(path):
    swap_the_scores(path)
    kept = json.loads(path.read_text())
    path.write_text(json.dumps({key: value for key, value in kept.items() if key not in ("files", "sha256")}))


def move_the_mask(path):
    mask = Path(json.loads(path.read_text())["structures"][0]["mask_file"])
    image = nib.load(mask)
    nib.save(nib.Nifti1Image(np.roll(np.asarray(image.dataobj), 10, axis=0), image.affine, image.header), mask)


def swap_the_reports_scores(path):
    (report,) = path.parent.glob(f"run-*/{ID}-report.json")
    kept = json.loads(report.read_text())
    first, second = kept["candidate_scores"]["pieces"]
    first["score"], second["score"] = second["score"], first["score"]
    report.write_text(json.dumps(kept))


def name_a_later_run(path):
    """The record after the model ran again under the same key: whole, and of another run."""
    kept = json.loads(path.read_text())
    manifest = {**kept["manifest"], "run_id": "run-" + "0" * 32}
    (path.parent / "inference.json").write_text(json.dumps(manifest))
    saved_runs.write(path.parent, kept["structures"], manifest)


def put_another_runs_manifest(path):
    manifest = path.parent / "inference.json"
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "run_id": "run-" + "0" * 32}))


@pytest.mark.parametrize(
    "damage",
    [swap_the_scores, lose_the_scores, swap_the_scores_and_lose_the_seal, move_the_mask, put_another_runs_manifest, lambda path: path.write_text("[]")],
)
def test_a_saved_run_that_was_changed_is_never_reused(segmented, damage):
    first = segmented.segment(segmented.start)
    (path,) = segmented.records()
    damage(path)
    again = segmented.segment(first)
    assert len(segmented.runs) == 2 and segmented.scores(again) == BOTH
    # The new run is whole, so it is the one reused from now on.
    assert segmented.scores(segmented.segment(again)) == BOTH and len(segmented.runs) == 2


def test_an_edited_revision_does_not_stop_its_run_from_being_reused(segmented):
    ran = segmented.segment(segmented.start)
    affine = nib.load(segmented.service.store.revision(segmented.case_id, ran)["ct_file"]).affine
    gone = {"type": "remove_component", "seed_ras": (affine[:3, :3] @ (21, 21, 31) + affine[:3, 3]).tolist()}
    job = finished(
        segmented.http, segmented.http.post(f"{segmented.prefix}/refinements", json={"revision_id": ran, "structure_id": SEGMENT, "operation": gone})
    )
    assert segmented.scores(job["revision_id"]) == BOTH[1:]
    assert segmented.scores(segmented.segment(job["revision_id"])) == BOTH and len(segmented.runs) == 1
    assert segmented.scores(job["revision_id"]) == BOTH[1:]


@pytest.mark.parametrize(
    ("before", "expected"),
    [
        (lambda path: None, BOTH),
        (as_before, NEITHER),
        # Scores come only from a whole record of this same run. Without one the masks are restored as before.
        (lambda path: path.unlink(), NEITHER),
        (lambda path: (path.unlink(), swap_the_reports_scores(path)), NEITHER),
        (name_a_later_run, NEITHER),
        (swap_the_scores, NEITHER),
        (swap_the_reports_scores, BOTH),
        (move_the_mask, f"Saved output {SEGMENT} was changed after its run; no inference was rerun"),
    ],
)
def test_include_all_restores_a_runs_segment_with_its_own_scores_or_refuses(segmented, before, expected):
    ran = segmented.segment(segmented.start)
    (path,) = segmented.records()
    before(path)
    segmented.change(ran, lambda record: record.update(structures=[entry for entry in record["structures"] if entry["id"] != SEGMENT]))
    queued = segmented.service.include_all_outputs(segmented.case_id)
    job = finished(segmented.http, SimpleNamespace(status_code=200, json=lambda: queued))
    if isinstance(expected, str):
        assert (job["status"], job["error"]) == ("failed", expected)
    else:
        assert job["status"] == "completed", job
        assert segmented.scores(job["revision_id"]) == expected
    assert len(segmented.runs) == 1


def test_only_a_scored_models_segment_lists_candidates(workbench):
    http, prefix, start = workbench
    structure = next(item["id"] for item in http.get(f"{prefix}/revisions/{start}").json()["structures"])
    refused = candidates_of(http, prefix, start, structure)
    assert (refused.status_code, refused.json()["detail"]) == (400, "No model scores the candidates of this segment")
    assert candidates_of(http, prefix, start, "custom:nothing").status_code == 404
    assert candidates_of(http, prefix, "0" * 32).status_code == 404
    assert candidates_of(http, prefix, f"lesion-{'0' * 32}-1").status_code == 400
    assert http.get(f"{prefix}/revisions/{start}/lesion-candidates").status_code == 422


def test_many_readers_of_one_list_measure_the_mask_once(workbench, monkeypatch):
    http, prefix, start = workbench
    monkeypatch.setattr(segmentation.subprocess, "Popen", stand_in_worker(marked=True))
    ran = finished(http, http.post(f"{prefix}/segment", json={"revision_id": start, "task": ID}))["revision_id"]
    read, measured = candidate_scores.split, []
    monkeypatch.setattr(candidate_scores, "split", lambda *mask: (measured.append(1), read(*mask))[1])
    with ThreadPoolExecutor(8) as readers:
        answers = list(readers.map(lambda _: candidates_of(http, prefix, ran).json(), range(8)))
    assert len(measured) == 1 and all(answer == answers[0] for answer in answers) and len(answers[0]["candidates"]) == 2


def test_a_worker_that_saved_no_scores_is_refused(workbench, monkeypatch):
    http, prefix, start = workbench
    monkeypatch.setattr(segmentation.subprocess, "Popen", stand_in_worker(marked=True, scored=False))
    job = finished(http, http.post(f"{prefix}/segment", json={"revision_id": start, "task": ID}))
    assert job["status"] == "failed" and job["error"] == "PANTHER did not save its candidates' scores; verify the worker version"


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


def upstream_scores(mask, probabilities):
    """Upstream's loop in apply_component_confidence_gate, docker/predict.py at commit 9c9d295, without the deleting."""
    pieces, count = ndi.label(mask)
    chances = probabilities[1].astype(np.float32)
    return [(int((pieces == piece).sum()), float(chances[pieces == piece].mean())) for piece in range(1, count + 1)]


@pytest.mark.parametrize("spacing", [(5.0, 0.8, 0.8), (2.5, 0.703125, 0.703125), (2.0, 1.5, 1.5)])
@pytest.mark.parametrize("free_gib", [0, 1024], ids=["one-channel-at-a-time", "both-channels-at-once"])
def test_the_scores_are_upstreams_own_on_nnunets_own_softmax(small_model, monkeypatch, spacing, free_gib):
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    shape = tuple(round(extent / step) for extent, step in zip((52.0, 48.0, 51.0), spacing))
    scan = np.random.default_rng(7).normal(0, 300, (1, *shape)).astype(np.float32)
    scan[:, :3] = scan[:, :, -2:] = 0  # nnU-Net crops zero margins, and the probability must come back past them too.
    predictor = nnUNetPredictor(tile_step_size=0.7, use_gaussian=True, use_mirroring=False, device=torch.device("cpu"), allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(str(small_model), use_folds=(0, 1), checkpoint_name="checkpoint_final.pth")
    mask, probabilities = predictor.predict_single_npy_array(scan.copy(), {"spacing": list(spacing)}, save_or_return_probabilities=True)
    monkeypatch.setattr(nnunet_worker, "free_memory", lambda: free_gib * 1024**3)
    model = replace(MODEL, folds=(0, 1))
    plain, _ = nnunet_worker.predict(model, small_model, scan.copy(), list(spacing), "cpu")
    labels, chance, _ = nnunet_worker.predict(model, small_model, scan.copy(), list(spacing), "cpu", probability=True)
    assert np.array_equal(labels, plain) and np.array_equal(labels, mask)
    np.testing.assert_allclose(chance[labels == 1], probabilities[1][mask == 1], atol=1e-6)
    assert not chance[labels == 0].any()
    expected = sorted((voxels, score) for voxels, score in upstream_scores(mask, probabilities) if voxels >= SMALLEST)
    found = sorted((piece["voxels"], piece["score"]) for piece in panther.candidate_scores(labels == 1, chance)["pieces"])
    assert len(found) >= 3 and [voxels for voxels, _ in found] == [voxels for voxels, _ in expected]
    np.testing.assert_allclose([score for _, score in found], [score for _, score in expected], atol=1e-6)


def test_the_probability_comes_back_through_a_crop_and_turned_axes():
    logits = np.random.default_rng(3).normal(size=(2, 8, 9, 10)).astype(np.float32)
    properties = {
        "shape_after_cropping_and_before_resampling": (8, 9, 10),
        "shape_before_cropping": (11, 12, 13),
        "bbox_used_for_cropping": [[1, 9], [2, 11], [0, 10]],
    }
    export = lambda *more: nnunet_worker.full_size_labels(logits, lambda channel: channel, properties, [2, 0, 1], *more)  # noqa: E731
    labels, chance = export(2, True)
    softmax = np.zeros((11, 12, 13))
    softmax[1:9, 2:11, 0:10] = (np.exp(logits) / np.exp(logits).sum(0))[1]
    softmax = softmax.transpose(2, 0, 1)
    assert np.array_equal(labels, export()) and np.array_equal(labels == 1, softmax > 0.5) and chance.dtype == np.float32
    np.testing.assert_allclose(chance, np.where(labels == 1, softmax, 0), atol=1e-6)
    with pytest.raises(ValueError, match="one label"):
        nnunet_worker.full_size_labels(np.zeros((3, 8, 9, 10), np.float32), lambda channel: channel, properties, [0, 1, 2], 1, True)
