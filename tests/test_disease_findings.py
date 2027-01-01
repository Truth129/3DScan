"""Findings by organ end to end: the real worker child, on synthetic torsos, around a stand-in for the model.

Disease Foundation's code cannot be in this repository, so tests/fake_disease_foundation answers to the same
names. Where SCAN3D_TEST_DISEASE_FOUNDATION names an installed copy, the last test puts the same known shapes
through upstream's own preprocessing and crops. It needs PyTorch and no GPU.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient
import nibabel as nib
import numpy as np
import pytest

from lesion_phantom import GRIDS, Lesion, Torso, rotation, torso
from scan3d import disease_findings, disease_worker, imaging, nnunet_models, segmentation
from scan3d.api import create_app
from scan3d.config import Settings
from scan3d.fileio import hash_file
from scan3d.lesion_candidates import Mark, save_marks
from scan3d.store import job_lane
from test_access import BASE, account
from test_lesion_search import SPACING, Models, add_case, drain, rig

TESTS = Path(__file__).resolve().parent
DISEASES = {
    organ: [
        {"code": "1", "disease": "bright lesion", "name": "name:bright", "bias": 2.0},
        {"code": "2", "disease": "whole organ", "name": "name:whole", "bias": -6.0},
        {"code": "3", "disease": "marked nowhere", "name": "name:none", "bias": bias},
    ]
    for organ, bias in (("liver", 4.0), ("kidney", -3.0), ("esophagus", 0.0))
}
LESIONS = (("liver_segment_6", 30.0), ("kidney_left", 22.0))


def install(monkeypatch, folder, edit=lambda code: None):
    """The stand-in as an installed model whose pins match it."""
    monkeypatch.setenv("SCAN3D_SEGMENTATION_MODELS", str(folder))
    model = nnunet_models.MODELS["disease_foundation"]
    target = nnunet_models.model_dir(model)
    shutil.copytree(TESTS / "fake_disease_foundation", target / "code", ignore=shutil.ignore_patterns("__pycache__"))
    (target / "disease_foundation.pt").write_bytes(b"stand-in weights")
    (target / "prompt_bank.npz").write_text(json.dumps(["name:bright", "name:whole", "name:none"]))
    for name, value in (("prompts/merlin_test.yaml", DISEASES), ("fits/disease_foundation_ensemble.json", [])):
        (target / "code" / name).parent.mkdir()
        (target / "code" / name).write_text(json.dumps(value))
    edit(target / "code")
    files = {path.relative_to(target).as_posix(): hash_file(path) for path in sorted(target.rglob("*")) if path.is_file()}
    monkeypatch.setitem(nnunet_models.MODELS, model.id, replace(model, files=files))
    return target


def phantom(kind="ras", lesions=LESIONS, spacing=SPACING):
    made = torso([Lesion(*lesion) for lesion in lesions], kind=kind, spacing=spacing)
    made.values[made.truth > 0] = 900
    return made


def card(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(TESTS / "fake_torch"))
    monkeypatch.setenv("SCAN3D_FAKE_GPUS", json.dumps([["Test Radeon", 32 * 1024**3, False]]))


def ready(tmp_path, monkeypatch, made=None, edit=lambda code: None, **options):
    card(monkeypatch)
    folder = install(monkeypatch, tmp_path / "models", edit)
    case = rig(tmp_path, monkeypatch, made or phantom(), **options)
    case.model_folder = folder
    case.start = f"{case.base}/revisions/{case.revision_id}/disease-findings"
    case.runs = f"{case.base}/disease-findings"
    return case


@pytest.fixture
def case(tmp_path, monkeypatch):
    return ready(tmp_path, monkeypatch)


def score(case):
    response = case.client.post(case.start)
    assert response.status_code == 200, response.text
    drain(case.service)
    return case.client.get(f"{case.runs}/{response.json()['id']}").json()


def scored(run):
    return {organ["region"]: organ for organ in run["result"]["organs"] if organ["state"] == "scored"}


def finding(run, region, disease):
    return next(entry for entry in scored(run)[region]["findings"] if entry["disease"] == disease)


def opened(case, run, entry):
    """A finding's mask as the viewer routes read it."""
    structure = case.service.ct_revision(case.case_id, f"finding-{run['id']}-{entry['rank']}")["structures"][-1]
    return imaging._binary(Path(structure["mask_file"]))


def overlap(a, b):
    return 2 * np.count_nonzero(a & b) / (np.count_nonzero(a) + np.count_nonzero(b))


def centre(made, mask):
    """A mask's centre in patient RAS millimetres."""
    return made.affine[:3, :3] @ np.argwhere(mask).mean(axis=0) + made.affine[:3, 3]


def folder_of(case, run):
    return case.service.settings.data_dir / "cases" / case.case_id / "findings" / run["id"]


# ---------------------------------------------------------------- the flow


def test_every_finding_is_listed_by_organ_and_one_opens_as_a_draft_and_is_saved(case):
    before = case.client.get(f"{case.base}/revisions").json()
    shown = case.client.get(case.start).json()
    assert shown["available"] and shown["reason"] is None and shown["runs"] == []
    run = score(case)
    assert run["state"] == "completed", run
    organs = run["result"]["organs"]
    # Three diseases in each organ that was found, whatever they scored, best first. Organs follow their best.
    assert [(organ["region"], [entry["disease"] for entry in organ["findings"]]) for organ in organs] == [
        ("liver", ["marked nowhere", "bright lesion", "whole organ"]),
        ("left kidney", ["bright lesion", "marked nowhere", "whole organ"]),
        ("right kidney", ["bright lesion", "marked nowhere", "whole organ"]),
        ("esophagus", []),
    ]
    listed = [entry for organ in organs for entry in organ["findings"]]
    assert [entry["rank"] for entry in sorted(listed, key=lambda entry: -entry["score"])] == list(range(1, 10))
    assert min(entry["score"] for entry in listed) < 0 and finding(run, "left kidney", "marked nowhere")["score"] == -3.0
    assert organs[-1]["state"] == "not_scored" and organs[-1]["reason"] == "TotalSegmentator marked none in this scan."
    assert run["summary"] == {"findings": 9, "organs_scored": 3, "organs_not_scored": 1, "top": {"region": "liver", "disease": "marked nowhere", "score": 4.0}}
    # No mask is said, with the reason, and never drawn from another finding.
    for region, disease in (("liver", "marked nowhere"), ("right kidney", "bright lesion")):
        entry = finding(run, region, disease)
        assert entry["no_mask_reason"] == "The model scored this and marked no voxel." and entry["voxel_count"] == 0 and entry["centroid_ras"] is None
        assert case.client.get(f"{case.base}/revisions/finding-{run['id']}-{entry['rank']}").status_code == 400
        refused = case.client.post(f"{case.runs}/{run['id']}/findings/{entry['rank']}/draft", json={"revision_id": case.revision_id})
        assert refused.status_code == 400 and refused.json()["detail"] == entry["no_mask_reason"]
    assert "mark" not in listed[0]
    # Scoring saved nothing, and the run stays listed.
    assert case.client.get(f"{case.base}/revisions").json() == before
    assert [entry["id"] for entry in case.client.get(case.start).json()["runs"]] == [run["id"]]

    best = finding(run, "left kidney", "bright lesion")
    alias = f"finding-{run['id']}-{best['rank']}"
    view = case.client.get(f"{case.base}/revisions/{alias}").json()
    assert [s["id"] for s in view["structures"]][:-1] == [s["id"] for s in before[0]["structures"]]
    structure = view["structures"][-1]
    assert (structure["id"], structure["name"]) == (f"finding:{run['id']}-{best['rank']}", "Bright lesion, left kidney")
    volume = case.client.get(f"{case.base}/revisions/{alias}/mask-volume", params={"structure_id": structure["id"]})
    assert volume.status_code == 200 and volume.json()["current"]["chunks"]

    draft = case.client.post(f"{case.runs}/{run['id']}/findings/{best['rank']}/draft", json={"revision_id": case.revision_id}).json()
    assert draft["seeded"] and draft["new_structure"]
    drain(case.service)
    draft = case.client.get(f"{case.base}/reviews/{draft['id']}").json()
    assert draft["status"] == "ready" and draft["candidate"]["summary"]["after_voxels"] == best["voxel_count"]
    assert case.client.post(f"{case.base}/reviews/{draft['id']}/accept", json={"generation": draft["generation"]}).status_code == 200
    drain(case.service)
    revisions = case.client.get(f"{case.base}/revisions").json()
    assert revisions[1:] == before
    operation = revisions[0]["operation"]
    assert operation["runtime"]["source"] == "disease_finding" and operation["after_mask_sha256"] == operation["seed"]["mask_sha256"]
    seed = operation["seed"]
    assert (seed["type"], seed["run_id"], seed["rank"], seed["region"]) == ("disease_finding", run["id"], best["rank"], "left kidney")
    assert (seed["model"], seed["disease"], seed["score"]) == ("Disease Foundation", "bright lesion", best["score"])
    # The list still works over the revision just saved.
    liver = finding(run, "liver", "bright lesion")
    assert case.client.get(f"{case.base}/revisions/finding-{run['id']}-{liver['rank']}").json()["parent_id"] == revisions[0]["id"]


def test_a_run_records_what_made_it(case):
    run = score(case)
    result = run["result"]
    model = nnunet_models.MODELS["disease_foundation"]
    assert result["model"]["files"] == dict(model.files) and result["model"]["version"] == model.version == "26a2156-0660a05f"
    settings = result["settings"]
    assert (settings["case_name"], settings["device"], settings["gpu_name"], settings["torch_version"]) == ("scan3d", "gpu:0", "Test Radeon", "0.0+fake")
    assert settings["organ_masks"]["task"] == "total" and settings["organ_masks"]["model_fingerprint_digest"] == "f" * 64
    revision = case.service.store.revision(case.case_id, case.revision_id)
    assert result["input_sha256"] == hash_file(Path(revision["ct_file"]))
    assert result["software"]["worker_sha256"] == hash_file(Path(disease_worker.__file__))
    # Only what the list needs stays: no copy of the scan, and none of upstream's own output.
    assert sorted(path.name for path in folder_of(case, run).iterdir()) == ["marks.npz", "result.json", "worker.log"]
    # The pinned folder is as it was downloaded, without even compiled copies.
    assert segmentation._pinned_files(model)[1] and not list(case.model_folder.rglob("__pycache__"))


def test_the_worker_gets_its_memory_setting_before_pytorch_and_no_choice_of_card(case, tmp_path, monkeypatch):
    monkeypatch.setenv("SCAN3D_FAKE_TORCH_ENVIRONMENT", str(tmp_path / "environment.json"))
    assert score(case)["state"] == "completed"
    # The worker is the last child to import PyTorch.
    environment = json.loads((tmp_path / "environment.json").read_text())
    assert environment["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    for name in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        assert environment.get(name) == os.environ.get(name)


def test_the_same_scan_gives_the_same_list_and_masks_in_any_case(case, monkeypatch):
    names, popen = [], disease_findings.subprocess.Popen

    def spawn(command, **options):
        names.extend(command[place + 1] for place, word in enumerate(command) if word == "--case-name")
        return popen(command, **options)

    monkeypatch.setattr(disease_findings.subprocess, "Popen", spawn)
    first = score(case)
    other_id, other_revision = add_case(case.service, case.made)
    started = case.client.post(f"/api/cases/{other_id}/revisions/{other_revision}/disease-findings").json()
    drain(case.service)
    second = case.client.get(f"/api/cases/{other_id}/disease-findings/{started['id']}").json()
    # Upstream places its crops by this name, so a case's own would give each case another answer.
    assert names == ["scan3d", "scan3d"]
    assert second["result"]["organs"] == first["result"]["organs"]
    assert second["result"]["input_sha256"] == first["result"]["input_sha256"]
    for entry in (finding(first, "liver", "bright lesion"), finding(first, "left kidney", "whole organ")):
        again = case.service.ct_revision(other_id, f"finding-{second['id']}-{entry['rank']}")["structures"][-1]
        np.testing.assert_array_equal(imaging._binary(Path(again["mask_file"]))[0], opened(case, first, entry)[0])


# ---------------------------------------------------------------- where a mask lies


@pytest.mark.parametrize("kind", GRIDS)
def test_a_known_shape_comes_back_in_its_place_on_every_grid(tmp_path, monkeypatch, kind):
    case = ready(tmp_path, monkeypatch, phantom(kind), saved=())
    run = score(case)
    assert run["state"] == "completed", run
    assert run["result"]["settings"]["resampled_from_sheared"] is (kind == "sheared")
    for number, region in ((1, "liver"), (2, "left kidney")):
        organ, lesion = scored(run)[region], case.made.lesions[number - 1]
        assert organ["overlap"] > 0.9
        entry = finding(run, region, "bright lesion")
        mask, _, affine = opened(case, run, entry)
        np.testing.assert_allclose(affine, case.made.affine, atol=1e-4)
        want = case.made.truth == number
        assert overlap(mask, want) > 0.85 and entry["voxel_count"] == np.count_nonzero(mask)
        # Any one-voxel shift fits worse, so the shape is in its place and not only near it.
        for axis in range(3):
            assert max(overlap(np.roll(mask, step, axis), want) for step in (-1, 1)) < overlap(mask, want)
        # Within half a voxel of the crop it was seen in.
        assert np.linalg.norm(np.array(entry["centroid_ras"]) - centre(case.made, want)) < 0.5 * organ["spacing_mm"]
        assert entry["volume_ml"] == pytest.approx(lesion.volume_ml, rel=0.2)
        # point_ras is a voxel of the mask itself.
        assert mask[tuple(imaging._voxel(affine, mask.shape, entry["point_ras"]))]
    # Patient left is smaller x. A mirrored answer would put it in the right kidney, where nothing is marked.
    assert finding(run, "left kidney", "bright lesion")["centroid_ras"][0] < finding(run, "liver", "bright lesion")["centroid_ras"][0]
    assert finding(run, "right kidney", "bright lesion")["voxel_count"] == 0


def tilted(z):
    """An oblique and sheared scan around one organ that reaches both end slices, moved along z."""
    affine = np.eye(4)
    affine[:3, :3] = rotation((0, 1, 0), 17) @ np.array([[0.8, 0, 0.33], [0, 0.8, 0], [0, 0, 2.5]])
    affine[:3, 3] = 45, 65, z
    organ = np.zeros((48, 52, 40), bool)
    organ[5:-5, 5:-5] = True
    return Torso(affine, organ.shape, {"liver": organ}, np.where(organ, 128.0, -1000.0), np.zeros(organ.shape, np.uint8), [])


@pytest.mark.parametrize("z", [25, -123, 123])
@pytest.mark.parametrize("end", [0, -1])
def test_an_end_slice_of_a_sheared_scan_is_not_lost_to_rounding(tmp_path, monkeypatch, z, end):
    made = tilted(z)
    made.truth[15:35, 15:35, end] = 1
    made.values[made.truth > 0] = 900
    case = ready(tmp_path, monkeypatch, made, saved=())
    run = score(case)
    entry = finding(run, "liver", "bright lesion")
    assert entry["no_mask_reason"] is None
    mask = opened(case, run, entry)[0]
    assert overlap(mask, made.truth > 0) > 0.85 and not mask[..., 1:-1].any()


def test_every_face_of_a_sheared_scan_is_sampled_and_nothing_beyond_it():
    rng = np.random.default_rng(7)
    for _ in range(60):
        shape = tuple(int(n) for n in rng.integers(9, 24, 3))
        shear, affine = np.eye(3), np.eye(4)
        shear[rng.integers(0, 2), 2] = np.tan(np.radians(rng.uniform(5, 20)))
        directions = rotation(rng.normal(size=3), rng.uniform(0, 180)) @ np.diag(rng.choice([-1.0, 1.0], 3)) @ shear
        affine[:3, :3] = (directions * (0.8, 0.9, 2.5))[:, rng.permutation(3)]
        affine[:3, 3] = rng.uniform(-400, 400, 3)
        grid, size = disease_worker.upright(affine, shape)
        place = np.linalg.solve(affine, grid @ np.vstack((np.indices(size).reshape(3, -1), np.ones(np.prod(size)))))[:3]
        beyond = np.maximum(-place, place - np.array(shape)[:, None] + 1).max(axis=0).reshape(size)
        # Where a face of both grids meets, rounding alone would decide the side. That is still the scan.
        assert (np.abs(beyond) < 1e-9).any()
        for order in (0, 1):
            sampled = disease_worker._sample(np.ones(shape, np.float32), np.linalg.inv(affine) @ grid, size, order, -5)
            np.testing.assert_array_equal(sampled, np.where(beyond < 1e-9, 1, -5))


def test_a_place_that_is_not_certain_gives_scores_and_no_mask(tmp_path, monkeypatch):
    def misplace(code):
        path = code / "disease_foundation" / "preprocess.py"
        path.write_text(path.read_text().replace("[(PAD, PAD)] * 3", "[(PAD + 9, PAD)] * 3"))

    case = ready(tmp_path, monkeypatch, edit=misplace)
    run = score(case)
    assert run["state"] == "completed" and len(scored(run)) == 3
    for organ in scored(run).values():
        assert organ["overlap"] is None
        for entry in organ["findings"]:
            assert isinstance(entry["score"], float) and entry["voxel_count"] == 0 and entry["no_mask_reason"]
    reason = finding(run, "liver", "bright lesion")["no_mask_reason"]
    assert reason.startswith("Where its mask lies on this scan is not certain: its organ came back displaced")


def organ_and_back(shift=(0, 0, 0), flip=None):
    organ = np.zeros((60, 50, 40), bool)
    organ[10:30, 12:30, 8:30] = organ[30:40, 12:20, 8:16] = True
    moved = np.roll(organ, shift, (0, 1, 2))
    return organ, disease_worker.tighten(np.zeros(3, int), np.flip(moved, flip) if flip is not None else moved)


def test_an_organ_must_come_back_onto_itself():
    affine = np.diag([1.0, 1.0, 3.0, 1.0])
    assert disease_worker.check_place(*organ_and_back(), affine, 1.0) == 1.0
    for wrong in ({"shift": (1, 0, 0)}, {"shift": (0, -2, 0)}, {"shift": (0, 0, 1)}, {"flip": 0}, {"flip": 2}):
        with pytest.raises(disease_worker.Unplaced, match="displaced|changed"):
            disease_worker.check_place(*organ_and_back(**wrong), affine, 1.0)
    with pytest.raises(disease_worker.Unplaced, match="outside"):
        disease_worker.check_place(organ_and_back()[0], None, affine, 1.0)


def test_a_crop_axis_is_read_only_from_positions_on_a_line():
    index = np.arange(5, 60)
    line = disease_worker.axis_line(np.stack((index, 7 + 1.5 * index + 0.4 * (index % 2)), axis=1), 1.5)
    assert line.step == 1.5 and line.start == pytest.approx(7.2, abs=0.05)
    bent = 7 + 1.5 * index
    bent[30:] += 3
    for positions in (np.stack((index, bent), axis=1), np.stack((index, 7 + 1.4 * index), axis=1), np.stack((index, index), axis=1)[:8]):
        with pytest.raises(disease_worker.Unplaced):
            disease_worker.axis_line(positions, 1.5)


def test_a_sheared_scan_gets_square_axes_over_all_of_it():
    made = phantom("sheared")
    affine, shape = disease_worker.upright(made.affine, made.shape)
    basis = affine[:3, :3] / np.linalg.norm(affine[:3, :3], axis=0)
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-12)
    # The slices keep their planes and their distance, and no voxel of the scan falls outside.
    np.testing.assert_allclose(basis[:, 2], np.cross(made.affine[:3, 0], made.affine[:3, 1]) / np.linalg.norm(np.cross(made.affine[:3, 0], made.affine[:3, 1])))
    corners = np.array(np.meshgrid(*[(0, n - 1) for n in made.shape])).reshape(3, -1)
    inside = np.linalg.inv(affine) @ made.affine @ np.vstack((corners, np.ones(corners.shape[1])))
    assert inside[:3].min() > -1e-6 and (inside[:3].max(axis=1) <= np.array(shape) - 1 + 1e-6).all()
    for kind in set(GRIDS) - {"sheared"}:
        assert disease_worker.upright(phantom(kind).affine, (10, 10, 10)) is None


# ---------------------------------------------------------------- what cannot run


def refused(case):
    """The reason a run is refused, the same in the overview and for the request, with nothing queued."""
    shown, response = case.client.get(case.start).json(), case.client.post(case.start)
    assert response.status_code == 400 and not shown["available"] and shown["reason"] == response.json()["detail"]
    assert case.service.store.claim() is None and case.models.ran == []
    return shown["reason"]


def test_only_ct_is_read(tmp_path, monkeypatch):
    case = ready(tmp_path, monkeypatch, modality="MR")
    assert refused(case) == "Disease Foundation reads CT only, and this image is MR."


def test_a_missing_model_says_how_to_install_it_and_nothing_is_downloaded(case, monkeypatch):
    monkeypatch.setattr("requests.sessions.Session.request", lambda *args, **kwargs: pytest.fail("a download was started"))
    (case.model_folder / "prompt_bank.npz").unlink()
    assert refused(case) == "Disease Foundation weights are not installed; run scripts/download_segmentation_model.py disease_foundation on the workstation"


def test_missing_organ_weights_are_said_before_totalsegmentator_would_download_them(case, monkeypatch):
    started = case.client.post(case.start).json()
    monkeypatch.setattr(segmentation, "task_installed", lambda task, **_: False)
    # Gone while the run waited: it fails before TotalSegmentator starts.
    drain(case.service)
    failed = case.client.get(f"{case.runs}/{started['id']}").json()
    assert failed["state"] == "failed" and "Whole body" in failed["error"] and failed["result"] is None
    assert "Whole body" in refused(case)


@pytest.mark.parametrize("name", ["disease_foundation.pt", "code/infer.py"])
def test_a_changed_file_stops_the_run_before_anything_of_it_runs(case, name):
    with (case.model_folder / name).open("ab") as stream:
        stream.write(b"\n# changed\n")
    run = score(case)
    assert run["state"] == "failed" and "pinned checksums; nothing ran" in run["error"] and run["result"] is None
    assert case.models.ran == [] and not folder_of(case, run).exists()


def test_without_a_gpu_nothing_runs_on_the_processor(case, monkeypatch):
    monkeypatch.setenv("SCAN3D_FAKE_GPUS", "[]")
    run = score(case)
    assert run["state"] == "failed" and "needs a GPU" in run["error"] and case.models.ran == []


def test_running_out_of_gpu_memory_says_so_and_tries_no_other_device(case, monkeypatch):
    monkeypatch.setenv("FAKE_DISEASE_FOUNDATION", "memory")
    spawned = []
    popen = disease_findings.subprocess.Popen
    monkeypatch.setattr(disease_findings.subprocess, "Popen", lambda command, **options: spawned.append(command) or popen(command, **options))
    run = score(case)
    assert run["state"] == "failed" and run["result"] is None
    assert run["error"] == "Disease Foundation failed on Test Radeon: it ran out of GPU memory. No other device was tried."
    assert sum("scan3d.disease_worker" in command for command in spawned) == 1
    assert [path.name for path in folder_of(case, run).iterdir()] == ["worker.log"]


def test_cancelling_stops_the_worker(case, tmp_path, monkeypatch):
    started = tmp_path / "started"
    monkeypatch.setenv("FAKE_DISEASE_FOUNDATION", "wait")
    monkeypatch.setenv("FAKE_DISEASE_FOUNDATION_STARTED", str(started))
    job = case.client.post(case.start).json()

    def cancel():
        deadline = time.monotonic() + 60
        while not started.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        case.service.cancel_job(job["id"])

    thread = threading.Thread(target=cancel)
    thread.start()
    drain(case.service)
    thread.join()
    run = case.client.get(f"{case.runs}/{job['id']}").json()
    assert started.exists() and run["state"] == "cancelled" and run["result"] is None
    assert not (folder_of(case, run) / "work").exists()


def test_a_scan_with_none_of_the_organs_is_an_answer(tmp_path, monkeypatch):
    case = ready(tmp_path, monkeypatch, saved=())
    case.models.masks = {"total": {"brain": case.made.organs["liver"]}}
    run = score(case)
    assert run["state"] == "completed" and run["summary"] == {"findings": 0, "organs_scored": 0, "organs_not_scored": 4, "top": None}
    assert {organ["reason"] for organ in run["result"]["organs"]} == {"TotalSegmentator marked none in this scan."}


# ---------------------------------------------------------------- the record


def test_one_run_at_a_time_on_an_image(case):
    first = case.client.post(case.start)
    assert job_lane(case.service.store.get("jobs", first.json()["id"])) == "gpu"
    again = case.client.post(case.start)
    assert first.status_code == 200 and again.status_code == 409 and "already being scored" in again.json()["detail"]
    drain(case.service)
    assert case.client.post(case.start).status_code == 200


def test_requests_at_the_same_moment_start_one_run(case, monkeypatch):
    enqueue, together = case.service.store.enqueue, threading.Barrier(4, timeout=30)

    def at_once(*args, **options):
        together.wait()
        return enqueue(*args, **options)

    with monkeypatch.context() as patched, ThreadPoolExecutor(4) as pool:
        patched.setattr(case.service.store, "enqueue", at_once)
        answers = list(pool.map(lambda _: case.client.post(case.start), range(4)))
    assert sorted(answer.status_code for answer in answers) == [200, 409, 409, 409]
    assert len(case.client.get(case.start).json()["runs"]) == 1
    # Another image's run is not in its way, and neither is one that has ended.
    other_id, other_revision = add_case(case.service, case.made)
    assert case.client.post(f"/api/cases/{other_id}/revisions/{other_revision}/disease-findings").status_code == 200
    drain(case.service)
    assert case.client.post(case.start).status_code == 200


def test_the_warm_review_worker_gives_its_memory_back_first(case):
    score(case)
    assert case.models.released == 1


def test_a_restart_fails_a_running_run_and_keeps_a_finished_one(case):
    done = score(case)
    waiting = case.client.post(case.start).json()
    case.service.store.claim()
    case.service.store.recover()
    runs = {run["id"]: run for run in case.client.get(case.start).json()["runs"]}
    assert runs[waiting["id"]]["state"] == "failed" and runs[waiting["id"]]["stage"] == "Interrupted"
    assert case.client.get(f"{case.runs}/{done['id']}").json() == done


def test_marks_that_are_gone_or_changed_are_never_shown(case):
    run = score(case)
    alias = f"{case.base}/revisions/finding-{run['id']}-{finding(run, 'liver', 'bright lesion')['rank']}"
    save_marks(folder_of(case, run) / "marks.npz", [Mark("x", np.ones((2, 2, 2), bool), np.zeros(3, int))] * 6)
    for response in (case.client.get(alias), (folder_of(case, run) / "marks.npz").unlink() or case.client.get(alias)):
        assert response.status_code == 404 and "missing or were changed" in response.json()["detail"]
    (folder_of(case, run) / "result.json").unlink()
    gone = case.client.get(f"{case.runs}/{run['id']}")
    assert gone.status_code == 404 and "Score the findings again" in gone.json()["detail"]


@pytest.mark.parametrize("look_first", [True, False])
def test_an_opened_mask_that_is_not_its_finding_is_never_shown_or_saved(tmp_path, monkeypatch, look_first):
    case = ready(tmp_path, monkeypatch, phantom("oblique"), saved=())
    run = score(case)
    left, right = (finding(run, f"{side} kidney", "whole organ") for side in ("left", "right"))
    want = opened(case, run, left)[0]
    assert not (want & opened(case, run, right)[0]).any()
    own, other = (folder_of(case, run) / f"mask-{entry['rank']}.nii.gz" for entry in (left, right))
    shutil.copyfile(other, own)
    if look_first:
        np.testing.assert_array_equal(opened(case, run, left)[0], want)
        shutil.copyfile(other, own)
    draft = case.client.post(f"{case.runs}/{run['id']}/findings/{left['rank']}/draft", json={"revision_id": case.revision_id}).json()
    drain(case.service)
    draft = case.client.get(f"{case.base}/reviews/{draft['id']}").json()
    assert case.client.post(f"{case.base}/reviews/{draft['id']}/accept", json={"generation": draft["generation"]}).status_code == 200
    drain(case.service)
    newest = case.client.get(f"{case.base}/revisions").json()[0]["id"]
    (saved,) = case.service.store.revision(case.case_id, newest)["structures"]
    assert saved["name"] == "Whole organ, left kidney"
    np.testing.assert_array_equal(imaging._binary(Path(saved["mask_file"]))[0], want)


def test_one_case_cannot_reach_anothers_run(case):
    run = score(case)
    other_id, other_revision = add_case(case.service, case.made)
    rank = finding(run, "liver", "bright lesion")["rank"]
    for response in (
        case.client.get(f"/api/cases/{other_id}/disease-findings/{run['id']}"),
        case.client.get(f"/api/cases/{other_id}/revisions/finding-{run['id']}-{rank}"),
        case.client.post(f"/api/cases/{other_id}/disease-findings/{run['id']}/findings/{rank}/draft", json={"revision_id": other_revision}),
        # A job of another kind, a rank that is not there and an alias that is none.
        case.client.get(f"{case.runs}/{case.service.store.enqueue(case.case_id, 'include_all', {})['id']}"),
        case.client.get(f"{case.base}/revisions/finding-{run['id']}-10"),
        case.client.get(f"{case.base}/revisions/finding-{run['id']}-0"),
    ):
        assert response.status_code == 404, response.text


def test_trash_hides_a_run_and_delete_forever_removes_its_row_and_files(case):
    run = score(case)
    opened(case, run, finding(run, "liver", "bright lesion"))
    folder = folder_of(case, run)
    assert list(folder.glob("mask-*.nii.gz"))
    assert case.client.post(f"{case.base}/trash").status_code == 200
    assert case.client.get(f"{case.runs}/{run['id']}").status_code == 404
    assert case.client.post(f"/api/trash/{case.case_id}/purge", json={"confirm": True}).status_code == 200
    case.service.janitor.run_pass()
    assert not folder.exists() and not folder.parent.parent.exists()
    with case.service.store.connection() as con:
        assert con.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 0


def test_a_run_needs_a_sign_in_and_is_audited(tmp_path, monkeypatch):
    card(monkeypatch)
    install(monkeypatch, tmp_path / "models")
    app = create_app(Settings(tmp_path / "data", (tmp_path,), web_dir=tmp_path / "dist", auth="password"))
    service, made = app.state.service, phantom()
    service.interactive_runtime = Models(monkeypatch, made)
    case_id, revision_id = add_case(service, made)
    start = f"/api/cases/{case_id}/revisions/{revision_id}/disease-findings"
    stranger = TestClient(app, base_url=BASE)
    assert stranger.get(start).status_code == stranger.post(start).status_code == 401
    reader = account(app, role="member")
    started = reader.post(start)
    assert started.status_code == 200
    assert stranger.get(f"/api/cases/{case_id}/disease-findings/{started.json()['id']}").status_code == 401
    with service.store.connection() as con:
        audit = [tuple(row) for row in con.execute("SELECT action,actor_id FROM audit_events WHERE case_id=? AND action='findings.run'", (case_id,))]
    assert audit == [("findings.run", reader.user_id)]


# ---------------------------------------------------------------- with upstream's own code


INSTALLED = os.environ.get("SCAN3D_TEST_DISEASE_FOUNDATION")


@pytest.mark.skipif(not INSTALLED, reason="SCAN3D_TEST_DISEASE_FOUNDATION names no installed copy of Disease Foundation")
@pytest.mark.parametrize("kind", GRIDS)
def test_upstreams_own_crops_put_a_known_shape_back_on_every_grid(tmp_path, monkeypatch, kind):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch, "load", torch.load)  # Put back afterwards, because loading upstream replaces it.
    monkeypatch.setattr("sys.path", [*__import__("sys").path])
    infer, crops, _, preprocess, _ = disease_worker.load_upstream(INSTALLED)
    made = phantom(kind, (("liver_segment_6", 30.0), ("kidney_left", 22.0), ("kidney_right", 24.0), ("spleen", 20.0)), (1.5, 1.5, 3.0))
    image = nib.Nifti1Image(np.rint(made.values).astype(np.int16), made.affine)
    nib.save(image, tmp_path / "scan.nii.gz")
    organs = {}
    for name in ("liver", "kidney_left", "kidney_right", "spleen"):
        imaging._save_mask(made.organs[name], image, tmp_path / f"{name}.nii.gz")
        organs[name] = [str(tmp_path / f"{name}.nii.gz")]
    (tmp_path / "work").mkdir()
    scan = disease_worker.Scan(tmp_path / "scan.nii.gz", organs, tmp_path / "work")
    hu, masks, _ = preprocess.load_ct(scan.path, scan.masks)
    wanted = ["liver", "kidney", "spleen"]
    cropped = infer.crop_case("scan3d", hu, masks, wanted, True)
    _, padded, pad = preprocess.normalize(hu, masks, cropped["box"])
    axes = disease_worker.crop_axes(lambda values: crops.organ_crops("scan3d", values, padded, wanted)[0], next(iter(padded.values())).shape, cropped["crops"])
    grid = disease_worker.to_grid(scan, preprocess, hu.shape)
    assert [crop["leaf"] for crop in cropped["crops"]] == ["liver", "kidney_left", "kidney_right", "spleen"]
    for crop, lines in zip(cropped["crops"], axes):
        matrix = disease_worker.to_crop(grid, cropped["box"], pad, lines)
        back = disease_worker.put_back(crop["organ_mask"], matrix, made.shape)
        assert disease_worker.check_place(made.organs[crop["leaf"]], back, made.affine, max(crop["spacing"])) > 0.85
        # The lesion as upstream's own image shows it, which no organ mask had a part in.
        number = ["liver", "kidney_left", "kidney_right", "spleen"].index(crop["leaf"]) + 1
        inside = crop["image"][crop["organ_mask"]]
        bright = crop["organ_mask"] & (crop["image"] > (np.median(inside) + inside.max()) / 2)
        low, mask = disease_worker.put_back(bright, matrix, made.shape)
        whole = np.zeros(made.shape, bool)
        whole[tuple(slice(a, a + n) for a, n in zip(low, mask.shape))] = mask
        want = made.truth == number
        assert overlap(whole, want) > 0.8, (crop["leaf"], overlap(whole, want))
        # Measured: 0.11 mm at most, and 1.3 mm or more with the crop one voxel off.
        assert np.linalg.norm(centre(made, whole) - centre(made, want)) < 0.5
        for axis in range(3):
            assert max(overlap(np.roll(whole, step, axis), want) for step in (-1, 1)) < overlap(whole, want)
