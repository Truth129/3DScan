"""Find a described lesion end to end on synthetic torsos, with deterministic stand-ins for every model."""

from dataclasses import replace
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

from fastapi.testclient import TestClient
import nibabel as nib
import numpy as np
import pytest
from scipy import ndimage as ndi

from inference_path_stub import GPU_NAME, activate, stand_in
from lesion_phantom import GRIDS, Lesion, torso
from scan3d import candidate_scores, imaging, interactive_worker, lesion_search, nnunet_models, panther, segmentation, voxtell
from scan3d.api import create_app
from scan3d.config import Settings
from scan3d.fileio import hash_file
from scan3d.identifiers import identifier
from scan3d.lesion_candidates import slice_axis
from scan3d.store import job_lane, public_job
from test_access import BASE, account
from test_interactive_review import FakeRuntime

SPACING = (3.0, 3.0, 4.0)
THREE = (("liver_segment_6", 18.0), ("liver_segment_8", 28.0), ("kidney_left", 20.0))
SECRET = "Mrs Placeholder"
PLACES = (("liver segment 6", 18.0), ("liver segment 8", 28.0), ("left kidney", 20.0))
INSTALLED = {"liver_lesions", "kidney_cysts", "total", "liver_segments"}  # lung_nodules is not


def add_case(service, made, saved=("liver", "kidney", "spleen", "vertebrae"), extra=(), modality="CT"):
    """A case with a scan and, unless `saved` and `extra` are empty, one revision of the torso's own organs."""
    case = service.new_case("Synthetic torso")
    folder = service.store.case_dir(case["id"]) / "fixture"
    folder.mkdir()
    ct = nib.Nifti1Image(np.rint(made.values).astype(np.int16), made.affine)
    ct.header.set_xyzt_units("mm")
    nib.save(ct, folder / "reference.nii.gz")
    revision = service.build_ct_revision(case["id"], folder / "reference.nii.gz", modality=modality)
    service.store.commit_revision(revision)
    structures = []
    named = [("liver_segments" if "segment" in name else "total", name, name, mask) for name, mask in made.organs.items() if name.startswith(tuple(saved))]
    for task, name, label, mask in [*named, *extra]:
        path = folder / f"{task}-{name}.nii.gz"
        imaging._save_mask(mask, ct, path)
        structures.append(dict(id=f"{task}:{name}", name=label, task=task, group="Abdominal organs", color="#c08090", mask_file=str(path)))
    if structures:
        revision = service.build_revision(case["id"], folder / "reference.nii.gz", structures, source="synthetic_fixture", parent=revision["id"])
        service.store.commit_revision(revision)
    return case["id"], revision["id"]


class Models:
    """TotalSegmentator and VoxTell as fixed masks, which record what they were asked."""

    def __init__(self, monkeypatch, made):
        self.made, self.masks, self.ran, self.phrases, self.error = made, {}, [], [], {}
        self.cards = []  # The added card each model was sent to, or None for the default device.
        self.measures = None  # Set to a name for a card the path's proof never saw.
        self.released = 0
        monkeypatch.setattr(segmentation, "task_installed", lambda task, **_: task in INSTALLED)
        monkeypatch.setattr(segmentation, "segment", self.segment)
        monkeypatch.setattr(segmentation, "model_fingerprint", self.fingerprint)
        monkeypatch.setattr(voxtell, "phrases", lambda: frozenset({"lesion", "liver lesion", "lung nodule", "renal lesion", "kidney cyst"}))
        monkeypatch.setattr(voxtell, "status", lambda: {"available": True, "reason": None})
        # A released worker is replaced by a new one, which must not be the real one either.
        monkeypatch.setattr(interactive_worker, "InteractiveWorker", lambda: self)

    @staticmethod
    def fingerprint(profile, options=None, **kwargs):
        device = getattr(kwargs.get("inference_path"), "identity", "auto")
        return {"digest": "f" * 64, "weights_complete": True, "versions": {"TotalSegmentator": "test"}, "device_request": device, "wrapper_sha256": "w"}

    def segment(self, ct, output, profile, progress, cancelled, options=None, allow_empty=False, **kwargs):
        (task,) = options["tasks"]
        self.ran.append(task)
        self.cards.append(getattr(kwargs.get("inference_path"), "id", None))
        if task in self.error:
            raise self.error[task]
        progress(f"Running {task}")
        organs = {
            "total": {name: mask for name, mask in self.made.organs.items() if "segment" not in name},
            "liver_segments": {name: mask for name, mask in self.made.organs.items() if "segment" in name},
        }
        masks = self.masks.get(task) or organs.get(task) or {}
        reference, structures = nib.load(ct), []
        run = Path(output) / f"run-{len(self.ran)}"
        run.mkdir()
        for name, mask in masks.items():
            path = run / f"{task}-{name}.nii.gz"
            imaging._save_mask(mask, reference, path)
            structures.append(dict(id=f"{task}:{name}", name=name, task=task, group="Test", color="#c08090", mask_file=str(path)))
        assert structures or allow_empty
        manifest = {"engine": "TotalSegmentator", "engine_version": "test", "model_fingerprint": self.fingerprint(None), "runtime": {"selected_device": "cpu"}}
        manifest |= {"run_id": run.name, "input_sha256": hash_file(Path(ct))}
        (Path(output) / "inference.json").write_text(json.dumps(manifest))
        return structures

    def find(self, ct_path, phrase, output_path, progress, cancelled, *, inference_path=None):
        self.phrases.append(phrase)
        self.cards.append(getattr(inference_path, "id", None))
        progress("Finding the described structure with VoxTell")
        if "voxtell" in self.error:
            raise self.error["voxtell"]
        imaging._save_mask(self.masks.get("voxtell", np.zeros(self.made.shape, bool)), nib.load(ct_path), output_path)
        card = {"device": "gpu", "gpu_name": self.measures or inference_path.gpu_name, "cuda_version": "test"} if inference_path else {"device": "cpu"}
        return {"model_id": "voxtell", "model_version": "test", **card}

    def release(self):
        self.released += 1


def rig(tmp_path, monkeypatch, made=None, **options):
    made = made or torso([Lesion(*item) for item in THREE], spacing=SPACING)
    app = create_app(Settings(tmp_path / "data", (tmp_path,), web_dir=tmp_path / "dist"))
    service = app.state.service
    models = Models(monkeypatch, made)
    service.interactive_runtime = models
    case_id, revision_id = add_case(service, made, **options)
    client = TestClient(app, base_url=BASE)
    return SimpleNamespace(
        app=app,
        service=service,
        models=models,
        made=made,
        case_id=case_id,
        revision_id=revision_id,
        client=client,
        base=f"/api/cases/{case_id}",
        searches=f"/api/cases/{case_id}/lesion-searches",
    )


@pytest.fixture
def case(tmp_path, monkeypatch):
    return rig(tmp_path, monkeypatch)


def drain(service):
    while job := service.store.claim():
        service.execute(job)


def search(case, text, **body):
    response = case.client.post(case.searches, json={"revision_id": case.revision_id, "text": text, **body})
    assert response.status_code == 200, response.text
    drain(case.service)
    return case.client.get(f"{case.searches}/{response.json()['search']['id']}").json()


def truth(case, *numbers):
    return np.isin(case.made.truth, numbers or (1, 2, 3))


# ---------------------------------------------------------------- the flow


def test_a_finding_is_searched_ranked_opened_as_a_draft_and_saved(case):
    case.models.masks = {"liver_lesions": {"liver_lesions": truth(case, 1, 2)}, "voxtell": truth(case)}
    before = case.client.get(f"{case.base}/revisions").json()
    found = search(case, "18 mm lesion in segment VI")
    assert found["state"] == "completed", found
    first, *rest = found["result"]["candidates"]
    assert (first["rank"], first["strength"], first["place"], first["side"]) == (1, "strong", "liver segment 6", "right")
    assert [entry["source"] for entry in first["sources"]] == ["totalsegmentator:liver_lesions", "voxtell"]
    assert {check["words"]: check["verdict"] for check in first["checks"]} == {"18 mm": "fits", "segment VI": "fits"}
    assert len(rest) == 2 and all(row["strength"] == "weak" for row in rest)
    assert case.models.phrases == ["liver lesion"]
    # Searching saved nothing.
    assert case.client.get(f"{case.base}/revisions").json() == before

    # The candidate shows through the ordinary viewer routes, over the case's own segments.
    alias = f"lesion-{found['id']}-1"
    shown = case.client.get(f"{case.base}/revisions/{alias}").json()
    assert [s["id"] for s in shown["structures"]][:-1] == [s["id"] for s in before[0]["structures"]]
    structure = shown["structures"][-1]
    assert structure["id"] == f"lesion:{found['id']}-1" and structure["name"] == "Lesion, liver segment 6"
    volume = case.client.get(f"{case.base}/revisions/{alias}/mask-volume", params={"structure_id": structure["id"]})
    assert volume.status_code == 200 and volume.json()["current"]["chunks"]

    # As a draft it starts as the candidate, ready to save as it is or to refine.
    opened = case.client.post(f"{case.searches}/{found['id']}/candidates/1/draft", json={"revision_id": case.revision_id})
    assert opened.status_code == 200, opened.text
    draft = opened.json()
    assert draft["new_structure"] and draft["seeded"] and draft["status"] == "predicting" and draft["prompts"] == []
    drain(case.service)
    draft = case.client.get(f"{case.base}/reviews/{draft['id']}").json()
    summary = draft["candidate"]["summary"]
    assert draft["status"] == "ready" and summary["after_voxels"] == summary["changed_voxels"] == np.count_nonzero(case.made.truth == 1)
    assert case.client.get(f"{case.base}/revisions").json() == before
    accepted = case.client.post(f"{case.base}/reviews/{draft['id']}/accept", json={"generation": draft["generation"]})
    assert accepted.status_code == 200, accepted.text
    drain(case.service)
    revisions = case.client.get(f"{case.base}/revisions").json()
    assert revisions[1:] == before
    saved = next(s for s in revisions[0]["structures"] if s["id"] == draft["structure_id"])
    assert saved["name"] == "Lesion, liver segment 6" and saved["voxel_count"] == summary["after_voxels"]
    seed = revisions[0]["operation"]["seed"]
    assert (seed["search_id"], seed["rank"], seed["sources"]) == (found["id"], 1, ["Liver lesions (TotalSegmentator)", "VoxTell"])

    # Saved as found, so the record names the search and claims no edit and no model run of its own.
    assert revisions[0]["operation"]["runtime"]["source"] == "lesion_search"
    assert revisions[0]["operation"]["after_mask_sha256"] == revisions[0]["operation"]["before_mask_sha256"] == seed["mask_sha256"]

    # The list still works after that save, over the new revision, for the next lesion on it.
    second = case.client.get(f"{case.base}/revisions/lesion-{found['id']}-2").json()
    assert second["parent_id"] == revisions[0]["id"] and len(second["structures"]) == len(revisions[0]["structures"]) + 1
    assert case.client.post(f"{case.searches}/{found['id']}/candidates/2/draft", json={"revision_id": case.revision_id}).status_code == 409
    assert case.client.post(f"{case.searches}/{found['id']}/candidates/2/draft", json={"revision_id": revisions[0]["id"]}).status_code == 200


def test_a_seeded_draft_is_refined_from_the_candidate(case):
    case.models.masks = {"voxtell": truth(case)}
    found = search(case, "20 mm lesion in the left kidney")
    draft = case.client.post(f"{case.searches}/{found['id']}/candidates/1/draft", json={"revision_id": case.revision_id}).json()
    drain(case.service)
    draft = case.client.get(f"{case.base}/reviews/{draft['id']}").json()
    case.service.interactive_runtime = runtime = FakeRuntime()
    point = {"id": "point-1", "kind": "point", "ras": found["result"]["candidates"][0]["point_ras"], "include": True}
    updated = case.client.patch(f"{case.base}/reviews/{draft['id']}", json={"expected_generation": draft["generation"], "prompts": [point]}).json()
    assert case.client.post(f"{case.base}/reviews/{draft['id']}/predict", json={"generation": updated["generation"]}).status_code == 200
    drain(case.service)
    _, mask_path, prompts, _, kwargs = runtime.calls[0]
    np.testing.assert_array_equal(imaging._binary(mask_path)[0], case.made.truth == 3)
    assert kwargs["options"]["start_empty"] is False and [prompt["id"] for prompt in prompts] == ["point-1"]
    ready = case.client.get(f"{case.base}/reviews/{draft['id']}").json()
    assert ready["status"] == "ready" and ready["candidate"]["summary"]["before_voxels"] == 0
    # Undo back to no marks shows the candidate again.
    undone = case.client.patch(f"{case.base}/reviews/{draft['id']}", json={"expected_generation": ready["generation"], "prompts": []}).json()
    assert undone["candidate"]["summary"]["after_voxels"] == np.count_nonzero(case.made.truth == 3)


def test_a_candidate_can_open_in_direct_edit_where_nninteractive_is_missing(case):
    case.models.masks = {"voxtell": truth(case)}
    found = search(case, "20 mm lesion in the left kidney")
    draft = case.client.post(f"{case.searches}/{found['id']}/candidates/1/draft", json={"revision_id": case.revision_id, "method": "direct"}).json()
    drain(case.service)
    ready = case.client.get(f"{case.base}/reviews/{draft['id']}").json()
    assert (ready["method"], ready["status"]) == ("direct", "ready") and ready["candidate"]["summary"]["after_voxels"]


@pytest.mark.parametrize("kind", GRIDS)
def test_the_mask_opened_is_the_lesion_the_text_names_on_every_grid(tmp_path, monkeypatch, kind):
    lesions = [Lesion("kidney_left", 20.0), Lesion("kidney_right", 20.0)]
    case = rig(tmp_path, monkeypatch, torso(lesions, kind=kind, spacing=SPACING), saved=("kidney",))
    case.models.masks = {"voxtell": truth(case)}
    for number, side in ((1, "left"), (2, "right")):
        found = search(case, f"20 mm lesion in the {side} kidney", anatomy=False)
        row = found["result"]["candidates"][0]
        assert (row["place"], row["side"], row["strength"]) == (f"{side} kidney", side, "strong")
        assert np.linalg.norm(np.array(row["centroid_ras"]) - lesions[number - 1].centre_ras) < 2
        structure = case.service.ct_revision(case.case_id, f"lesion-{found['id']}-1")["structures"][-1]
        mask, _, affine = imaging._binary(Path(structure["mask_file"]))
        np.testing.assert_array_equal(mask, case.made.truth == number)
        np.testing.assert_allclose(affine, case.made.affine, atol=1e-4)


# ---------------------------------------------------------------- sources


def test_every_available_source_is_read_and_the_others_say_why_not(case):
    case.models.error = {"kidney_cysts": RuntimeError("TotalSegmentator kidney_cysts failed (exit 1)")}
    case.models.masks = {"liver_lesions": {"liver_lesions": truth(case, 2)}}
    offered = case.client.get(f"{case.base}/revisions/{case.revision_id}/lesion-sources").json()
    assert {entry["id"]: entry["available"] for entry in offered["sources"]} == {
        "totalsegmentator:liver_lesions": True,
        "totalsegmentator:lung_nodules": False,
        "totalsegmentator:kidney_cysts": True,
        "voxtell": True,
        "nnunet:panther_lesion_candidates": False,
    }
    found = search(case, "28 mm lesion in the liver")
    states = {entry["id"].rpartition(":")[2]: (entry["state"], entry["marks"]) for entry in found["sources"]}
    # One failed, two are not here and one marked nothing, and the search went on with the rest.
    assert states == {
        "liver_lesions": ("searched", 1),
        "lung_nodules": ("not_installed", 0),
        "kidney_cysts": ("failed", 0),
        "voxtell": ("searched", 0),
        "panther_lesion_candidates": ("not_installed", 0),
    }
    assert "lung_nodules" not in case.models.ran
    assert next(entry for entry in found["sources"] if entry["state"] == "failed")["reason"] == "TotalSegmentator kidney_cysts failed (exit 1)"
    assert [row["place"] for row in found["result"]["candidates"]] == ["liver segment 8"]


@pytest.fixture
def card(tmp_path, monkeypatch):
    """A second, proven GPU beside the default device."""
    stub = stand_in(tmp_path / "card")
    activate(monkeypatch, stub)
    return stub


def test_a_search_runs_every_model_on_the_chosen_card(case, card):
    case.models.masks = {"liver_lesions": {"liver_lesions": truth(case, 1)}, "voxtell": truth(case)}
    offered = case.client.get(f"{case.base}/revisions/{case.revision_id}/lesion-sources").json()["inference_paths"]
    assert [(entry["id"], entry["available"]) for entry in offered] == [("default", True), (card.name, True)]

    found = search(case, "18 mm lesion in segment VI", inference_path=card.name)
    job = case.service.store.get("jobs", found["job_id"])
    assert public_job(job)["inference_path"]["label"] == GPU_NAME and "inference_path" not in job["payload"]
    assert {"liver_lesions", "kidney_cysts"} <= set(case.models.ran) and case.models.phrases == ["liver lesion"]
    assert set(case.models.cards) == {card.name}
    settings = {entry["id"]: entry["settings"] for entry in found["sources"] if entry["state"] == "searched"}
    assert len(settings) == 3 and {value["inference_path"] for value in settings.values()} == {card.name}

    # The default device is another device, so it reuses nothing the card made, and names no card.
    case.models.cards.clear()
    again = search(case, "18 mm lesion in segment VI")
    assert case.models.cards and set(case.models.cards) == {None}
    assert not any("inference_path" in (entry.get("settings") or {}) for entry in again["sources"])
    case.models.cards.clear()
    search(case, "18 mm lesion in segment VI", inference_path=card.name)
    assert case.models.cards == []


def test_a_card_that_is_not_the_proven_one_gives_no_marks(case, card):
    case.models.masks, case.models.measures = {"voxtell": truth(case)}, "Another GPU"
    found = search(case, "18 mm lesion in segment VI", sources=["voxtell"], anatomy=False, inference_path=card.name)
    (source,) = (entry for entry in found["sources"] if entry["id"] == "voxtell")
    assert source["state"] == "failed" and "Expected Test Added GPU" in source["reason"] and found["result"]["candidates"] == []
    # Nothing it made is kept for the next search.
    case.models.measures = None
    found = search(case, "18 mm lesion in segment VI", sources=["voxtell"], anatomy=False, inference_path=card.name)
    assert len(case.models.phrases) == 2 and len(found["result"]["candidates"]) == 3


def test_a_card_that_is_gone_stops_the_search_and_names_itself(case, card):
    body = {"revision_id": case.revision_id, "text": "18 mm lesion in segment VI"}
    refused = case.client.post(case.searches, json={**body, "inference_path": "missing"})
    assert refused.status_code == 400 and case.client.get(case.searches).json()["searches"] == []
    queued = case.client.post(case.searches, json={**body, "inference_path": card.name}).json()["search"]
    card.proof.unlink()
    drain(case.service)
    found = case.client.get(f"{case.searches}/{queued['id']}").json()
    assert found["state"] == "failed" and found["error"].startswith(f"{GPU_NAME} is no longer available") and found["result"] is None
    assert case.models.cards == []


def test_a_search_of_saved_segments_names_no_card(tmp_path, monkeypatch, card):
    made = torso([Lesion(*item) for item in THREE], spacing=SPACING)
    case = rig(tmp_path, monkeypatch, made, extra=[("custom", "a" * 32, "Mass at the hilum", made.truth == 3)])
    found = search(case, "20 mm lesion in the left kidney", sources=[f"saved:custom:{'a' * 32}"], anatomy=False, inference_path=card.name)
    job = case.service.store.get("jobs", found["job_id"])
    assert found["state"] == "completed" and "inference_path" not in job and job_lane(job) == "cpu"


def test_nothing_marked_is_an_answer(case):
    found = search(case, "28 mm lesion in the liver")
    assert found["state"] == "completed" and found["result"]["candidates"] == []
    assert all(entry["state"] in ("searched", "not_installed") for entry in found["sources"])


def test_only_the_chosen_sources_run_and_saved_ones_need_no_gpu(tmp_path, monkeypatch):
    made = torso([Lesion(*item) for item in THREE], spacing=SPACING)
    marks = [("panther", "lesion_candidates", "Lesion candidates (PANTHER)", made.truth > 0), ("custom", "a" * 32, "Mass at the hilum", made.truth == 3)]
    case = rig(tmp_path, monkeypatch, made, extra=marks)
    offered = case.client.get(f"{case.base}/revisions/{case.revision_id}/lesion-sources").json()["sources"]
    saved = [entry["id"] for entry in offered if entry["kind"] == "saved"]
    # Any lesion-like segment is a source by its name, and an organ is not.
    assert saved == ["saved:panther:lesion_candidates", f"saved:custom:{'a' * 32}"]
    response = case.client.post(case.searches, json={"revision_id": case.revision_id, "text": "20 mm lesion in the left kidney", "sources": saved})
    queued = case.service.store.get("jobs", response.json()["job"]["id"])
    assert job_lane(queued) == "cpu"
    drain(case.service)
    found = case.client.get(f"{case.searches}/{response.json()['search']['id']}").json()
    assert case.models.ran == case.models.phrases == [] and case.models.released == 0
    assert {entry["state"] for entry in found["sources"] if entry["kind"] == "model"} == {"not_run", "not_installed"}
    first = found["result"]["candidates"][0]
    assert first["place"] == "left kidney" and [entry["source"] for entry in first["sources"]] == saved
    # A model puts the search on the GPU lane.
    response = case.client.post(case.searches, json={"revision_id": case.revision_id, "text": "9 mm lesion", "sources": ["voxtell"]})
    assert job_lane(case.service.store.get("jobs", response.json()["job"]["id"])) == "gpu"


@pytest.mark.parametrize(
    "name, expected",
    [
        ("Lesion candidates (PANTHER)", True),
        ("Kidney cyst left (TotalSegmentator)", True),
        ("lung_nodules", True),
        ("Liver tumor", True),
        ("HCC metastases", True),
        ("Mass 2", True),
        ("Masseter left", False),
        ("Liver", False),
        ("Gluteus maximus left", False),
        ("Lung nodular pattern", False),
    ],
)
def test_a_segment_is_lesion_like_by_whole_words(name, expected):
    assert lesion_search.lesion_like(name) is expected


@pytest.fixture
def candidates_model(monkeypatch):
    """PANTHER, the optional CT model whose one segment is lesion candidates, counted as installed."""
    model = nnunet_models.MODELS["panther_lesion_candidates"]
    monkeypatch.setattr(nnunet_models, "installed", lambda item: item is model)
    return model


def ran(case, model, error, task=None, image=None):
    """A segment run of this scan that ended with `error`."""
    reference = image or case.service.store.revision(case.case_id, case.revision_id)["reference_image_id"]
    job = case.service.store.enqueue(case.case_id, "segment", {"options": {"tasks": [task or model.id]}, "reference_image_id": reference})
    case.service.store.update_job(job["id"], status="failed", stage="Failed", error=error)


def test_a_model_that_marked_nothing_is_told_from_one_that_failed_or_never_ran(case, candidates_model):
    case.models.masks = {"voxtell": truth(case)}

    def listed():
        sources = search(case, "18 mm lesion in segment VI", sources=["voxtell"], anatomy=False)["sources"]
        return next((entry["state"], entry["reason"]) for entry in sources if entry["name"] == candidates_model.label)

    never = ("not_run", "Run it from Segment to use it here.")
    assert listed() == never
    nothing = f"{candidates_model.name} marked nothing in this scan."
    ran(case, candidates_model, nothing, image="0" * 32)  # another scan of the case
    ran(case, candidates_model, nothing, task="mamamia_breast_tumour")
    assert listed() == never
    ran(case, candidates_model, nothing)
    assert listed() == ("searched", "Marked nothing in this scan.")
    ran(case, candidates_model, "PANTHER failed (exit 1)")
    assert listed() == ("not_run", "Its last run failed. Run it from Segment to use it here.")


def test_one_piece_of_a_saved_segment_opens_alone(tmp_path, monkeypatch, candidates_model):
    made = torso([Lesion(*item) for item in THREE], spacing=SPACING)
    case = rig(tmp_path, monkeypatch, made, extra=[(candidates_model.id, "lesion_candidates", candidates_model.label, made.truth > 0)])
    found = search(case, "20 mm lesion in the left kidney", sources=[f"saved:{candidates_model.id}:lesion_candidates"])
    # The model is listed once, by its segment, and the segment's three pieces are three rows.
    assert [entry["kind"] for entry in found["sources"] if "PANTHER" in entry["name"]] == ["saved"] and len(found["result"]["candidates"]) == 3
    draft = case.client.post(f"{case.searches}/{found['id']}/candidates/1/draft", json={"revision_id": case.revision_id}).json()
    drain(case.service)
    record = case.service.store.get("review_sessions", draft["id"])
    for path in (record["target"]["mask_file"], record["candidate"]["mask_file"]):
        np.testing.assert_array_equal(imaging._binary(Path(path))[0], made.truth == 3)


def test_a_saved_copy_of_a_model_run_is_not_a_second_opinion(tmp_path, monkeypatch):
    made = torso([Lesion(*item) for item in THREE], spacing=SPACING)
    case = rig(tmp_path, monkeypatch, made, extra=[("liver_lesions", "liver_lesions", "Liver lesions", made.truth == 2)])
    case.models.masks = {"liver_lesions": {"liver_lesions": truth(case, 2)}}
    found = search(case, "28 mm lesion in the liver")
    copy = next(entry for entry in found["sources"] if entry["kind"] == "saved")
    assert (copy["state"], copy["reason"]) == ("not_run", "The same mask as Liver lesions (TotalSegmentator).")
    assert [entry["source"] for entry in found["result"]["candidates"][0]["sources"]] == ["totalsegmentator:liver_lesions"]


def test_a_lesion_saved_from_a_search_is_not_a_second_opinion_in_the_next(case):
    """Its marks are the model's own, so the model would seem to be confirmed by another source."""
    case.models.masks = {"voxtell": truth(case)}
    found = search(case, "18 mm lesion in segment VI", sources=["voxtell"])
    draft = case.client.post(f"{case.searches}/{found['id']}/candidates/1/draft", json={"revision_id": case.revision_id}).json()
    drain(case.service)
    draft = case.client.get(f"{case.base}/reviews/{draft['id']}").json()
    assert case.client.post(f"{case.base}/reviews/{draft['id']}/accept", json={"generation": draft["generation"]}).status_code == 200
    drain(case.service)
    case.revision_id = case.client.get(case.base).json()["active_revision_id"]

    again = search(case, "18 mm lesion in segment VI")
    (saved,) = (source for source in again["sources"] if source["id"].startswith("saved:"))
    assert (saved["state"], saved["reason"]) == ("not_run", "The same marks as VoxTell.")
    assert [member["source"] for member in again["result"]["candidates"][0]["sources"]] == ["voxtell"]
    # Alone, it is what there is to search.
    alone = search(case, "18 mm lesion in segment VI", sources=[saved["id"]])
    assert [member["source"] for member in alone["result"]["candidates"][0]["sources"]] == [saved["id"]]


def panther_case(tmp_path, monkeypatch, marked, scores, extra=()):
    """A revision holding PANTHER's segment, whose run scored the lesions as `scores` says by number, or kept none."""
    made = torso([Lesion(*item) for item in THREE], spacing=SPACING)
    mask = marked(made)
    case = rig(tmp_path, monkeypatch, made, extra=[*extra, (PANTHER.id, "lesion_candidates", "Renamed by the reader: lesions", mask)])
    if scores is not None:
        chance = np.select([made.truth == number for number in scores], list(scores.values()), 0.0)
        kept = candidate_scores.saved(PANTHER, "run-1", panther.candidate_scores(mask, chance))

        def keep(record):
            next(entry for entry in record["structures"] if entry["id"] == PANTHER_SEGMENT)["candidate_scores"] = kept

        change_revision(case, keep)
    return case


PANTHER = nnunet_models.MODELS["panther_lesion_candidates"]
PANTHER_SEGMENT = f"{PANTHER.id}:lesion_candidates"
SCORES = {1: 0.91, 2: 0.58, 3: 0.734567891234}


def change_revision(case, change):
    record = case.service.store.revision(case.case_id, case.revision_id)
    change(record)
    with case.service.store.connection() as connection:
        connection.execute("UPDATE revisions SET data=? WHERE id=?", (json.dumps(record), case.revision_id))


def panther_members(found):
    """PANTHER's own entry in each row, by the row's place, and that no row or other source has a score."""
    members = {}
    for row in found["result"]["candidates"]:
        assert not {"score", "score_missing", "scored_by"} & set(row)
        for member in row["sources"]:
            if member["source"] == f"saved:{PANTHER_SEGMENT}":
                members[row["place"]] = (member["score"], member["score_missing"])
            else:
                assert "score" not in member and "score_missing" not in member
    return members


def test_a_search_gives_panthers_score_with_its_own_mark_and_not_with_the_row(tmp_path, monkeypatch):
    case = panther_case(tmp_path, monkeypatch, lambda made: made.truth > 0, SCORES)
    offered = case.client.get(f"{case.base}/revisions/{case.revision_id}/lesion-sources").json()["sources"]
    assert {entry["id"]: entry["scored_by"] for entry in offered if "scored_by" in entry} == {f"saved:{PANTHER_SEGMENT}": "PANTHER"}
    # VoxTell's marks are a voxel wider, so they are the ones shown.
    case.models.masks = {"voxtell": ndi.binary_dilation(truth(case))}
    found = search(case, "20 mm lesion in the left kidney", sources=["voxtell", f"saved:{PANTHER_SEGMENT}"])
    assert [entry["scored_by"] for entry in found["sources"] if "scored_by" in entry] == ["PANTHER"]
    for row in found["result"]["candidates"]:
        assert [(member["source"], member["shown"]) for member in row["sources"]] == [("voxtell", True), (f"saved:{PANTHER_SEGMENT}", False)]
    members = panther_members(found)
    assert members == {place: (pytest.approx(SCORES[number], abs=1e-12), None) for number, (place, _) in enumerate(PLACES, 1)}
    # The list read without a search gives the same numbers for the same pieces.
    listed = case.client.get(f"{case.base}/revisions/{case.revision_id}/lesion-candidates", params={"structure_id": PANTHER_SEGMENT}).json()
    assert sorted(row["score"] for row in listed["candidates"]) == sorted(score for score, _ in members.values())
    downloaded = case.client.get(f"{case.base}/lesion-searches.json").json()["searches"][0]
    assert panther_members({"result": downloaded}) == members


def test_the_list_without_a_search_measures_as_a_search_does(tmp_path, monkeypatch):
    case = panther_case(tmp_path, monkeypatch, lambda made: made.truth > 0, SCORES)
    found = search(case, "20 mm lesion in the left kidney", sources=[f"saved:{PANTHER_SEGMENT}"])
    listed = case.client.get(f"{case.base}/revisions/{case.revision_id}/lesion-candidates", params={"structure_id": PANTHER_SEGMENT}).json()
    same = ("slice_mm", "longest_mm", "volume_ml", "voxel_count", "slice", "slices", "centroid_ras", "point_ras", "point_slice", "bounds_ras")
    rows = {tuple(row["point_ras"]): {key: row[key] for key in same} for row in found["result"]["candidates"]}
    assert len(rows) == 3 and {tuple(row["point_ras"]): {key: row[key] for key in same} for row in listed["candidates"]} == rows
    assert listed["slice_count"] == found["result"]["slice_count"]


def cones(shape, axis):
    """Three pieces that narrow along the acquired slices, so each is widest on one slice with its centroid on another.

    One is widest on the scan's first slice, one inside, and one on the scan's last slice.
    """
    mask = np.zeros(shape, bool)
    planes = np.moveaxis(mask, axis, 0)
    last, middle = len(planes) - 1, len(planes) // 2
    row, column = (size // 2 for size in planes.shape[1:])
    for shift, slices in ((-14, range(9)), (0, range(middle, middle + 9)), (14, range(last, last - 9, -1))):
        for index, half in zip(slices, (6, 5, 5, 4, 4, 3, 2, 2, 1)):
            planes[index, row + shift - half : row + shift + half + 1, column - half : column + half + 1] = True
    return mask, {0, middle, last}


def without_point_slice(record):
    """As the version before saved it."""
    for row in record["result"]["candidates"]:
        del row["point_slice"]


@pytest.mark.parametrize("kind", GRIDS)
def test_a_row_names_the_slice_its_point_lies_on_also_in_a_search_from_before(tmp_path, monkeypatch, kind):
    case = rig(tmp_path, monkeypatch, torso([], kind=kind, spacing=SPACING), saved=("kidney",))
    affine, axis = case.made.affine, slice_axis(case.made.affine)
    mask, widest = cones(case.made.shape, axis)
    case.models.masks = {"voxtell": mask}
    found = search(case, "30 mm lesion", sources=["voxtell"], anatomy=False)
    rows = found["result"]["candidates"]
    assert len(rows) == 3 and {row["slice"] for row in rows} == widest
    for row in rows:
        voxel = np.linalg.solve(affine[:3, :3], np.array(row["point_ras"]) - affine[:3, 3])
        assert mask[tuple(np.rint(voxel).astype(int))]
        assert row["point_slice"] == round(voxel[axis]) != row["slice"]

    downloaded = case.client.get(f"{case.base}/lesion-searches.json").json()["searches"]
    case.service.store.change_lesion_search(case.case_id, found["id"], without_point_slice)
    assert case.client.get(f"{case.searches}/{found['id']}").json() == found
    assert case.client.get(f"{case.base}/lesion-searches.json").json()["searches"] == downloaded
    judged = case.client.put(f"{case.searches}/{found['id']}/verdict", json={"outcome": "candidate", "rank": 1}).json()
    assert judged["result"] == found["result"]
    # Neither reading nor a verdict rewrites what was saved.
    assert "point_slice" not in json.dumps(case.service.store.lesion_search(case.case_id, found["id"]))


def test_a_search_from_before_names_no_slice_when_its_scan_cannot_be_read(case):
    case.models.masks = {"voxtell": truth(case)}
    found = search(case, "20 mm lesion in the left kidney")
    case.service.store.change_lesion_search(case.case_id, found["id"], without_point_slice)
    scan = Path(case.service.store.revision(case.case_id, case.revision_id)["ct_file"])
    scan.rename(scan.with_name("moved.nii.gz"))
    read = case.client.get(f"{case.searches}/{found['id']}")
    assert read.status_code == 200
    assert [row["point_slice"] for row in read.json()["result"]["candidates"]] == [None] * 3


def test_an_edited_piece_has_no_score_in_a_search_and_its_neighbours_keep_theirs(tmp_path, monkeypatch):
    case = panther_case(tmp_path, monkeypatch, lambda made: made.truth > 0, SCORES)
    path = Path(next(e for e in case.service.store.revision(case.case_id, case.revision_id)["structures"] if e["id"] == PANTHER_SEGMENT)["mask_file"])
    edited = case.made.truth > 0
    edited[tuple(np.argwhere(case.made.truth == 2)[0])] = False
    imaging._save_mask(edited, nib.load(path), path)
    members = panther_members(search(case, "20 mm lesion in the left kidney", sources=[f"saved:{PANTHER_SEGMENT}"]))
    expected = [SCORES[1], None, SCORES[3]]
    assert [members[place][0] for place, _ in PLACES] == [score and pytest.approx(score, abs=1e-12) for score in expected]
    assert [members[place][1] for place, _ in PLACES] == [None, "edited", None]


def keep_lesion(case, found, rank=1):
    """A candidate opened and saved as the reader does it, as the source it is in the next search."""
    draft = case.client.post(f"{case.searches}/{found['id']}/candidates/{rank}/draft", json={"revision_id": case.revision_id}).json()
    drain(case.service)
    draft = case.client.get(f"{case.base}/reviews/{draft['id']}").json()
    assert case.client.post(f"{case.base}/reviews/{draft['id']}/accept", json={"generation": draft["generation"]}).status_code == 200
    drain(case.service)
    case.revision_id = case.client.get(case.base).json()["active_revision_id"]
    return f"saved:{draft['structure_id']}"


def put_first(case, source):
    """Move one segment to the front of its revision, and so of the saved sources."""
    change_revision(case, lambda record: record["structures"].sort(key=lambda entry: f"saved:{entry['id']}" != source))


def states(found):
    return {entry["id"]: entry["state"] for entry in found["sources"]}


def members(row):
    return [member["source"] for member in row["sources"]]


PANTHER_SOURCE = f"saved:{PANTHER_SEGMENT}"
LIVE = "totalsegmentator:liver_lesions"
SAVED_LIVER = ("liver_lesions", "liver_lesions", "Liver lesions")
LESION_2 = "28 mm lesion in the liver"


@pytest.mark.parametrize("first", ["copy", "panther"])
def test_a_lesion_kept_from_panther_is_not_a_second_opinion_wherever_it_stands(tmp_path, monkeypatch, first):
    case = panther_case(tmp_path, monkeypatch, lambda made: made.truth > 0, SCORES)
    text = "20 mm lesion in the left kidney"
    copy = keep_lesion(case, search(case, text, sources=[PANTHER_SOURCE]))
    # And one kept from that copy, with PANTHER not searched, is the same mark still.
    second = keep_lesion(case, search(case, text, sources=[copy]))
    put_first(case, copy if first == "copy" else PANTHER_SOURCE)
    found = search(case, text, sources=[copy, second, PANTHER_SOURCE])
    assert next(source for source in states(found) if source.startswith("saved:")) == (copy if first == "copy" else PANTHER_SOURCE)
    for kept in (entry for entry in found["sources"] if entry["id"] in (copy, second)):
        assert (kept["state"], kept["marks"], "scored_by" in kept) == ("not_run", 0, False) and kept["reason"].startswith("The same marks as ")
    best = found["result"]["candidates"][0]
    assert [(member["source"], member["score"]) for member in best["sources"]] == [(PANTHER_SOURCE, pytest.approx(SCORES[3], abs=1e-12))]
    # Without PANTHER it is a mark like any other, with no score of its own.
    alone = search(case, text, sources=[copy])
    assert panther_members(alone) == {} and len(alone["result"]["candidates"]) == 1


@pytest.mark.parametrize("pieces", [(2,), (1, 2, 3)], ids=["the-same-file", "one-piece-of-three"])
def test_panther_and_another_model_that_mark_the_same_voxels_are_two(tmp_path, monkeypatch, pieces):
    case = panther_case(tmp_path, monkeypatch, lambda made: np.isin(made.truth, pieces), SCORES)
    case.models.masks = {"liver_lesions": {"liver_lesions": truth(case, 2)}}
    found = search(case, LESION_2, sources=[LIVE, PANTHER_SOURCE])
    assert (states(found)[LIVE], states(found)[PANTHER_SOURCE]) == ("searched", "searched")
    assert members(found["result"]["candidates"][0]) == [LIVE, PANTHER_SOURCE]
    assert panther_members(found)["liver segment 8"] == (pytest.approx(SCORES[2], abs=1e-12), None)


@pytest.mark.parametrize("pieces", [(2,), (1, 2, 3)], ids=["the-same-file", "one-piece-of-three"])
@pytest.mark.parametrize("first", ["panther", "other"])
def test_two_models_saved_with_the_same_voxels_are_two_in_either_order(tmp_path, monkeypatch, first, pieces):
    made = torso([Lesion(*item) for item in THREE], spacing=SPACING)
    case = panther_case(tmp_path, monkeypatch, lambda made: np.isin(made.truth, pieces), SCORES, extra=[(*SAVED_LIVER, made.truth == 2)])
    other = "saved:liver_lesions:liver_lesions"
    order = [PANTHER_SOURCE, other] if first == "panther" else [other, PANTHER_SOURCE]
    put_first(case, order[0])
    found = search(case, LESION_2, sources=order)
    assert [source for source in states(found) if source.startswith("saved:")] == order
    assert members(found["result"]["candidates"][0]) == order
    assert panther_members(found)["liver segment 8"] == (pytest.approx(SCORES[2], abs=1e-12), None)
    # The same model's own run beside them is still one opinion with its saved segment.
    case.models.masks = {"liver_lesions": {"liver_lesions": truth(case, 2)}}
    found = search(case, LESION_2, sources=[LIVE, *order])
    assert states(found)[other] == "not_run" and members(found["result"]["candidates"][0]) == [LIVE, PANTHER_SOURCE]


def test_a_kept_lesion_is_a_copy_of_the_models_it_was_opened_from_and_of_no_other(tmp_path, monkeypatch):
    case = panther_case(tmp_path, monkeypatch, lambda made: made.truth == 2, SCORES)
    case.models.masks = {"liver_lesions": {"liver_lesions": truth(case, 2)}, "voxtell": truth(case, 2)}
    of_panther = keep_lesion(case, search(case, LESION_2, sources=[PANTHER_SOURCE]))
    of_both = keep_lesion(case, search(case, LESION_2, sources=[LIVE, PANTHER_SOURCE]))

    def row(*sources):
        (only,) = search(case, LESION_2, sources=list(sources))["result"]["candidates"]
        return members(only)

    # PANTHER's mark is a second opinion beside TotalSegmentator's, also when only its copy is searched.
    assert row(LIVE, of_panther) == [LIVE, of_panther]
    assert row(LIVE, of_both) == [LIVE]
    assert row(PANTHER_SOURCE, of_panther, of_both) == [PANTHER_SOURCE]
    assert row("voxtell", of_both) == ["voxtell", of_both]
    # A finding by organ is another model's, which no search runs.
    change_revision(case, lambda record: record["operation"]["seed"].update(type="disease_finding"))
    assert row(LIVE, of_both) == [LIVE, of_both]


@pytest.mark.parametrize("lost", ["nothing recorded", "the search is gone"])
def test_a_segment_of_unknown_origin_is_judged_as_before_scores(tmp_path, monkeypatch, lost):
    """Equal to a model this search runs, it is that model's. Equal to a saved segment, both count."""
    case = panther_case(tmp_path, monkeypatch, lambda made: made.truth == 2, SCORES)
    case.models.masks = {"liver_lesions": {"liver_lesions": truth(case, 2)}}
    kept = keep_lesion(case, search(case, LESION_2, sources=[PANTHER_SOURCE]))
    if lost == "nothing recorded":
        change_revision(case, lambda record: record["operation"].pop("seed"))
    else:
        change_revision(case, lambda record: record["operation"]["seed"].update(search_id="0" * 32))
    found = search(case, LESION_2, sources=[LIVE, kept])
    assert states(found)[kept] == "not_run" and members(found["result"]["candidates"][0]) == [LIVE]
    found = search(case, LESION_2, sources=[PANTHER_SOURCE, kept])
    assert members(found["result"]["candidates"][0]) == [PANTHER_SOURCE, kept]
    assert panther_members(found) == {"liver segment 8": (pytest.approx(SCORES[2], abs=1e-12), None)}


def test_a_segment_from_before_scores_is_searched_and_says_why_it_has_none(tmp_path, monkeypatch):
    case = panther_case(tmp_path, monkeypatch, lambda made: made.truth > 0, None)
    found = search(case, "20 mm lesion in the left kidney", sources=[f"saved:{PANTHER_SEGMENT}"])
    assert panther_members(found) == {place: (None, "not_recorded") for place, _ in PLACES}
    assert [entry["scored_by"] for entry in found["sources"] if "scored_by" in entry] == ["PANTHER"]

    # A search saved by the version before had none of these fields, and reads the same.
    def as_before(record):
        for source in record["sources"]:
            source.pop("scored_by", None)
        for row in record["result"]["candidates"]:
            for member in row["sources"]:
                member.pop("score", None), member.pop("score_missing", None)

    case.service.store.change_lesion_search(case.case_id, found["id"], as_before)
    assert case.client.get(f"{case.searches}/{found['id']}").json() == found
    assert case.client.get(case.searches).json()["searches"][0]["sources"] == found["sources"]
    stored = case.service.store.lesion_search(case.case_id, found["id"])
    assert "score" not in json.dumps(stored)  # Reading never rewrites it.


def test_a_second_finding_on_the_scan_reuses_every_model_run(case):
    case.models.masks = {"liver_lesions": {"liver_lesions": truth(case, 1, 2)}, "voxtell": truth(case)}
    search(case, "18 mm lesion in segment VI")
    ran, released = list(case.models.ran), case.models.released
    found = search(case, "28 mm lesion in segment VIII")
    assert case.models.ran == ran and case.models.phrases == ["liver lesion"] and case.models.released == released
    assert all(entry["settings"]["reused"] for entry in found["sources"] if entry["state"] == "searched")
    assert found["result"]["candidates"][0]["place"] == "liver segment 8"


def test_the_warm_review_worker_is_released_only_for_a_model_that_runs(case):
    search(case, "18 mm lesion in segment VI", sources=["totalsegmentator:liver_lesions"])
    assert case.models.released == 1


def test_missing_organs_are_segmented_to_place_lesions_and_never_saved(tmp_path, monkeypatch):
    case = rig(tmp_path, monkeypatch, saved=())
    case.models.masks = {"voxtell": truth(case)}
    before = case.client.get(f"{case.base}/revisions").json()
    unplaced = search(case, "18 mm lesion in segment VI", sources=["voxtell"], anatomy=False)
    assert case.models.ran == [] and unplaced["result"]["candidates"][0]["place"] is None
    assert unplaced["result"]["candidates"][0]["side"] is None
    placed = search(case, "18 mm lesion in segment VI", sources=["voxtell"])
    assert case.models.ran == ["total", "liver_segments"]
    first = placed["result"]["candidates"][0]
    assert (first["place"], first["side"], first["strength"]) == ("liver segment 6", "right", "strong")
    assert [entry["state"] for entry in placed["anatomy"]] == ["searched", "searched"]
    assert case.client.get(f"{case.base}/revisions").json() == before


@pytest.mark.parametrize("roll", [0, 40, 180, -100])
def test_a_rolled_patient_gets_the_same_sides_from_saved_and_from_new_organs(tmp_path, monkeypatch, roll):
    """The lesion on the other side must never be the strong match, whichever way the organs came."""
    lesions = [Lesion("liver_segment_2", 18.0, (-25, 0, -10)), Lesion("liver_segment_4", 18.0, (25, 0, -10))]
    made, rows = torso(lesions, spacing=SPACING, roll=roll, half=(150, 150, 128)), []
    for folder, saved in (("saved", ("liver", "small_bowel", "kidney", "vertebrae")), ("new", ())):
        case = rig(tmp_path / folder, monkeypatch, made, saved=saved)
        case.models.masks = {"voxtell": made.truth > 0}
        found = search(case, "18 mm lesion on the right", sources=["voxtell"])
        assert case.models.ran == ([] if saved else ["total"])
        rows.append([(row["side"], row["strength"], row["centroid_ras"]) for row in found["result"]["candidates"]])
        assert [row[:2] for row in rows[-1]] == [("right", "strong"), ("left", "weak")]
        assert np.linalg.norm(np.array(rows[-1][0][2]) - lesions[1].centre_ras) < 3
    assert rows[0] == rows[1]


@pytest.mark.parametrize("kind", ["ras", "oblique_mirrored", "sheared"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_kidneys_that_hide_the_roll_do_not_make_the_wrong_side_a_strong_match(tmp_path, monkeypatch, kind, sign):
    """One kidney lies further forward, so a body rolled by 30 degrees looks rolled by half of that."""
    lesion = Lesion("liver_segment_4", 18.0, (12 * sign, 35, -10))
    made = torso([lesion], kind=kind, spacing=(3.0, 3.0, 4.0), roll=30 * sign, half=(150, 150, 128), kidneys=(-50 + 17 * sign, -50 - 17 * sign))
    for folder, saved in (("saved", ("liver", "small_bowel", "kidney", "vertebrae")), ("new", ())):
        case = rig(tmp_path / folder, monkeypatch, made, saved=saved)
        case.models.masks = {"voxtell": made.truth > 0}
        row = search(case, f"18 mm lesion on the {'left' if sign > 0 else 'right'}", sources=["voxtell"])["result"]["candidates"][0]
        assert (row["side"], row["strength"]) == (None, "possible")


@pytest.mark.parametrize("saved", [("vertebrae", "liver", "kidney_left"), ("vertebrae", "kidney")], ids=["no pair", "nothing in front"])
def test_a_spine_alone_needs_more_anatomy_for_a_side(tmp_path, monkeypatch, saved):
    made = torso([Lesion("liver_segment_4", 18.0, (45, 0, -10))], spacing=SPACING)
    case = rig(tmp_path, monkeypatch, made, saved=saved)
    case.models.masks = {"voxtell": made.truth > 0}
    unplaced = search(case, "18 mm lesion on the right", sources=["voxtell"], anatomy=False)["result"]["candidates"][0]
    assert (unplaced["side"], unplaced["strength"], unplaced["checks"][1]["verdict"]) == (None, "possible", "not_checked")
    placed = search(case, "18 mm lesion on the right", sources=["voxtell"])["result"]["candidates"][0]
    assert case.models.ran == ["total"] and (placed["side"], placed["strength"]) == ("right", "strong")


def test_anatomy_that_cannot_run_leaves_the_place_unchecked(tmp_path, monkeypatch):
    case = rig(tmp_path, monkeypatch, saved=())
    monkeypatch.setattr(segmentation, "task_installed", lambda task, **_: task == "total")
    case.models.masks, case.models.error = {"voxtell": truth(case)}, {"total": RuntimeError("out of memory")}
    found = search(case, "18 mm lesion in segment VI", sources=["voxtell"])
    assert [(entry["id"], entry["state"]) for entry in found["anatomy"]] == [("total", "failed"), ("liver_segments", "not_installed")]
    assert found["result"]["candidates"][0]["checks"][1]["verdict"] == "not_checked" and found["result"]["candidates"][0]["strength"] == "possible"


def test_voxtell_is_asked_a_fixed_phrase_never_the_readers_words(case):
    for text, phrase in (
        (f"{SECRET}: 9 mm cyst in the left kidney", "kidney cyst"),
        ("hypodense hepatic lesion", "liver lesion"),
        ("6 mm RLL nodule", "lung nodule"),
        ("9 mm lesion in the spleen", "lesion"),
        ("gibberish", "lesion"),
    ):
        search(case, text, sources=["voxtell"], anatomy=False)
        assert case.models.phrases[-1] == phrase, text


def test_an_mr_offers_its_own_models_and_checks_no_density(tmp_path, monkeypatch):
    case = rig(tmp_path, monkeypatch, modality="MR")
    offered = case.client.get(f"{case.base}/revisions/{case.revision_id}/lesion-sources").json()["sources"]
    assert [entry["id"] for entry in offered if entry["id"].startswith(("totalsegmentator", "voxtell"))] == ["totalsegmentator:liver_lesions_mr", "voxtell"]
    # The optional MR lesion models are listed too, with how to use one.
    others = {entry["name"]: (entry["available"], bool(entry["reason"])) for entry in offered if entry["id"].startswith("nnunet:")}
    assert nnunet_models.MODELS["flames_ms_lesions"].label in others and set(others.values()) == {(False, True)}
    case.models.masks = {"voxtell": truth(case)}
    first = search(case, "28 mm hypodense lesion in segment VIII", sources=["voxtell"])["result"]["candidates"][0]
    assert first["mean_hu"] is None and {check["kind"]: check["verdict"] for check in first["checks"]}["density"] == "not_checked"


# ---------------------------------------------------------------- the reader's verdict


def test_a_verdict_keeps_the_rank_the_sources_and_every_change(case):
    case.models.masks = {"liver_lesions": {"liver_lesions": truth(case, 1, 2)}, "voxtell": truth(case)}
    found = search(case, f"{SECRET} 18 mm subcapsular spiculated lesion in segment VI")
    verdict = f"{case.searches}/{found['id']}/verdict"
    assert case.client.put(verdict, json={"outcome": "candidate", "rank": 2}).json()["verdict"]["rank"] == 2
    point = found["result"]["candidates"][0]["point_ras"]
    none = case.client.put(verdict, json={"outcome": "none", "point_ras": point}).json()["verdict"]
    assert (none["outcome"], none["rank"], none["point_ras"]) == ("none", None, point)
    assert case.client.put(verdict, json={"outcome": None}).json()["verdict"] is None
    case.client.put(verdict, json={"outcome": "candidate", "rank": 1})
    listed = case.client.get(case.searches).json()["searches"]
    assert (listed[0]["text"], listed[0]["candidates"], listed[0]["verdict"]["rank"]) == (found["text"], 3, 1) and "result" not in listed[0]

    download = case.client.get(f"{case.base}/lesion-searches.json")
    assert SECRET not in download.headers["content-disposition"] and download.headers["content-disposition"].endswith('-lesion-searches.json"')
    exported = download.json()["searches"][0]
    assert [entry["outcome"] for entry in exported["verdicts"]] == ["candidate", "none", None, "candidate"]
    # Enough to count later: what each source marked, what ran, and which rank was right.
    right = exported["candidates"][exported["verdict"]["rank"] - 1]
    assert [entry["source"] for entry in right["sources"]] == ["totalsegmentator:liver_lesions", "voxtell"]
    assert {entry["id"]: entry["settings"].get("phrase") for entry in exported["sources"] if entry["state"] == "searched"}["voxtell"] == "liver lesion"
    assert exported["facts"][0] == {"kind": "size", "value": [18.0, 18.0]} and exported["words_not_checked"] == 1
    for word in (*SECRET.split(), "subcapsular", "spiculated", "18 mm", '"text"', '"words"', '"by"'):
        assert word not in download.text, word


@pytest.mark.parametrize(
    "body, status",
    [
        ({"outcome": "candidate"}, 400),
        ({"outcome": "none", "rank": 1}, 400),
        ({"outcome": "candidate", "rank": 99}, 404),
        ({"outcome": "candidate", "rank": 0}, 422),
        ({"outcome": "candidate", "rank": 1, "point_ras": [0, 0, 0]}, 400),
        ({"outcome": "none", "point_ras": [9999, 0, 0]}, 400),
        ({"outcome": "none", "point_ras": [1, 2]}, 422),
        ({"outcome": "maybe"}, 422),
        ({}, 422),
    ],
)
def test_a_verdict_that_makes_no_sense_is_refused(case, body, status):
    case.models.masks = {"voxtell": truth(case)}
    found = search(case, "18 mm lesion in segment VI", sources=["voxtell"])
    assert case.client.put(f"{case.searches}/{found['id']}/verdict", json=body).status_code == status
    assert case.client.get(f"{case.searches}/{found['id']}").json()["verdict"] is None


def test_an_unfinished_search_takes_no_verdict_and_opens_nothing(case):
    started = case.client.post(case.searches, json={"revision_id": case.revision_id, "text": "9 mm lesion"}).json()["search"]
    assert started["state"] == "queued" and started["result"] is None
    assert case.client.put(f"{case.searches}/{started['id']}/verdict", json={"outcome": "none"}).status_code == 400
    assert case.client.get(f"{case.base}/revisions/lesion-{started['id']}-1").status_code == 404
    assert case.client.post(f"{case.searches}/{started['id']}/candidates/1/draft", json={"revision_id": case.revision_id}).status_code == 404
    assert case.client.get(f"{case.base}/lesion-searches.json").json()["searches"] == []


# ---------------------------------------------------------------- refusals and privacy


def test_requests_that_cannot_run_are_refused_without_repeating_the_text(case):
    def post(**body):
        return case.client.post(case.searches, json={"revision_id": case.revision_id, "text": f"{SECRET} 9 mm lesion", **body})

    for body, status in (
        ({"text": "   "}, 400),
        ({"text": f"{SECRET}\u0000"}, 400),
        ({"text": SECRET * 100}, 400),
        ({"sources": []}, 400),
        ({"sources": ["totalsegmentator:lung_nodules"]}, 400),
        ({"sources": ["saved:nothing"]}, 400),
        ({"revision_id": "0" * 32}, 404),
        ({"revision_id": f"lesion-{'0' * 32}-1"}, 400),
        ({"text": {"nested": SECRET}}, 422),
        ({"text": SECRET, "extra": SECRET}, 422),
    ):
        response = post(**body)
        assert response.status_code == status, (body, response.text)
        assert SECRET not in response.text
    assert case.client.get(case.searches).json() == {"searches": []}
    for alias in ("lesion-", f"lesion-{'0' * 32}-1", f"lesion-{'0' * 32}-0", f"lesion-{'0' * 32}-x"):
        assert case.client.get(f"{case.base}/revisions/{alias}").status_code == 404


def test_the_typed_text_stays_in_the_record(case, caplog, monkeypatch):
    case.models.masks, case.models.error = {"voxtell": truth(case)}, {"kidney_cysts": RuntimeError("failed")}
    stages, stage = [], case.service.stage
    monkeypatch.setattr(case.service, "stage", lambda job, name: (stages.append(name), stage(job, name)))
    with caplog.at_level(logging.DEBUG):
        found = search(case, f"{SECRET} 18 mm lesion in segment VI")
    draft = case.client.post(f"{case.searches}/{found['id']}/candidates/1/draft", json={"revision_id": case.revision_id}).json()
    assert found["text"].startswith(SECRET) and stages
    jobs = case.service.store.list("jobs", case.case_id)
    files = [str(path) for path in (case.service.settings.data_dir / "cases" / case.case_id).rglob("*")]
    for held in (caplog.text, json.dumps(stages), json.dumps(jobs), json.dumps([public_job(job) for job in jobs]), json.dumps(files), json.dumps(draft)):
        assert "Placeholder" not in held
    assert not any(b"Placeholder" in Path(path).read_bytes() for path in files if Path(path).is_file())


def test_one_case_cannot_reach_anothers_search(case):
    case.models.masks = {"voxtell": truth(case)}
    found = search(case, "18 mm lesion in segment VI", sources=["voxtell"])
    other = case.service.new_case("Another")["id"]
    assert case.client.get(f"/api/cases/{other}/lesion-searches/{found['id']}").status_code == 404
    assert case.client.put(f"/api/cases/{other}/lesion-searches/{found['id']}/verdict", json={"outcome": "none"}).status_code == 404
    assert case.client.get(f"/api/cases/{other}/revisions/lesion-{found['id']}-1").status_code == 404
    assert case.client.get(f"/api/cases/{other}/lesion-searches").json() == {"searches": []}


def test_a_saved_revision_is_needed_before_other_analyses_read_a_candidate(case):
    case.models.masks = {"voxtell": truth(case)}
    found = search(case, "18 mm lesion in segment VI", sources=["voxtell"])
    alias = f"{case.base}/revisions/lesion-{found['id']}-1"
    for path in ("agreement", "cinematic-reference", "model.glb", "slicer.zip", "export.html", "coronary-analysis"):
        assert case.client.get(f"{alias}/{path}").status_code in (400, 404), path


# ---------------------------------------------------------------- jobs, Trash and Delete forever


def test_cancelling_leaves_a_search_that_says_so(case, monkeypatch):
    started = case.client.post(case.searches, json={"revision_id": case.revision_id, "text": "9 mm lesion"}).json()
    running = case.service.store.claim("gpu")

    def cancel(*args, **kwargs):
        case.client.post(f"/api/jobs/{running['id']}/cancel")
        case.service.check_cancel(running)

    monkeypatch.setattr(segmentation, "segment", cancel)
    case.service.execute(running)
    shown = case.client.get(f"{case.searches}/{started['search']['id']}").json()
    assert (shown["state"], shown["result"]) == ("cancelled", None)


def test_a_restart_fails_a_running_search_and_keeps_a_finished_one(case):
    case.models.masks = {"voxtell": truth(case)}
    done = search(case, "18 mm lesion in segment VI", sources=["voxtell"])
    started = case.client.post(case.searches, json={"revision_id": case.revision_id, "text": "9 mm lesion"}).json()["search"]
    case.service.store.claim("gpu")
    case.service.store.recover()
    states = {entry["id"]: entry["state"] for entry in case.client.get(case.searches).json()["searches"]}
    assert states == {done["id"]: "completed", started["id"]: "failed"}


def test_marks_that_have_gone_say_so(case):
    case.models.masks = {"voxtell": truth(case)}
    found = search(case, "18 mm lesion in segment VI", sources=["voxtell"])
    (case.service.settings.data_dir / "cases" / case.case_id / "lesions" / found["id"] / "marks.npz").unlink()
    response = case.client.get(f"{case.base}/revisions/lesion-{found['id']}-1")
    assert response.status_code == 404 and "Search again" in response.json()["detail"]


@pytest.mark.parametrize("change", ["another", "cut", "moved"])
@pytest.mark.parametrize("restarted", [True, False])
def test_an_opened_mask_that_is_not_its_candidate_is_written_again(case, monkeypatch, change, restarted):
    case.models.masks = {"voxtell": truth(case)}
    found = search(case, "18 mm lesion in segment VI", sources=["voxtell"])
    folder = case.service.settings.data_dir / "cases" / case.case_id / "lesions" / found["id"]
    own, other = folder / "mask-1.nii.gz", folder / "mask-2.nii.gz"

    def shown(number):
        structure = case.service.ct_revision(case.case_id, f"lesion-{found['id']}-{number}")["structures"][-1]
        return imaging._binary(Path(structure["mask_file"]))

    want, image, affine = shown(1)
    assert not (want & shown(2)[0]).any()

    def spoil():
        if change == "another":
            shutil.copyfile(other, own)
        elif change == "cut":
            own.write_bytes(own.read_bytes()[:-40])
        else:
            nib.save(nib.Nifti1Image(want.astype(np.uint8), affine + np.outer((1, 0, 0, 0), (0, 0, 0, 5))), own)
        if restarted:
            monkeypatch.setattr(lesion_search, "_CHECKED", {})

    spoil()
    mask, _, where = shown(1)
    np.testing.assert_array_equal(mask, want)
    np.testing.assert_allclose(where, affine)
    spoil()
    draft = case.client.post(f"{case.searches}/{found['id']}/candidates/1/draft", json={"revision_id": case.revision_id}).json()
    baseline = Path(case.service.store.get("review_sessions", draft["id"])["target"]["mask_file"])
    np.testing.assert_array_equal(imaging._binary(baseline, image, affine)[0], want)
    # One that still fits is left as it is.
    before = own.stat().st_mtime_ns
    shown(1)
    assert own.stat().st_mtime_ns == before


def test_an_opened_mask_is_not_shown_without_the_marks_that_prove_it(case):
    case.models.masks = {"voxtell": truth(case)}
    found = search(case, "18 mm lesion in segment VI", sources=["voxtell"])
    alias = f"{case.base}/revisions/lesion-{found['id']}-1"
    assert case.client.get(alias).status_code == 200
    (case.service.settings.data_dir / "cases" / case.case_id / "lesions" / found["id"] / "marks.npz").unlink()
    response = case.client.get(alias)
    assert response.status_code == 404 and "Search again" in response.json()["detail"]


def test_trash_hides_searches_and_delete_forever_removes_rows_and_files(case):
    case.models.masks = {"voxtell": truth(case)}
    found = search(case, f"{SECRET} 18 mm lesion in segment VI", sources=["voxtell"])
    case.client.get(f"{case.base}/revisions/lesion-{found['id']}-1")
    folder = case.service.settings.data_dir / "cases" / case.case_id
    assert list(folder.glob("lesions/*/mask-1.nii.gz"))
    waiting = case.client.post(case.searches, json={"revision_id": case.revision_id, "text": "9 mm lesion"}).json()["job"]
    assert case.client.post(f"{case.base}/trash").status_code == 200
    assert case.service.store.get("jobs", waiting["id"])["status"] == "cancelled"
    for path in (case.searches, f"{case.searches}/{found['id']}", f"{case.base}/lesion-searches.json", f"{case.base}/revisions/lesion-{found['id']}-1"):
        assert case.client.get(path).status_code == 404
    assert case.client.post(f"/api/trash/{case.case_id}/restore").status_code == 200
    assert case.client.get(f"{case.searches}/{found['id']}").json()["result"]["candidates"]
    assert case.client.post(f"{case.base}/trash").status_code == 200
    assert case.client.post(f"/api/trash/{case.case_id}/purge", json={"confirm": True}).status_code == 200
    case.service.janitor.run_pass()
    assert not folder.exists()
    with case.service.store.connection() as con:
        assert con.execute("SELECT COUNT(*) FROM lesion_searches").fetchone()[0] == 0
        with pytest.raises(Exception, match="purged"):
            con.execute("INSERT INTO lesion_searches VALUES (?,?,?)", (identifier(), case.case_id, "{}"))


def test_an_older_builds_delete_takes_the_searches_and_a_case_save_does_not(case):
    case.models.masks = {"voxtell": truth(case)}
    search(case, "18 mm lesion in segment VI", sources=["voxtell"])
    # Saving a case replaces its row, which must not read as deleting it.
    case.service.store.save("cases", case.service.store.get("cases", case.case_id))
    assert len(case.client.get(case.searches).json()["searches"]) == 1
    with case.service.store.connection() as con:
        con.execute("DELETE FROM cases WHERE id=?", (case.case_id,))
        assert con.execute("SELECT COUNT(*) FROM lesion_searches").fetchone()[0] == 0


def test_signed_in_readers_share_searches_and_the_audit_holds_no_text(tmp_path, monkeypatch):
    made = torso([Lesion(*item) for item in THREE], spacing=SPACING)
    app = create_app(Settings(tmp_path / "data", (tmp_path,), web_dir=tmp_path / "dist", auth="password"))
    models = Models(monkeypatch, made)
    models.masks = {"voxtell": made.truth > 0}
    service = app.state.service
    service.interactive_runtime = models
    case_id, revision_id = add_case(service, made)
    base = f"/api/cases/{case_id}/lesion-searches"
    assert TestClient(app, base_url=BASE).get(base).status_code == 401
    reader = account(app, role="member")
    started = reader.post(base, json={"revision_id": revision_id, "text": f"{SECRET} 18 mm lesion", "sources": ["voxtell"]}).json()["search"]
    drain(service)
    assert reader.put(f"{base}/{started['id']}/verdict", json={"outcome": "candidate", "rank": 1}).status_code == 200
    assert reader.get(f"/api/cases/{case_id}/lesion-searches.json").status_code == 200
    with service.store.connection() as con:
        audit = [dict(row) for row in con.execute("SELECT action,actor_id,detail FROM audit_events WHERE case_id=? ORDER BY seq", (case_id,))]
    assert [entry["action"] for entry in audit if "lesion" in entry["action"]] == ["lesion.search", "lesion.verdict", "export.lesions"]
    assert "Placeholder" not in json.dumps(audit)
    assert service.store.lesion_search(case_id, started["id"])["verdicts"][0]["by"] == reader.user_id


def test_the_process_that_serves_a_search_never_imports_pytorch(tmp_path):
    """From the source list to a ranked result, as the server runs it, with only the model runs replaced."""
    script = """
import sys
from pathlib import Path
import pytest
from test_lesion_search import rig, search, truth
with pytest.MonkeyPatch.context() as patch:
    case = rig(Path(sys.argv[1]), patch, saved=())
    patch.undo()  # so the source list below is read from the real registry
    assert case.client.get(f"{case.base}/revisions/{case.revision_id}/lesion-sources").json()["sources"]
with pytest.MonkeyPatch.context() as patch:
    (Path(sys.argv[1]) / "again").mkdir()
    case = rig(Path(sys.argv[1]) / "again", patch, saved=())
    case.models.masks = {"voxtell": truth(case)}
    assert search(case, "18 mm lesion in segment VI")["result"]["candidates"]
assert not {"torch", "nnunetv2", "nnInteractive", "voxtell"} & set(sys.modules)
"""
    tests = Path(__file__).resolve().parent
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join((str(tests.parent), str(tests)))}
    done = subprocess.run([sys.executable, "-c", script, str(tmp_path)], cwd=tests.parent, env=environment, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
