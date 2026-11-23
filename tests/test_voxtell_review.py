"""Descriptions in AI assist drafts, with a deterministic engine in place of VoxTell and nnInteractive."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_interactive_review import FakeRuntime, example, execute_next

from scan3d import imaging, voxtell
from scan3d.api import create_app
from scan3d.store import job_lane, public_job


TEXT = {"id": "text-1", "kind": "text", "include": True, "text": "left kidney"}
BANK = ("left kidney", "left kidney cyst", "liver")


@pytest.fixture
def described(monkeypatch):
    """VoxTell installed with a three-phrase bank and no free-text encoder."""
    state = {"available": True, "reason": None, "installed": True, "model_available": True, "free_text": False, "phrases": len(BANK)}
    monkeypatch.setattr(voxtell, "_phrases", lambda: (frozenset(BANK), tuple(sorted(BANK, key=lambda phrase: (len(phrase), phrase)))))
    monkeypatch.setattr(voxtell, "status", lambda: dict(state, license=voxtell.LICENSE, model_id="voxtell", version="hf-4e3afba"))
    return state


class TextRuntime(FakeRuntime):
    """Finds one block, clear of both masks, for any description, or nothing, and reports the step as the engine does."""

    def __init__(self, found=(slice(8, 11), slice(6, 9), slice(2, 6))):
        super().__init__()
        self.found = found

    def predict(self, ct_path, mask_path, prompts, output_path, progress, cancelled, session_key, **kwargs):
        self.calls.append((ct_path, mask_path, prompts, session_key, kwargs))
        progress("Finding the described structure with VoxTell, part 1 of 1")
        image, affine = imaging._image(ct_path)
        mask, _, _ = imaging._binary(mask_path, image, affine)
        found = np.zeros_like(mask)
        if self.found is not None:
            found[self.found] = True
        include = prompts[-1]["include"]
        if kwargs["options"]["start_empty"]:
            mask[:] = False
        mask = mask | found if include else mask & ~found
        imaging._save_mask(mask, image, output_path)
        step = {"kind": "text", "include": include, "embedding": "bank", "found_voxels": int(found.sum()), "patches": 1, "seconds": 0.1, "on_device": False}
        return {"engine": "fake-nninteractive", "version": "test", "checkpoint_sha256": "a" * 64, "device": "test-boundary", "batch_statistics": [step]}


def test_a_description_runs_on_the_gpu_lane_and_saves_a_corrected_revision(example, described, monkeypatch):
    service, case, base, _ = example
    service.interactive_runtime = runtime = TextRuntime()
    stages = []
    stage = service.stage
    monkeypatch.setattr(service, "stage", lambda job, name: (stages.append(name), stage(job, name)))
    draft = service.reviews.create(case["id"], base["id"], "total:liver")
    draft = service.reviews.update(case["id"], draft["id"], 0, [TEXT])
    # Include only adds is never recorded on a description's step.
    job = service.reviews.predict(case["id"], draft["id"], draft["generation"], polarity_guard=True)
    assert job_lane(job) == "gpu" and job["payload"]["batches"] == [{"end": 1, "autozoom": True, "full_refine": False}]
    done = execute_next(service, job)
    assert done["status"] == "completed", done
    assert runtime.calls[0][2] == [TEXT]
    ready = service.reviews.get(case["id"], draft["id"])
    assert ready["candidate"]["summary"]["added_voxels"] == 36 and ready["candidate"]["warnings"] == []
    # Typed text can hold patient details: never in a public job or a stage.
    assert stages and not any("kidney" in name for name in stages)
    assert "kidney" not in json.dumps(public_job(done))
    saved = execute_next(service, service.reviews.accept(case["id"], draft["id"], ready["generation"]))
    revision = service.store.revision(case["id"], saved["revision_id"])
    assert revision["source"] == "nninteractive_correction" and revision["review_status"] == "corrected"
    assert revision["operation"]["prompts"] == [TEXT]


def test_a_description_is_a_step_of_its_own_and_only_in_ai_assist(example, described):
    service, case, base, point = example
    draft = service.reviews.create(case["id"], base["id"], "total:liver")
    draft = service.reviews.update(case["id"], draft["id"], 0, [point, TEXT, dict(point, id="point-2", include=True)])
    # The marks around it run as steps of their own, and only they take Include only adds.
    job = service.reviews.predict(case["id"], draft["id"], draft["generation"], polarity_guard=True)
    assert job["payload"]["batches"] == [
        {"end": 1, "autozoom": True, "full_refine": False, "polarity_guard": True},
        {"end": 2, "autozoom": True, "full_refine": False},
        {"end": 3, "autozoom": True, "full_refine": False, "polarity_guard": True},
    ]
    draft = service.reviews.update(case["id"], draft["id"], job["payload"]["generation"], [TEXT])
    with pytest.raises(ValueError, match="Run the description first"):
        service.reviews.predict(case["id"], draft["id"], draft["generation"], full_refine=True)
    direct = service.reviews.create(case["id"], base["id"], "total:kidney_left", method="direct")
    with pytest.raises(ValueError, match="Direct editing"):
        service.reviews.update(case["id"], direct["id"], 0, [TEXT])


@pytest.mark.parametrize("change", ["options", "remove"])
def test_marks_left_pending_around_a_description_run_again(example, described, change):
    # An options change drops every Apply step, and Remove mark every step from the removed mark on.
    service, case, base, point = example
    service.interactive_runtime = TextRuntime()
    later = dict(point, id="point-2")
    draft = service.reviews.create(case["id"], base["id"], "total:liver")
    for prompts in ([point], [point, TEXT], [point, TEXT, later])[: 2 if change == "options" else 3]:
        draft = service.reviews.update(case["id"], draft["id"], draft["generation"], prompts)
        assert execute_next(service, service.reviews.predict(case["id"], draft["id"], draft["generation"]))["status"] == "completed"
        draft = service.reviews.get(case["id"], draft["id"])
    if change == "options":
        draft = service.reviews.update(case["id"], draft["id"], draft["generation"], draft["prompts"], options={"autozoom": False, "start_empty": False})
    else:
        draft = service.reviews.update(case["id"], draft["id"], draft["generation"], [TEXT, later])
    assert draft["batches"] == []
    job = service.reviews.predict(case["id"], draft["id"], draft["generation"])
    autozoom = change != "options"
    assert job["payload"]["batches"] == [{"end": 1, "autozoom": autozoom, "full_refine": False}, {"end": 2, "autozoom": autozoom, "full_refine": False}]
    assert execute_next(service, job)["status"] == "completed"


def test_an_unknown_or_malformed_description_is_refused_at_patch_without_repeating_it(example, described):
    service, case, base, point = example
    app = create_app(service.settings)
    url = f"/api/cases/{case['id']}/reviews"
    with TestClient(app, base_url="http://127.0.0.1") as http:
        draft = http.post(url, json={"revision_id": base["id"], "structure_id": "total:liver"}).json()
        url += f"/{draft['id']}"
        for text in ("zebra kidney", "zebra " * 40, "zebra  kidney"):
            refused = http.patch(url, json={"expected_generation": 0, "prompts": [dict(TEXT, text=text)]})
            assert refused.status_code == 400 and "zebra" not in refused.text
        # A schema error would otherwise list the submitted text as each prompt kind's input.
        refused = http.patch(url, json={"expected_generation": 0, "prompts": [dict(TEXT, text="zebra kidney", id="x" * 81)]})
        assert refused.status_code == 422 and "zebra" not in refused.text
        assert http.patch(url, json={"expected_generation": 0, "prompts": [dict(TEXT, text="zebra kidney")]}).json()["detail"] == voxtell.UNKNOWN
        assert http.patch(url, json={"expected_generation": 0, "prompts": [TEXT]}).status_code == 200
        # A description already in the draft is kept when VoxTell goes, so the draft still opens.
        described.update(available=False, reason="VoxTell is not installed")
        assert http.patch(url, json={"expected_generation": 1, "prompts": [TEXT, point]}).status_code == 200
        assert http.patch(url, json={"expected_generation": 2, "prompts": [dict(TEXT, id="text-2")]}).json()["detail"] == "VoxTell is not installed"


def test_status_and_suggestions_follow_voxtell(example, described):
    service, _, _, _ = example
    with TestClient(create_app(service.settings), base_url="http://127.0.0.1") as http:
        status = http.get("/api/interactive/status").json()
        assert status["capabilities"]["text"] and status["text"]["available"] and status["text"]["license"] == "CC BY-NC-SA 4.0"
        # In the body, never the URL, which a reverse proxy's access log records.
        suggest = "/api/interactive/text-suggestions"
        assert http.post(suggest, json={"q": "KID"}).json() == {"suggestions": ["left kidney", "left kidney cyst"]}
        assert http.post(suggest, json={"q": " "}).json() == {"suggestions": []}
        assert http.get(suggest, params={"q": "kid"}).status_code == 405
        for body, code in (({"q": "kid", "limit": "zebra"}, 422), ({"q": ["zebra"]}, 422), ({"q": "zebra" * 41}, 400)):
            refused = http.post(suggest, json=body)
            assert refused.status_code == code and "zebra" not in refused.text
        described.update(available=False, installed=False, reason="VoxTell is not installed")
        assert not http.get("/api/interactive/status").json()["capabilities"]["text"]
        assert http.post(suggest, json={"q": "kid"}).json() == {"suggestions": []}


def test_a_description_that_finds_nothing_warns(example, described):
    service, case, base, _ = example
    service.interactive_runtime = TextRuntime(found=None)
    draft = service.reviews.create(case["id"], base["id"], "total:liver")
    draft = service.reviews.update(case["id"], draft["id"], 0, [TEXT])
    assert execute_next(service, service.reviews.predict(case["id"], draft["id"], draft["generation"]))["status"] == "completed"
    assert service.reviews.get(case["id"], draft["id"])["candidate"]["warnings"] == ["VoxTell found nothing for this description."]


@pytest.mark.parametrize("include", [False, True], ids=["exclude", "include"])
def test_only_an_exclude_description_skips_the_far_from_every_mark_check(example, described, include):
    service, case, base, _ = example
    cut = (slice(2, 7), slice(2, 7), slice(2, 5))
    service.interactive_runtime = TextRuntime(found=cut)
    draft = service.reviews.create(case["id"], base["id"], "total:liver")
    # An Include description only adds, so its removals come from the marks' steps or, as here, from
    # starting empty, and the check still applies. An Exclude one's would all read as far from every mark.
    options = {"autozoom": True, "start_empty": include}
    draft = service.reviews.update(case["id"], draft["id"], 0, [dict(TEXT, include=include)], options=options)
    assert execute_next(service, service.reviews.predict(case["id"], draft["id"], draft["generation"]))["status"] == "completed"
    result = service.reviews.get(case["id"], draft["id"])["candidate"]
    assert result["summary"]["removed_voxels"] == (50 if include else 75)
    far = "AI assist removed 40% of the original mask's interior more than 40 mm from every mark; check the whole structure before saving"
    assert result["warnings"] == ([far] if include else [])
