"""A run's warnings stay while any structure it made remains, and go with the last one, however the next revision is made."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from scan3d import dicom_seg_import, dicom_seg_jobs, imaging, segmentation, segmentation_options, slicer_io
from scan3d.config import Settings
from scan3d.demo import create_demo
from scan3d.fileio import atomic_json
from scan3d.service import Service
from scan3d.store import identifier, public_revision

SHAPE = (16, 16, 16)
GRID = np.array([[-1.5, 0.2, 0.0, 10.0], [0.2, 1.5, 0.3, -20.0], [0.0, -0.3, 2.0, -30.0], [0.0, 0.0, 0.0, 1.0]])
MOVED = "Part of {} re-ran with results in system memory on Second GPU, usually because GPU memory ran out. The run took longer."
EMPTY = "Empty label omitted: {}; inspect scan coverage"
CUT = "The liver comes close to the edge of the scan."


@pytest.fixture
def rig(tmp_path, monkeypatch):
    """An image-only CT case whose segment jobs use a fake engine. Each task gives its labels and its warnings."""
    service = Service(Settings(tmp_path / "data", (tmp_path,), web_dir=tmp_path / "dist"))
    outputs = {
        "total": (["liver", "spleen"], [CUT]),
        "lung_vessels": (["lung_arteries"], [MOVED.format("lung_vessels")]),
        "total_v3": (["liver"], []),
    }

    def fingerprint(profile, options=None, **_):
        digest = hashlib.sha256(json.dumps([options, outputs], sort_keys=True).encode()).hexdigest()
        return {"versions": {}, "device_request": "gpu", "wrapper_sha256": digest, "weights_complete": True, "digest": digest}

    def segment(ct_path, output_dir, profile, progress, cancelled, options=None, **_):
        run = Path(output_dir) / f"run-{identifier()}"
        reference = nib.load(ct_path)
        structures, qc = [], []
        for task in options["tasks"]:
            labels, warnings = outputs[task]
            qc += warnings
            for index, label in enumerate(labels):
                mask = np.zeros(reference.shape, dtype=np.uint8)
                mask[3:9, 3:9, 2 + index : 9 + index] = 1
                path = run / task / f"{label}.nii.gz"
                imaging._save_mask(mask, reference, path)
                structures.append(dict(id=f"{task}:{label}", name=f"{label} ({task})", task=task, group="Fixture", color="#a1b2c3", mask_file=str(path)))
        manifest = {
            "run_id": run.name,
            "status": "completed",
            "input_sha256": segmentation._digest(ct_path),
            "options": options,
            "qc": qc,
            "model_fingerprint": fingerprint(profile, options),
            "structure_names": "anatomical_groups",
            "tasks": [{"task": task, "status": "completed", "labels": outputs[task][0]} for task in options["tasks"]],
        }
        for path in (Path(output_dir) / "inference.json", run / "inference.json"):
            atomic_json(path, manifest)
        return structures

    monkeypatch.setattr(segmentation, "model_fingerprint", fingerprint)
    monkeypatch.setattr(segmentation, "segment", segment)
    monkeypatch.setattr(segmentation_options, "license_configured", lambda: True)
    case = service.new_case("Synthetic warnings")
    source = service.store.case_dir(case["id"]) / "converted"
    source.mkdir()
    ct = nib.Nifti1Image(np.full(SHAPE, 40, np.int16), GRID)
    ct.header.set_xyzt_units("mm")
    nib.save(ct, source / "reference.nii.gz")
    service.store.commit_revision(service.build_ct_revision(case["id"], source / "reference.nii.gz"))
    return service, case["id"], outputs


def active(service, case_id):
    return service.store.revision(case_id, service.store.get("cases", case_id)["active_revision_id"])


def execute(service, job):
    claimed = service.store.claim()
    assert claimed["id"] == job["id"]
    service.execute(claimed)
    done = service.store.get("jobs", job["id"])
    assert done["status"] == "completed", done["error"]
    return done


def segment(rig, *tasks, **options):
    service, case_id, _ = rig
    execute(service, service.segment_case(case_id, active(service, case_id)["id"], tasks=list(tasks), **options))
    return active(service, case_id)


def notes(revision):
    """A revision's warnings without its masks' own check notes."""
    return [line for line in revision["qc"] if line not in {own for structure in revision["structures"] for own in structure["qc"]}]


def forget(service, *revisions):
    """Turn saved revisions into ones an earlier build saved: only the last run's warnings, and no list of them."""
    for revision in revisions:
        old = {key: value for key, value in revision.items() if key != "run_warnings"}
        lines = [*(revision["inference_manifest"] or {}).get("qc", []), *(revision["operation"] or {}).get("warnings", [])]
        old["qc"] = sorted({*lines, *(line for structure in revision["structures"] for line in structure["qc"])})
        service.store.save("revisions", old)


# ---------------------------------------------------------------- segmentation runs


def test_another_task_keeps_the_first_runs_warning_until_its_structures_are_replaced(rig):
    service, case_id, outputs = rig
    first = segment(rig, "total")
    assert notes(first) == [CUT]
    both = segment(rig, "lung_vessels")
    assert notes(both) == sorted([CUT, MOVED.format("lung_vessels")])
    # Another TotalSegmentator task takes the liver by name. The spleen is still the first run's.
    taken = segment(rig, "total_v3")
    assert {entry["id"] for entry in taken["structures"]} == {"total:spleen", "lung_vessels:lung_arteries", "total_v3:liver"}
    assert notes(taken) == sorted([CUT, MOVED.format("lung_vessels")])
    outputs["total"] = (["liver", "spleen"], [])
    clean = segment(rig, "total")
    assert notes(clean) == [MOVED.format("lung_vessels")]
    outputs["lung_vessels"] = (["lung_arteries"], [])
    assert notes(segment(rig, "lung_vessels")) == []
    # No save touched an earlier one, and going back to one builds on its own warnings.
    assert service.store.revision(case_id, both["id"]) == both and service.store.revision(case_id, first["id"]) == first
    service.store.activate(case_id, both["id"])
    assert notes(segment(rig, "lung_vessels")) == [CUT]


def test_a_repeated_run_shows_its_warning_once(rig):
    segment(rig, "total")
    again = segment(rig, "total")
    assert again["qc"].count(CUT) == 1 and len(again["qc"]) == len(set(again["qc"]))
    assert len(again["run_warnings"]) == 1


def test_a_warning_that_names_its_task_goes_with_that_task_and_not_with_the_rest_of_the_run(rig):
    service, case_id, outputs = rig
    outputs["total"] = (["liver"], [MOVED.format("total"), EMPTY.format("total:spleen")])
    outputs["lung_vessels"] = ([], [EMPTY.format("lung_vessels:lung_arteries")])
    outputs["body"] = (["body_trunc"], [])
    nothing_found = [EMPTY.format("lung_vessels:lung_arteries")]
    first = segment(rig, "total", "lung_vessels", "body")
    assert notes(first) == sorted([*outputs["total"][1], *nothing_found])
    # Whole body again, clean: its own lines would now describe the new masks wrongly.
    outputs["total"] = (["liver", "spleen"], [])
    second = segment(rig, "total")
    # A task that marked nothing has no structure to hold its line, so the rest of its run does.
    assert notes(second) == nothing_found
    # Until that task is run again.
    outputs["lung_vessels"] = (["lung_arteries"], [])
    assert notes(segment(rig, "lung_vessels")) == []


def test_a_report_run_keeps_the_warnings_of_the_segments_it_spares(rig):
    service, case_id, outputs = rig
    outputs["total"] = (["aorta", "liver"], [CUT])
    outputs["heartchambers_highres"] = (["pulmonary_artery", "aorta"], [MOVED.format("heartchambers_highres")])
    segment(rig, "total")
    revision = segment(rig, "heartchambers_highres", report="pulmonary")
    assert revision["operation"]["spared"] == ["heartchambers_highres:aorta"]
    assert {"total:aorta", "heartchambers_highres:pulmonary_artery"} <= {entry["id"] for entry in revision["structures"]}
    assert notes(revision) == sorted([CUT, MOVED.format("heartchambers_highres")])


def test_a_phantom_says_so_after_a_model_has_run_on_it(rig):
    service, _, _ = rig
    case_id = create_demo(service)["id"]
    [synthetic] = [line for line in active(service, case_id)["qc"] if line.startswith("Synthetic")]
    execute(service, service.segment_case(case_id, active(service, case_id)["id"], tasks=["lung_vessels"]))
    assert {synthetic, MOVED.format("lung_vessels")} <= set(active(service, case_id)["qc"])


# ---------------------------------------------------------------- edits, imports and restored outputs


def test_an_edit_and_a_slicer_correction_keep_every_runs_warning(rig, monkeypatch):
    service, case_id, _ = rig
    segment(rig, "total")
    both = segment(rig, "lung_vessels")
    expected = notes(both)
    box = {"type": "erase_region", "bounds_ras": imaging._world(GRID, [[3, 3, 3], [4, 9, 9]]).tolist()}
    box["bounds_ras"] = np.sort(np.asarray(box["bounds_ras"]), axis=0).tolist()
    execute(service, service.store.enqueue(case_id, "refine", {"revision_id": both["id"], "structure_id": "total:liver", "operation": box}))
    refined = active(service, case_id)
    assert refined["source"] == "refinement" and notes(refined) == expected
    monkeypatch.setattr(slicer_io, "import_segmentation", lambda ct, seg, structures, *_, **__: [dict(entry) for entry in structures])
    execute(service, service.store.enqueue(case_id, "correction", {"revision_id": refined["id"], "seg_file": "unused"}))
    corrected = active(service, case_id)
    assert corrected["source"] == "slicer_correction" and notes(corrected) == expected


def test_a_structure_that_is_gone_takes_its_runs_warning_with_it(rig):
    service, case_id, _ = rig
    segment(rig, "total")
    both = segment(rig, "lung_vessels")

    def without(parent, *ids):
        kept = [entry for entry in parent["structures"] if entry["id"] not in ids]
        revision = service.build_revision(case_id, Path(parent["ct_file"]), kept, "slicer_correction", parent=parent["id"], inference_manifest=None)
        service.store.commit_revision(revision)
        return revision

    one = without(both, "total:liver")
    assert notes(one) == notes(both)
    assert notes(without(one, "total:spleen")) == [MOVED.format("lung_vessels")]


def test_an_imported_seg_keeps_the_warnings_and_so_does_the_save_after_it(rig, monkeypatch, tmp_path):
    service, case_id, outputs = rig
    parent = segment(rig, "total")
    expected = notes(parent)
    imported = dict(parent["structures"][0], id="dicom_seg:one", name="Imported", task="dicom_seg")
    monkeypatch.setattr(dicom_seg_jobs, "_verify", lambda service, job: parent)
    monkeypatch.setattr(dicom_seg_import, "import_segmentation", lambda *_, **__: [imported])
    payload = {"revision_id": parent["id"], "sources": [], "files": [], "directory": str(tmp_path)}
    execute(service, service.store.enqueue(case_id, "dicom_seg_import", payload))
    after = active(service, case_id)
    assert after["source"] == "dicom_seg_import" and notes(after) == expected
    # An imported revision holds no manifest, which is where the next save used to look.
    assert after["inference_manifest"] is None
    outputs["lung_vessels"] = (["lung_arteries"], [])
    assert notes(segment(rig, "lung_vessels")) == expected


def test_restored_outputs_hold_their_runs_warning_beside_an_earlier_runs(rig):
    service, case_id, outputs = rig
    segment(rig, "lung_vessels")
    outputs["total"] = (["liver", "spleen"], [CUT, EMPTY.format("total:brain")])
    full = segment(rig, "total")
    filtered = service.build_revision(
        case_id,
        Path(full["ct_file"]),
        [entry for entry in full["structures"] if entry["id"] != "total:spleen"],
        "slicer_correction",
        parent=full["id"],
        inference_manifest=full["inference_manifest"],
    )
    service.store.commit_revision(filtered)
    execute(service, service.include_all_outputs(case_id))
    restored = active(service, case_id)
    assert restored["operation"]["added_structure_ids"] == ["total:spleen"]
    assert notes(restored) == notes(full) == sorted([CUT, EMPTY.format("total:brain"), MOVED.format("lung_vessels")])
    assert sorted(entry["structure_ids"] for entry in restored["run_warnings"] if entry["task"] == "total") == [["total:liver", "total:spleen"]]


# ---------------------------------------------------------------- corrections


class Engine:
    """Turns on the voxels each call is given, and reports a replay that moved the result it repeated when told to."""

    def __init__(self):
        self.add, self.moved, self.steps = [], 0, 0

    def predict(self, ct_path, mask_path, prompts, output_path, progress, cancelled, session_key, *, batches, **_):
        image, affine = imaging._image(ct_path)
        mask = imaging._binary(mask_path, image, affine)[0]
        for box in self.add:
            mask[box] = True
        imaging._save_mask(mask, image, output_path)
        check = {"batches": len(batches) - 1 or 1, "changed_voxels": self.moved} if self.moved else None
        return {"engine": "fake-nninteractive", "version": "test", "device": "test-boundary", "replay_check": check}

    def release(self):
        pass


def replayed(moved, step, name=""):
    volume = moved * abs(np.linalg.det(GRID[:3, :3])) / 1000
    return (
        f"{name}Repeating the earlier steps moved {moved:,} voxels ({volume:.2f} mL) of the result you saw after Apply step {step}; "
        "recheck the whole structure before saving"
    )


def point(number, voxel=(4, 4, 4)):
    return dict(id=f"point-{number}", kind="point", ras=imaging._world(GRID, voxel).tolist(), include=True)


def draft_on(service, case_id, structure_id):
    return service.reviews.create(case_id, active(service, case_id)["id"], structure_id)


def run_ai(service, case_id, draft, marks, relationship=None):
    draft = service.reviews.update(case_id, draft["id"], draft["generation"], [point(n) for n in range(1, marks + 1)], relationship=relationship)
    execute(service, service.reviews.predict(case_id, draft["id"], draft["generation"]))
    return service.reviews.get(case_id, draft["id"])


def save(service, case_id, draft):
    execute(service, service.reviews.accept(case_id, draft["id"], draft["generation"]))
    return active(service, case_id)


def test_a_replays_warning_lasts_until_the_draft_is_saved_and_into_the_revision(rig):
    service, case_id, outputs = rig
    outputs["total"] = (["liver"], [CUT])
    segment(rig, "total")
    engine = service.interactive_runtime = Engine()
    engine.add = [(slice(9, 11), slice(3, 9), slice(3, 9))]
    first = run_ai(service, case_id, draft_on(service, case_id, "total:liver"), 1)
    assert first["candidate"]["warnings"] == []
    engine.moved = 40
    second = run_ai(service, case_id, first, 2)
    assert second["candidate"]["warnings"] == [replayed(40, 1)]
    # The next Run AI continues from the replayed result, so it moves nothing itself.
    engine.moved = 0
    third = run_ai(service, case_id, second, 3)
    assert third["candidate"]["warnings"] == [replayed(40, 1)]
    # A later replay adds its own line to the first one's.
    engine.moved = 12
    fourth = run_ai(service, case_id, third, 4)
    assert fourth["candidate"]["warnings"] == [replayed(40, 1), replayed(12, 3)]
    # Undo to the result from before the replay: that is the one the reader saw.
    undone = service.reviews.update(case_id, first["id"], fourth["generation"], [point(1)])
    assert undone["candidate"]["warnings"] == []
    # Redo: the marks run again as one step after the first, and this run moved nothing.
    engine.moved = 0
    again = run_ai(service, case_id, undone, 4)
    assert again["candidate"]["warnings"] == []


def test_a_replays_warning_is_saved_after_a_change_of_relationship_alone(rig):
    service, case_id, outputs = rig
    outputs["total"] = (["liver", "spleen"], [])
    base = segment(rig, "total")
    engine = service.interactive_runtime = Engine()
    engine.add = [(slice(10, 12), slice(10, 12), slice(3, 9))]
    engine.moved = 40
    draft = run_ai(service, case_id, draft_on(service, case_id, "total:liver"), 2)
    relationship = {"kind": "subdivision", "parent_id": None, "exclusive_with": ["total:spleen"]}
    draft = service.reviews.update(case_id, draft["id"], draft["generation"], draft["prompts"], relationship=relationship)
    job = service.reviews.predict(case_id, draft["id"], draft["generation"])
    assert job["payload"]["relationship_only"]
    execute(service, job)
    draft = service.reviews.get(case_id, draft["id"])
    assert replayed(40, 1) in draft["candidate"]["warnings"]
    saved = save(service, case_id, draft)
    assert saved["parent_id"] == base["id"] and replayed(40, 1) in saved["qc"]


def test_a_saved_corrections_warnings_stay_with_the_corrected_segment_and_name_it(rig):
    service, case_id, outputs = rig
    outputs["total"] = (["liver"], [CUT])
    outputs["lung_vessels"] = (["lung_arteries"], [])
    outputs["body"] = (["body_trunc"], [])
    segment(rig, "total")
    engine = service.interactive_runtime = Engine()
    engine.add, engine.moved = [(slice(9, 11), slice(3, 9), slice(3, 9))], 40
    saved = save(service, case_id, run_ai(service, case_id, draft_on(service, case_id, "total:liver"), 1))
    assert notes(saved) == sorted([CUT, replayed(40, 1)])
    # In a later revision the line would read as that save's own, so it names its segment.
    named = replayed(40, 1, "liver (total): ")
    assert notes(segment(rig, "lung_vessels")) == sorted([CUT, named])
    assert notes(segment(rig, "body")) == sorted([CUT, named])
    # A new run of the segment's task replaces the corrected mask.
    outputs["total"] = (["liver"], [])
    assert notes(segment(rig, "total")) == []


def test_an_overlap_warning_goes_when_either_mask_does_or_is_checked_again(rig):
    service, case_id, outputs = rig
    outputs["total"] = (["liver"], [])
    outputs["lung_vessels"] = (["lung_arteries"], [])
    outputs["body"] = (["body_trunc"], [])
    segment(rig, "total")
    segment(rig, "lung_vessels")
    engine = service.interactive_runtime = Engine()
    engine.add = [(slice(9, 11), slice(3, 9), slice(3, 9))]
    overlap = "Overlap with lung_arteries (lung_vessels) is preserved; no exclusive sibling relationship was selected"
    saved = save(service, case_id, run_ai(service, case_id, draft_on(service, case_id, "total:liver"), 1))
    assert notes(saved) == [overlap]
    later = segment(rig, "body")
    assert notes(later) == [f"liver (total): {overlap}"]
    # The other mask is replaced, so the overlap that was measured is no longer there.
    assert notes(segment(rig, "lung_vessels")) == []
    # A new correction of either one measures it again.
    service.store.activate(case_id, saved["id"])
    service.interactive_runtime = engine  # A segment job stopped it.
    engine.add = [(slice(11, 13), slice(3, 9), slice(3, 9))]
    again = save(service, case_id, run_ai(service, case_id, draft_on(service, case_id, "lung_vessels:lung_arteries"), 1))
    assert notes(again) == ["Overlap with liver (total) is preserved; no exclusive sibling relationship was selected"]


# ---------------------------------------------------------------- revisions saved before their warnings were listed


def test_a_revision_that_lost_a_warning_is_left_alone_and_the_next_save_has_it_back(rig):
    service, case_id, outputs = rig
    revisions = [segment(rig, "total")]
    engine = service.interactive_runtime = Engine()
    engine.add, engine.moved = [(slice(9, 11), slice(3, 9), slice(3, 9))], 40
    revisions.append(save(service, case_id, run_ai(service, case_id, draft_on(service, case_id, "total:liver"), 1)))
    outputs["body"] = (["body_trunc"], [])
    revisions.append(segment(rig, "body"))
    forget(service, *revisions)
    stored = [deepcopy(service.store.revision(case_id, revision["id"])) for revision in revisions]
    assert notes(stored[-1]) == []
    after = segment(rig, "lung_vessels")
    assert set(notes(after)) >= {CUT, MOVED.format("lung_vessels"), replayed(40, 1, "liver (total): ")}
    assert [service.store.revision(case_id, revision["id"]) for revision in revisions] == stored
    # A run that replaced the segment in the meantime does not bring its line back.
    service.store.activate(case_id, revisions[-1]["id"])
    outputs["total"] = (["liver", "spleen"], [])
    assert notes(segment(rig, "total")) == []


def test_a_missing_parent_costs_only_the_warnings_before_it(rig):
    service, case_id, outputs = rig
    first = segment(rig, "total")
    second = segment(rig, "lung_vessels")
    forget(service, first, second)
    with service.store.connection() as con:
        con.execute("DELETE FROM revisions WHERE id=?", (first["id"],))
    outputs["body"] = (["body_trunc"], [])
    assert notes(segment(rig, "body")) == [MOVED.format("lung_vessels")]


def test_a_client_gets_the_lines_and_not_the_record_behind_them(rig):
    revision = segment(rig, "total")
    public = public_revision(revision)
    assert CUT in public["qc"] and "run_warnings" not in public
