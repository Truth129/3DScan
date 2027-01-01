"""Findings by organ: Disease Foundation scores 218 findings in ten abdominal organs and marks where it sees each.

Research use only, not for diagnostic use. Every finding is kept with its score, however low, and an organ
that was not scored is listed with the reason. A score ranks findings; it is not a probability.

A run is one `disease_findings` job, and its ID is the job's. It never makes a revision and never changes
one. Its files are in `cases/<case>/findings/<run>/`: `result.json`, the marks on the scan's grid in
`marks.npz`, and a full mask only for a finding that is opened. Upstream's code and weights are the pinned
files of scan3d/nnunet_models.py, run unchanged in a child process (scan3d/disease_worker.py).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from . import __version__, nnunet_models
from .config import ROOT, device_request
from .errors import Conflict, NotFound
from .fileio import atomic_json, hash_file
from .lesion_search import COLOR, candidate_view, opened_mask
from .store import now, safe_id

KIND = "disease_findings"
MODEL_ID = "disease_foundation"
TASK = "total"
NOTICE = "Research use only. Not for diagnostic use. A score ranks findings and is not a probability."
# Upstream places its crops by this name, and another one moved scores by up to 1.5. With one name for every
# case, the same scan always gives the same masks.
CASE_NAME = "scan3d"
# Upstream's organ names, and the TotalSegmentator structures each is made of. All of them set the part of the
# scan upstream normalises over, also those it scores nothing in.
ORGANS = {
    **{
        name: (name,)
        for name in (
            "adrenal_gland_left",
            "adrenal_gland_right",
            "aorta",
            "colon",
            "duodenum",
            "esophagus",
            "femur_left",
            "femur_right",
            "kidney_left",
            "kidney_right",
            "liver",
            "pancreas",
            "portal_vein_and_splenic_vein",
            "prostate",
            "spleen",
            "stomach",
        )
    },
    "bladder": ("urinary_bladder",),
    "gall_bladder": ("gallbladder",),
    "intestine": ("small_bowel",),
    "postcava": ("inferior_vena_cava",),
    "lung_left": ("lung_upper_lobe_left", "lung_lower_lobe_left"),
    "lung_right": ("lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"),
}
_ALIAS = re.compile(r"finding-([a-f0-9]{32})-([1-9][0-9]{0,5})")


def _model():
    return nnunet_models.MODELS[MODEL_ID]


def _unavailable(service, asset):
    """Why findings cannot be scored on this image here, or None. It never leads to a download."""
    from .segmentation import task_installed

    if asset["modality"] != "CT":
        return f"Disease Foundation reads CT only, and this image is {asset['modality']}."
    if reason := service.settings.modality_unavailable(asset["modality"]):
        return reason
    if "segmentation" not in asset["capabilities"]:
        return "This source image does not support segmentation"
    if not nnunet_models.installed(_model()):
        return nnunet_models.install_hint(_model())
    if not task_installed(TASK):
        return "TotalSegmentator's Whole body model, which finds the organs, is not on the workstation. Running it once from Segment downloads it."
    return None


# ---------------------------------------------------------------- starting and reading


def start(service, case_id, revision_id):
    asset = service.store.resolve_reference(service.store.revision(case_id, revision_id))
    if reason := _unavailable(service, asset):
        raise ValueError(reason)

    # Under the store's write lock, because a double click or two readers can ask at the same moment.
    def alone(active):
        if _of_image(active, asset["id"]):
            raise Conflict("Findings are already being scored on this image. Wait for that run, or cancel it.")

    return service.store.enqueue(case_id, KIND, {"revision_id": revision_id, "reference_image_id": asset["id"]}, guard=alone)


def _of_image(jobs, image_id):
    return [job for job in jobs if job["kind"] == KIND and job["payload"]["reference_image_id"] == image_id]


def _shown(job):
    return {
        "id": job["id"],
        "case_id": job["case_id"],
        "revision_id": job["payload"]["revision_id"],
        "reference_image_id": job["payload"]["reference_image_id"],
        "state": job["status"],
        "stage": job["stage"],
        "error": job["error"],
        "created_at": job["created_at"],
        "summary": (job.get("result") or {}).get("summary"),
    }


def overview(service, case_id, revision_id):
    """Whether this revision's image can be scored here, and the runs there are of it."""
    asset = service.store.resolve_reference(service.store.revision(case_id, revision_id))
    reason = _unavailable(service, asset)
    model = _model()
    return {
        "available": reason is None,
        "reason": reason,
        "model": {"id": model.id, "name": model.name, "version": model.version, "license": model.license},
        "runs": [_shown(job) for job in _of_image(service.store.list("jobs", case_id), asset["id"])],
        "notice": NOTICE,
    }


def _run_job(service, case_id, run_id):
    try:
        job = service.store.get("jobs", run_id)
    except NotFound:
        job = None
    if job is None or job["case_id"] != case_id or job["kind"] != KIND:
        raise NotFound("Findings not found")
    return job


def _result(service, job):
    if job["status"] != "completed":
        return None
    try:
        return json.loads((_folder(service, job) / "result.json").read_text())
    except (OSError, ValueError):
        raise NotFound("The results of this run are missing. Score the findings again.") from None


def read(service, case_id, run_id):
    job = _run_job(service, case_id, run_id)
    result = _result(service, job)
    if result:
        for organ in result["organs"]:
            # Where a mark is kept is this module's own business. What a client needs is whether there is one.
            organ["findings"] = [{key: value for key, value in finding.items() if key != "mark"} for finding in organ["findings"]]
    return {**_shown(job), "result": result, "notice": NOTICE}


# ---------------------------------------------------------------- the job


def _folder(service, job):
    # Never Store.case_dir, which would make the folder of a case being deleted.
    return service.settings.data_dir / "cases" / safe_id(job["case_id"]) / "findings" / safe_id(job["id"])


def run(service, job):
    """The job: find the organs, score every finding in them, and save the list with its marks."""
    from . import segmentation
    from .segmentation_options import normalize_options

    revision = service.store.revision(job["case_id"], job["payload"]["revision_id"])
    asset = service.store.resolve_reference(revision)
    if asset["id"] != job["payload"]["reference_image_id"]:
        raise ValueError("This run belongs to another reference image")
    # Again here, because a model can have gone while the job waited, and TotalSegmentator would download its own.
    if reason := _unavailable(service, asset):
        raise ValueError(reason)
    model, ct = _model(), Path(revision["ct_file"])
    service.stage(job, "Checking Disease Foundation's files")
    files, matches = segmentation._pinned_files(model)
    if not matches:
        raise RuntimeError(
            f"{model.name}'s files do not match their pinned checksums; nothing ran. Move {nnunet_models.model_dir(model).name} aside "
            f"and run scripts/download_segmentation_model.py {model.id} again."
        )
    # Before the organs, which would take many minutes on a CPU for a model that then cannot run.
    device = segmentation._resolve_device(device_request(), lambda: service.cancelled(job))
    if not device["selected_device"].startswith("gpu"):
        raise RuntimeError("Disease Foundation needs a GPU, with about 32 GB of memory, and 3DScan is set to the CPU or found no GPU. Nothing ran.")
    profile = (revision.get("acquisition") or {}).get("profile", "chest_abdomen")
    options = normalize_options(profile, {"tasks": [TASK]}, modality="CT")
    # The review worker's model stays on the card, and this needs nearly all of it.
    service._release_interactive()
    structures, manifest, reused = service._inference(job, ct, profile, options, "CT", allow_empty=True)
    found = {structure["id"].partition(":")[2]: structure["mask_file"] for structure in structures}
    organs = {name: [found[part] for part in parts if part in found] for name, parts in ORGANS.items() if any(part in found for part in parts)}
    folder = _folder(service, job)
    report = _work(service, job, ct, organs, device, folder)
    service.stage(job, "Saving the findings")
    runtime = report["runtime"]
    if runtime["gpu_name"] != device["gpu_name"]:
        raise RuntimeError(f"Disease Foundation ran on {runtime['gpu_name']}, not {device['gpu_name']}; its results were rejected")
    listed = _ranked(report["organs"])
    scored = [organ for organ in listed if organ["state"] == "scored"]
    summary = {"findings": sum(len(organ["findings"]) for organ in scored), "organs_scored": len(scored), "organs_not_scored": len(listed) - len(scored)}
    result = {
        "format": "scan3d-disease-findings-v1",
        "organs": listed,
        "summary": summary,
        "model": {
            "id": model.id,
            "name": model.name,
            "version": model.version,
            "license": model.license,
            "code": model.urls["code"],
            "weights": model.url,
            "files": {file["name"].partition("/")[2]: file["sha256"] for file in files},
        },
        "settings": {
            "case_name": CASE_NAME,
            "device": device["selected_device"],
            "gpu_name": runtime["gpu_name"],
            "torch_version": runtime["torch"],
            "peak_gpu_bytes": runtime["peak_gpu_bytes"],
            # A sheared scan was resampled to a right-angled grid for the model. The marks are on the scan's own.
            "resampled_from_sheared": runtime["sheared"],
            "organ_masks": {
                "engine": manifest.get("engine"),
                "engine_version": manifest.get("engine_version"),
                "task": TASK,
                "options": options,
                "model_fingerprint_digest": (manifest.get("model_fingerprint") or {}).get("digest"),
                "reused": reused,
            },
        },
        "software": {"version": __version__, "worker_sha256": hash_file(Path(__file__).with_name("disease_worker.py"))},
        "input_sha256": hash_file(ct),
        "marks_sha256": hash_file(folder / "marks.npz"),
        "seconds": report["seconds"],
        "completed_at": now(),
    }
    service.check_cancel(job)
    atomic_json(folder / "result.json", result)
    service.store.update_job(
        job["id"],
        status="completed",
        stage="Complete",
        error=None,
        completed_at=now(),
        result={"run_id": job["id"], "summary": {**summary, "top": _top(listed)}},
    )


def _ranked(organs):
    """Each organ's findings, highest score first, and a rank over all of them that names a finding for good.

    Organs follow their best finding, and those not scored come last. Ties keep upstream's order.
    """
    organs = [{**organ, "findings": sorted(organ["findings"], key=lambda finding: -finding["score"])} for organ in organs]
    organs.sort(key=lambda organ: -organ["findings"][0]["score"] if organ["findings"] else float("inf"))
    ranked = sorted((finding for organ in organs for finding in organ["findings"]), key=lambda finding: -finding["score"])
    ranks = {id(finding): rank for rank, finding in enumerate(ranked, 1)}
    return [{**organ, "findings": [{"rank": ranks[id(finding)], **finding} for finding in organ["findings"]]} for organ in organs]


def _top(organs):
    best = next((organ for organ in organs if organ["findings"]), None)
    return {"region": best["region"], "disease": best["findings"][0]["disease"], "score": best["findings"][0]["score"]} if best else None


def _work(service, job, ct, organs, device, folder):
    """Run the worker, and give back its report."""
    from . import segmentation

    model = _model()
    work, report, progress, log = folder / "work", folder / "report.json", folder / "progress.txt", folder / "worker.log"
    work.mkdir(parents=True)
    atomic_json(folder / "organs.json", organs)
    command = [sys.executable, "-u", "-P", "-m", "scan3d.disease_worker", "--image", str(ct), "--organs", str(folder / "organs.json")]
    command += ["--model-folder", str(nnunet_models.model_dir(model)), "--case-name", CASE_NAME, "--device", device["selected_device"]]
    command += ["--work", str(work), "--marks", str(folder / "marks.npz"), "--report", str(report), "--progress", str(progress)]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH")))),
        # The pinned folder stays as it was downloaded.
        "PYTHONDONTWRITEBYTECODE": "1",
        # Without it one layer runs a 32 GB Radeon out of memory. PyTorch reads it once, as it starts.
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    shown = None
    try:
        with log.open("wb") as output:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            try:
                while process.poll() is None:
                    service.check_cancel(job)
                    if progress.is_file() and (text := progress.read_text()) != shown:
                        shown = text
                        service.stage(job, text)
                    time.sleep(0.2)
            except BaseException:
                segmentation._stop(process)
                raise
        if process.returncode:
            cause = segmentation._failure_cause(process.returncode, log)
            raise RuntimeError(f"Disease Foundation failed on {device['gpu_name']}: {cause}. No other device was tried.")
        return json.loads(report.read_text())
    finally:
        # The worker's copy of the scan, and upstream's masks of every prompt.
        shutil.rmtree(work, ignore_errors=True)
        for path in (report, progress, folder / "organs.json"):
            path.unlink(missing_ok=True)


# ---------------------------------------------------------------- opening a finding


def _finding(service, case_id, run_id, rank):
    """A finished run's job and result, with one finding and its organ."""
    job = _run_job(service, case_id, run_id)
    result = _result(service, job)
    for organ in result["organs"] if result else ():
        for finding in organ["findings"]:
            if finding["rank"] == rank:
                return job, result, organ, finding
    raise NotFound("Finding not found")


def _mask_file(service, job, result, finding):
    if finding["mark"] is None:
        raise ValueError(finding["no_mask_reason"])
    folder = _folder(service, job)
    missing = "The marks of this run are missing or were changed. Score the findings again."
    try:
        if hash_file(folder / "marks.npz") != result["marks_sha256"]:
            raise NotFound(missing)
    except OSError:
        raise NotFound(missing) from None
    ct = Path(service.store.revision(job["case_id"], job["payload"]["revision_id"])["ct_file"])
    return opened_mask(service, ct, folder, finding["rank"], finding["mark"], missing)


def _name(organ, finding):
    name = f"{finding['disease']}, {organ['region']}"
    return (name[0].upper() + name[1:])[:128]


def finding_revision(service, case_id, alias):
    """A read-only view of one finding over the case's segments, as a lesion search's candidate has."""
    match = _ALIAS.fullmatch(alias)
    if match is None:
        raise NotFound("Finding not found")
    job, result, organ, finding = _finding(service, case_id, match[1], int(match[2]))
    structure = {
        "id": f"finding:{job['id']}-{finding['rank']}",
        "name": _name(organ, finding),
        "task": KIND,
        "group": "Custom",
        "color": COLOR,
        "mask_file": str(_mask_file(service, job, result, finding)),
        **{key: finding[key] for key in ("volume_ml", "voxel_count", "centroid_ras", "bounds_ras")},
        "qc": [],
    }
    return candidate_view(service, case_id, alias, job["payload"], structure, "disease_finding")


def open_draft(service, case_id, run_id, rank, revision_id, method="nninteractive"):
    """A correction draft that starts as one finding's mask. Nothing is saved until the reader saves it."""
    job, result, organ, finding = _finding(service, case_id, run_id, rank)
    if service.store.resolve_reference(service.store.revision(case_id, revision_id))["id"] != job["payload"]["reference_image_id"]:
        raise ValueError("These findings belong to another image. Open that image to use them.")
    path = _mask_file(service, job, result, finding)
    seed = {
        "type": "disease_finding",
        "run_id": job["id"],
        **{key: finding[key] for key in ("rank", "code", "disease", "score")},
        "region": organ["region"],
        "model": result["model"]["name"],
        "model_version": result["model"]["version"],
        "mask_sha256": hash_file(path),
    }
    measured = {key: finding[key] for key in ("volume_ml", "voxel_count", "centroid_ras", "bounds_ras")}
    return service.reviews.create_structure(
        case_id, revision_id, _name(organ, finding), color=COLOR, method=method, seed=seed, seed_mask=path, measured=measured
    )
