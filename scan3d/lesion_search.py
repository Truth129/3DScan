"""Find a described lesion: gather what the installed models and saved segments mark, and rank it by the text.

Research use only, not for diagnostic use. The idea of matching a finding to candidates that tools
propose is LesionLink's (arXiv:2612.26666), whose code is not released. This is this repository's own
implementation, with rules in place of its language model, and reproduces none of its results.

A search is one record in `lesion_searches` with one job. It never makes a revision and never changes
one. The marks it lists are in `cases/<case>/lesions/<search>/marks.npz`, and a mask on the scan's grid
is written there only for a candidate that is opened. The typed text can hold patient details, so it
stays in the record: no job, stage, log line, file name, URL or download repeats it.
"""

from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import hashlib
import json
import logging
from pathlib import Path
import re

import numpy as np

from . import __version__, candidate_scores, identity, imaging, inference_paths, nnunet_models, voxtell
from .errors import NotFound
from .fileio import atomic_destination, atomic_json, hash_file
from .identifiers import identifier
from .lesion_candidates import Scene, load_mark, merge, same_mark, save_marks, size, slice_axis, split, tells_side, world
from .lesion_ranking import rank
from .lesion_text import read_finding
from .store import now, safe_id

log = logging.getLogger("scan3d.lesion_search")

KIND = "lesion_search"
NOTICE = "Research use only. Not for diagnostic use."
MAX_TEXT = 500
# The lesion models a search runs, and the ones that name the place of what they mark.
LESION_TASKS = {"CT": ("liver_lesions", "lung_nodules", "kidney_cysts"), "MR": ("liver_lesions_mr",)}
WHOLE_BODY = {"CT": "total", "MR": "total_mr"}
LIVER_SEGMENTS = {"CT": "liver_segments", "MR": "liver_segments_mr"}
COLOR = "#ffb454"
_ALIAS = re.compile(r"lesion-([a-f0-9]{32})-([1-9][0-9]{0,5})")
# The opened mask files this process compared with their marks, as both were then. The viewer asks for one
# many times, and comparing decodes the whole mask.
_CHECKED = {}
# A segment is a source by what it is called, whichever model or reader made it.
_LESION_LIKE = re.compile(
    r"\b(?:lesions?|nodules?|tumou?rs?|mass(?:es)?|metasta\w+|cysts?|neoplasms?|\w*carcinomas?|ha?emangiomas?|adenomas?|abscess(?:es)?|foci|focus)\b"
)
# Structures that name a place. Muscles, vessels and body outlines would only blur one.
_PLACES = re.compile(
    r"liver|liver_segment_\d|lung_(?:upper|middle|lower)_lobe_(?:left|right)|lung_(?:left|right)|(?:kidney|adrenal_gland)_(?:left|right)|spleen|pancreas"
    r"|stomach|gallbladder|duodenum|small_bowel|colon|esophagus|urinary_bladder|prostate|thyroid_gland|brain|heart|trachea|sacrum|sternum|skull"
    r"|(?:hip|femur|humerus|scapula|clavicula)_(?:left|right)|rib_(?:left|right)_\d{1,2}|vertebrae_[CTLS]\d{1,2}"
)
# What VoxTell is asked for, by the organ the text names. Fixed phrases, so no typed word reaches it.
_PHRASES = {
    "liver": {"": "liver lesion", "cyst": "liver cyst", "metastasis": "liver metastasis"},
    "lung": {"": "lung nodule", "mass": "lung lesion", "tumor": "lung tumor"},
    "kidney": {"": "renal lesion", "cyst": "kidney cyst", "tumor": "kidney tumor", "mass": "kidney mass"},
    "pancreas": {"": "pancreatic lesion", "tumor": "pancreatic tumor"},
    "brain": {"": "brain lesion", "metastasis": "brain metastasis", "tumor": "brain tumor"},
    "prostate": {"": "prostate lesion"},
}
_CODE = hashlib.sha256(
    b"".join(Path(__file__).with_name(name).read_bytes() for name in ("lesion_text.py", "lesion_candidates.py", "lesion_ranking.py"))
).hexdigest()


def lesion_like(*names) -> bool:
    return any(_LESION_LIKE.search(re.sub(r"[\W_]+", " ", str(name).lower())) for name in names)


def place_name(name):
    """A structure's name as a reader says it: "left kidney", "right lower lobe", "liver segment 6"."""
    if name is None:
        return None
    if name.startswith("vertebrae_"):
        return name.removeprefix("vertebrae_")
    words = name.removeprefix("lung_").split("_") if "_lobe_" in name else name.split("_")
    side = next((word for word in words if word in ("left", "right")), None)
    return " ".join([side, *(word for word in words if word != side)] if side else words)


# ---------------------------------------------------------------- sources


def _task_state(task, modality):
    """Why a TotalSegmentator task cannot run here now, or None. It never leads to a download."""
    from totalsegmentator.registry import requires_license

    from .segmentation import task_installed
    from .totalsegmentator_license import license_configured

    if requires_license(task) and not license_configured():
        return "Needs a TotalSegmentator license on the workstation."
    if not task_installed(task, modality=modality):
        return "Its model is not on the workstation. Running the task once from Segment downloads it."
    return None


def _label(task):
    from .segmentation_options import _label as label

    return label(task)


def _reference(service, revision):
    asset = service.store.resolve_reference(revision)
    if reason := service.settings.modality_unavailable(asset["modality"]):
        raise ValueError(reason)
    return asset


def _optional_models(service, revision, asset):
    """The optional lesion models that marked nothing here or have not run, as (model, state, reason, settings).

    A search does not run these. One that marked something is in the revision as a segment. A run that
    marks nothing ends as a failed job, because it saves no revision, and only its message tells that
    answer from a fault.
    """
    models = [model for model in nnunet_models.models_for(asset["modality"]) if lesion_like(model.label)]
    held = {structure.get("task") for structure in revision["structures"]}
    jobs = [job for job in service.store.list("jobs", revision["case_id"]) if job["kind"] == "segment"] if models else []
    for model in models:
        if model.id in held:
            continue
        if not nnunet_models.installed(model):
            yield model, "not_installed", nnunet_models.install_hint(model), None
            continue
        run = next((job for job in jobs if _ran(job, model, asset)), None)
        if run and run["status"] == "failed" and run["error"] == f"{model.name} marked nothing in this scan.":
            yield model, "searched", "Marked nothing in this scan.", {"task": model.id, "job_id": run["id"]}
        else:
            failed = "Its last run failed. " if run and run["status"] == "failed" else ""
            yield model, "not_run", f"{failed}Run it from Segment to use it here.", None


def _ran(job, model, asset):
    payload = job.get("payload") or {}
    return payload.get("reference_image_id") == asset["id"] and (payload.get("options") or {}).get("tasks") == [model.id]


def _sources(service, revision):
    """Everything that could mark lesions on this revision, with why each that cannot, cannot."""
    asset = _reference(service, revision)
    segmentable = "segmentation" in asset["capabilities"]
    entries = []

    def add(kind, source, name, reason, state=None, settings=None, scored_by=None):
        state = state or ("not_installed" if reason else "waiting")
        entry = {"id": source, "name": name, "kind": kind, "state": state, "available": state == "waiting", "reason": reason, "settings": settings}
        entries.append(entry | ({"scored_by": scored_by} if scored_by else {}))

    for task in LESION_TASKS.get(asset["modality"], ()) if segmentable else ():
        add("model", f"totalsegmentator:{task}", _label(task), _task_state(task, asset["modality"]))
    if segmentable:
        add("model", "voxtell", "VoxTell", voxtell.status()["reason"])
        for model, state, reason, settings in _optional_models(service, revision, asset):
            add("model", f"nnunet:{model.id}", model.label, reason, state, settings)
    for structure in revision["structures"]:
        if lesion_like(structure["name"], structure["id"]) and structure.get("voxel_count") != 0:
            add("saved", f"saved:{structure['id']}", f"{structure['name']}, saved segment", None, scored_by=nnunet_models.scorer(structure.get("task")))
    return entries


def sources(service, case_id, revision_id):
    revision = service.store.revision(case_id, revision_id)
    modality = _reference(service, revision)["modality"]
    task = WHOLE_BODY.get(modality)
    reason = _task_state(task, modality) if task else "No model names organs on this image."
    offered = [{key: value for key, value in entry.items() if key != "settings"} for entry in _sources(service, revision)]
    return {"sources": offered, "anatomy": {"available": reason is None, "reason": reason}, "inference_paths": inference_paths.rows(), "notice": NOTICE}


def _phrase(finding):
    """The bank phrase for the organ and kind of lesion a text names. "lesion" stands in for the rest."""
    choices = _PHRASES.get(finding.organ, {"": "lesion", finding.noun: finding.noun})
    known = voxtell.phrases()
    return next((phrase for phrase in (choices.get(finding.noun), choices.get("")) if phrase in known), "lesion")


def _place(structure):
    """The place a structure names, by the model's own name in its ID, or None."""
    name = structure["id"].rsplit(":", 1)[-1]
    return name if _PLACES.fullmatch(name) and structure.get("voxel_count") != 0 else None


def _missing_anatomy(finding, revision, modality):
    """The tasks whose organs the text needs and this revision does not hold."""
    names = {name for structure in revision["structures"] if (name := _place(structure))}
    unmet = [fact.value for fact in finding.facts if fact.kind == "region" and not any(set(option) <= names for option in fact.value)]
    segments = any(name.startswith("liver_segment_") for options in unmet for name in options[0])
    whole = any(not name.startswith("liver_segment_") for options in unmet for name in options[0])
    level = finding.get("level")
    # Without the organs that tell it, no side can be given for what lies outside a paired organ.
    whole = whole or not tells_side(names) or (level is not None and f"vertebrae_{level}" not in names)
    return [task for task, needed in ((WHOLE_BODY.get(modality), whole), (LIVER_SEGMENTS.get(modality), segments)) if task and needed]


# ---------------------------------------------------------------- starting and reading


def start(service, case_id, revision_id, text, chosen=None, anatomy=True, inference_path=None):
    """Record a search and queue its job. `chosen` lists source IDs, or None for every available one."""
    if len(text) > MAX_TEXT:
        raise ValueError(f"A finding has at most {MAX_TEXT} characters")
    text = " ".join(text.split())
    if not text or not text.isprintable():
        raise ValueError("Type one finding in printable characters")
    revision = service.store.revision(case_id, revision_id)
    asset = _reference(service, revision)
    offered = _sources(service, revision)
    if chosen is not None and set(chosen) - {entry["id"] for entry in offered}:
        raise ValueError("A chosen source does not belong to this revision")
    listed = []
    for entry in offered:
        left_out = entry["state"] == "waiting" and chosen is not None and entry["id"] not in chosen
        source = {key: entry[key] for key in ("id", "name", "kind", "reason")} | {"state": "not_run" if left_out else entry["state"], "marks": 0, "small": 0}
        listed.append(source | {key: entry[key] for key in ("settings", "scored_by") if entry.get(key)})
    if not any(entry["state"] == "waiting" for entry in listed):
        raise ValueError("Choose at least one source that is available")
    finding = read_finding(text)
    places = []
    for task in _missing_anatomy(finding, revision, asset["modality"]) if anatomy and "segmentation" in asset["capabilities"] else ():
        reason = _task_state(task, asset["modality"])
        places.append({"id": task, "name": _label(task), "state": "not_installed" if reason else "waiting", "reason": reason})
    record = {
        "id": identifier(),
        "case_id": case_id,
        "revision_id": revision_id,
        "reference_image_id": asset["id"],
        "text": text,
        "phrase": _phrase(finding),
        "sources": listed,
        "anatomy": places,
        "result": None,
        "verdicts": [],
        "created_at": now(),
        "created_by": identity.actor_id(),
    }
    models = any(entry["state"] == "waiting" and entry.get("kind", "model") == "model" for entry in (*listed, *places))
    # On the job, as a segmentation's is. A search of saved segments alone runs on no card, so it names none.
    fields = {"inference_path": inference_paths.binding(inference_path)} if models and inference_path is not None else {}
    return service.store.open_lesion_search(record, models, **fields)


def _state(record, job):
    """The job's own state, except that a search with a result is complete whatever became of its job."""
    if record["result"] is not None:
        return {"state": "completed", "stage": "Complete", "error": None}
    if job is None:
        return {"state": "failed", "stage": "Interrupted", "error": "This search's job is gone. Search again."}
    return {"state": job["status"], "stage": job["stage"], "error": job.get("error")}


def _shown(record, job):
    keep = ("id", "case_id", "revision_id", "job_id", "text", "created_at", "sources", "anatomy", "result")
    record = _with_scores(record)
    return {key: record.get(key) for key in keep} | _state(record, job) | {"verdict": _verdict(record), "notice": NOTICE}


def _scored(source):
    """The model that scores a source's marks, from the segment's task in its ID, or None."""
    kind, _, structure = source["id"].partition(":")
    return nnunet_models.scorer(structure.partition(":")[0]) if kind == "saved" else None


def _model(source):
    """What marked a source, by its ID: a TotalSegmentator task, VoxTell or an optional model. None for a reader's or an imported segment."""
    from .segmentation_options import task_ids

    kind, _, name = source.partition(":")
    if kind != "saved":
        return name or kind
    task = name.partition(":")[0]
    return task if any(task in task_ids(modality) for modality in LESION_TASKS) else None


def _origin(service, revision, source):
    """The models whose marks a saved segment holds, by what the case recorded, or None where it recorded nothing.

    A model's own segment names its task. A reader's is followed to the search row or finding it was opened
    from. Its voxels never tell, because two models can mark the same ones.
    """
    if model := _model(source):
        return {model}
    seed = _seed(service, revision, source.partition(":")[2])
    if seed is None:
        return None
    if seed["type"] != KIND:
        return {seed["type"]}  # A finding by organ, whose model no search runs.
    try:
        record = service.store.lesion_search(revision["case_id"], seed["search_id"])
        row = _candidate(record, seed["rank"])
        before = service.store.revision(revision["case_id"], record["revision_id"])
    except (NotFound, ValueError):
        return None
    return set().union(*(_origin(service, before, member["source"]) or () for member in row["sources"])) or None


def _seed(service, revision, structure_id):
    """What a reader's segment was opened from, as the revision that first held it recorded."""
    while any(structure["id"] == structure_id for structure in revision["structures"]):
        operation = revision.get("operation") or {}
        if "new_structure" in operation and operation.get("structure_id") == structure_id:
            return operation.get("seed")
        try:
            revision = service.store.revision(revision["case_id"], revision["parent_id"]) if revision.get("parent_id") else {"structures": []}
        except NotFound:
            return None
    return None


def _with_scores(record):
    """A record as it is read. One from before scores were kept says so on each mark that would have one."""
    scored = {source["id"]: model for source in record["sources"] if "scored_by" not in source and (model := _scored(source))}
    if not scored:
        return record
    sources = [source | ({"scored_by": scored[source["id"]]} if source["id"] in scored else {}) for source in record["sources"]]
    missing = {"score": None, "score_missing": candidate_scores.NOT_RECORDED}
    result = record["result"] and {
        **record["result"],
        "candidates": [
            {**row, "sources": [(missing if member["source"] in scored else {}) | member for member in row["sources"]]}
            for row in record["result"]["candidates"]
        ],
    }
    return {**record, "sources": sources, "result": result}


def _with_slices(service, record):
    """A record as it is read. One from before `point_slice` was saved has it worked out from its saved point.

    None where the scan cannot be read, and never `slice`, which can be another one.
    """
    rows = record["result"]["candidates"] if record["result"] else []
    if all("point_slice" in row for row in rows):
        return record
    try:
        image, affine = imaging._image(Path(service.store.revision(record["case_id"], record["revision_id"])["ct_file"]))
        axis = slice_axis(affine)
        slices = [int(imaging._voxel(affine, image.shape, row["point_ras"])[axis]) for row in rows]
    except Exception as exc:  # As in _holds: a damaged scan fails in many ways, and the rest of the list still reads.
        log.warning("The slices of an earlier lesion search could not be worked out (%s)", type(exc).__name__)
        slices = [None] * len(rows)
    return {**record, "result": {**record["result"], "candidates": [{"point_slice": index} | row for index, row in zip(slices, rows)]}}


def _verdict(record):
    """The current verdict, or None where there is none or it was withdrawn."""
    latest = record["verdicts"][-1] if record["verdicts"] else None
    return {key: latest[key] for key in ("outcome", "rank", "point_ras", "at")} if latest and latest["outcome"] else None


def searches(service, case_id):
    """The case's searches, newest first, without their candidates."""
    service.store.get("cases", case_id)
    listed = []
    for record, job in service.store.lesion_searches(case_id):
        shown = _shown(record, job)
        result = shown.pop("result")
        listed.append({**shown, "candidates": len(result["candidates"]) if result else None})
    return {"searches": listed}


def read(service, case_id, search_id):
    record = service.store.lesion_search(case_id, search_id)
    return _shown(_with_slices(service, record), _job(service, record))


def _job(service, record):
    try:
        return service.store.get("jobs", record["job_id"])
    except NotFound:
        return None


# ---------------------------------------------------------------- the job


def _folder(service, case_id):
    # Never Store.case_dir, which would make the folder of a case being deleted.
    return service.settings.data_dir / "cases" / safe_id(case_id) / "lesions"


class _Reader:
    """One run's scan and the masks of its sources, each read once and dropped."""

    def __init__(self, service, job, record):
        self.service, self.job, self.record = service, job, record
        self.revision = service.store.revision(record["case_id"], record["revision_id"])
        self.asset = _reference(service, self.revision)
        if self.asset["id"] != record["reference_image_id"]:
            raise ValueError("This search belongs to another reference image")
        self.ct = Path(self.revision["ct_file"])
        self.image, self.affine = imaging._image(self.ct)
        self.digests = {}  # a model's mask file bytes, and under which source, so its saved copy is not counted as a second opinion
        self.scored = {}  # a scored source's segment, whose scores its own marks may have
        self.origins = {}  # the models each saved source read so far came from, or None where the case does not say

    def mask(self, path):
        return imaging._binary(Path(path), self.image, self.affine)[0]

    def union(self, paths):
        result = np.zeros(self.image.shape, bool)
        for path in paths:
            result |= self.mask(path)
        return result

    def task(self, task):
        """One TotalSegmentator task's masks, from this case's earlier run of it or a new one."""
        from .segmentation_options import normalize_options

        profile = (self.revision.get("acquisition") or {}).get("profile", "chest_abdomen")
        options = normalize_options(profile, {"tasks": [task]}, modality=self.asset["modality"])
        structures, manifest, reused = self.service._inference(
            self.job, self.ct, profile, options, self.asset["modality"], allow_empty=True, before_run=self.service._release_interactive
        )
        runtime = manifest.get("runtime") or {}
        return structures, {
            "engine": manifest.get("engine"),
            "engine_version": manifest.get("engine_version"),
            "task": task,
            "options": options,
            "model_fingerprint_digest": (manifest.get("model_fingerprint") or {}).get("digest"),
            "device": runtime.get("selected_device"),
            "torch_version": runtime.get("torch"),
            "finished_at": manifest.get("finished_at"),
            "reused": reused,
            **_card(self.job),
        }

    def may_copy(self, source, other):
        """Whether a saved source can hold another source's marks again, so that equal ones are one opinion.

        One whose origin the case does not say is taken for a copy of a model this search runs, and of no saved segment.
        """
        origin = self.origins[source]
        return not other.startswith("saved:") if origin is None else _model(other) in origin

    def read(self, source):
        """A source's mask on the scan's grid and what made it, or (None, why) when it repeats another's."""
        kind, _, name = source["id"].partition(":")
        if kind == "totalsegmentator":
            structures, settings = self.task(name)
            found = [entry for entry in structures if lesion_like(entry["id"].rsplit(":", 1)[-1])]
            for entry in found:
                self.digests.setdefault(hash_file(Path(entry["mask_file"])), {})[source["id"]] = source["name"]
            return self.union(entry["mask_file"] for entry in found), settings
        if kind == "voxtell":
            path, settings = self.voxtell(self.record["phrase"])
            return self.mask(path), settings
        structure = next((entry for entry in self.revision["structures"] if entry["id"] == name), None)
        if structure is None:
            raise ValueError("This segment is no longer in the revision")
        self.origins[source["id"]] = _origin(self.service, self.revision, source["id"])
        digest = hash_file(Path(structure["mask_file"]))
        if same := [name for other, name in self.digests.get(digest, {}).items() if self.may_copy(source["id"], other)]:
            return None, f"The same mask as {same[-1]}."
        if nnunet_models.scorer(structure.get("task")):
            self.scored[source["id"]] = structure
        return self.mask(structure["mask_file"]), {
            "revision_id": self.revision["id"],
            "structure_id": name,
            "task": structure.get("task"),
            "mask_sha256": digest,
        }

    def voxtell(self, phrase):
        """VoxTell's mask for one phrase, kept with the case, because a pass takes minutes."""
        from . import voxtell_engine
        from .config import device_request

        path = inference_paths.require(self.job.get("inference_path"))
        device = path.identity if path else device_request()
        basis = {"image": hash_file(self.ct), "phrase": phrase, "device": device, **voxtell_engine.identity(not voxtell.in_bank(phrase))}
        key = hashlib.sha256(json.dumps(basis, sort_keys=True).encode()).hexdigest()
        folder = _folder(self.service, self.record["case_id"]) / "voxtell" / key
        mask, marker = folder / "mask.nii.gz", folder / "complete.json"
        try:
            settings = json.loads(marker.read_text())
            if settings["mask_sha256"] == hash_file(mask):
                return mask, {**settings, "reused": True}
        except (OSError, ValueError, KeyError, TypeError):
            pass
        folder.mkdir(parents=True, exist_ok=True)
        settings = self.service._interactive().find(
            self.ct,
            phrase,
            mask,
            lambda message: self.service.stage(self.job, message),
            lambda: self.service.cancelled(self.job),
            **({"inference_path": path} if path else {}),
        )
        if path:
            # The engine measures its card as it loads, so this can only follow the run. With no marker, its mask is never read.
            path.confirm(settings.get("device"), settings.get("gpu_name"), settings.get("cuda_version"))
        settings = {**settings, "phrase": phrase, "finished_at": now(), "mask_sha256": hash_file(mask), **_card(self.job)}
        atomic_json(marker, settings)
        return mask, {**settings, "reused": False}

    def place(self, scene):
        """Place the candidates in the revision's own organs, then in those the search segmented for it."""
        held = set()
        for structure in self.revision["structures"]:
            name = _place(structure)
            if name is None or name in held:
                continue
            self.service.check_cancel(self.job)
            held.add(name)
            if name.startswith("vertebrae_") and structure.get("centroid_ras") and structure.get("bounds_ras"):
                low, high = structure["bounds_ras"]
                scene.vertebra(name.removeprefix("vertebrae_"), structure["centroid_ras"], low[2], high[2])
            elif structure.get("centroid_ras") and structure.get("voxel_count"):
                scene.organ(name, structure["centroid_ras"], structure["voxel_count"])
            if structure.get("bounds_ras") and not scene.wanted(structure["bounds_ras"]):
                scene.absent(name)
            else:
                scene.place(name, self.mask(structure["mask_file"]))
        states = []
        for entry in self.record["anatomy"]:
            if entry["state"] != "waiting":
                states.append(entry)
                continue
            try:
                structures, settings = self.task(entry["id"])
                self.service.stage(self.job, "Placing the candidates")
                found = {name: structure for structure in structures if (name := _place(structure))}
                for name in found.keys() - held:
                    self.service.check_cancel(self.job)
                    mask = self.mask(found[name]["mask_file"])
                    if name.startswith("vertebrae_"):
                        points = np.argwhere(mask) @ self.affine[:3, :3].T + self.affine[:3, 3]
                        scene.vertebra(name.removeprefix("vertebrae_"), points.mean(axis=0), points[:, 2].min(), points[:, 2].max())
                    elif mask.any():
                        scene.organ(name, *_centre(mask, self.affine))
                    scene.place(name, mask)
                held |= found.keys()
                # A class the model looked for and left empty is a real answer: it is not in this scan.
                for name in _classes(entry["id"]) - held:
                    if _PLACES.fullmatch(name):
                        scene.absent(name)
                states.append({**entry, "state": "searched", "settings": settings})
            except InterruptedError:
                raise
            except Exception as exc:
                states.append(_failed(self.job, entry, exc))
        scene.settle_sides()
        return states


def _centre(mask, affine):
    """A mask's centre and voxel count, from its sums along each axis, because a large organ's voxels are many."""
    sums = [mask.sum(axis=tuple(other for other in range(3) if other != axis)) for axis in range(3)]
    return world(affine, [np.average(np.arange(len(each)), weights=each) for each in sums]), int(sums[0].sum())


def _classes(task):
    from totalsegmentator.registry import get_task_classes

    return set(get_task_classes(task).values())


def _card(job):
    """The card a person chose, for a source's settings. Absent where none was, as on a job."""
    return {"inference_path": bound["id"]} if (bound := job.get("inference_path")) else {}


def _failed(job, entry, exc):
    """One model that could not run leaves the others' candidates standing."""
    log.warning("Lesion search job %s: %s failed (%s)", job["id"], entry["id"], type(exc).__name__, exc_info=True)
    reason = inference_paths.public_error(exc) if job.get("inference_path") else str(exc) or type(exc).__name__
    return {**entry, "state": "failed", "reason": reason}


def run(service, job):
    """The job: read each source, measure and place what they marked, rank it and save the list."""
    # Here too, because each source's own failure leaves the search running, and a card that has gone fails them all.
    inference_paths.require(job.get("inference_path"))
    record = service.store.lesion_search(job["case_id"], job["payload"]["search_id"])
    service.stage(job, "Reading the scan")
    reader = _Reader(service, job, record)
    marks, states = [], []
    names = {source["id"]: source["name"] for source in record["sources"]}
    order = {source["id"]: number for number, source in enumerate(record["sources"])}
    # A scored model's segment before the other saved ones, so a lesion kept from it is known as its copy
    # wherever the two stand in the revision.
    for source in sorted(record["sources"], key=lambda source: source["kind"] == "saved" and not _scored(source)):
        if source["state"] != "waiting":
            states.append(source)
            continue
        service.stage(job, f"Reading {source['name']}" if source["kind"] == "model" else "Reading saved segments")
        try:
            mask, settings = reader.read(source)
        except InterruptedError:
            raise
        except Exception as exc:
            states.append(_failed(job, source, exc))
            continue
        if mask is None:
            states.append({**source, "state": "not_run", "reason": settings})
            continue
        found, small = split(source["id"], mask)
        del mask
        if source["kind"] == "saved":
            # A lesion kept from an earlier search is that model's own mark, not a second opinion on it. Two models
            # that marked the same voxels are two.
            models = [
                mark for mark in marks if (not mark.source.startswith("saved:") or mark.source in reader.scored) and reader.may_copy(source["id"], mark.source)
            ]
            copied = {id(mark): names[other] for mark in found if (other := same_mark(mark, models))}
            if found and len(copied) == len(found):
                reason = f"The same marks as {' and '.join(sorted(set(copied.values())))}."
                states.append({**source, "state": "not_run", "reason": reason})
                continue
            found = [mark for mark in found if id(mark) not in copied]
        marks += found
        states.append({**source, "state": "searched", "marks": len(found), "small": small, "settings": settings})
    marks.sort(key=lambda mark: order[mark.source])
    states.sort(key=lambda state: order[state["id"]])
    service.stage(job, "Measuring the candidates")
    values = imaging._ct_array(reader.ct, reader.image) if marks and reader.asset["modality"] == "CT" else None
    scene = Scene(merge(marks), reader.affine, reader.image.shape, values, check=lambda: service.check_cancel(job))
    anatomy = (
        reader.place(scene)
        if scene.candidates
        else [{**entry, "state": "not_run", "reason": None} if entry["state"] == "waiting" else entry for entry in record["anatomy"]]
    )
    service.stage(job, "Ranking the candidates")
    finding = read_finding(record["text"])
    ranked, notes = rank(finding, scene)
    folder = _folder(service, job["case_id"]) / record["id"]
    with atomic_destination(folder / "marks.npz", ".writing.npz") as temporary:
        save_marks(temporary, [candidate.shown for candidate, _, _ in ranked])
    result = {
        "facts": [_fact(fact) for fact in finding.facts],
        "unread": finding.unread,
        "unchecked": finding.unchecked,
        "notes": notes,
        "slice_count": reader.image.shape[slice_axis(reader.affine)],
        "candidates": [_row(number, *entry, scene, reader.scored) for number, entry in enumerate(ranked, 1)],
        "software": {"version": __version__, "matching_sha256": _CODE},
        "completed_at": now(),
    }
    service.check_cancel(job)

    def publish(current):
        current.update(sources=states, anatomy=anatomy, result=result)

    service.store.change_lesion_search(job["case_id"], record["id"], publish)
    service.store.update_job(job["id"], status="completed", stage="Complete", error=None, completed_at=now(), result={"search_id": record["id"]})


def _fact(fact):
    value = fact.value
    if fact.kind == "size":
        value = [None if bound in (0.0, float("inf")) else bound for bound in value]
    return {"kind": fact.kind, "value": value, "words": fact.words}


def _number(value, digits=1):
    return None if value is None else round(float(value), digits)


def _row(number, candidate, checks, strength, scene, scored):
    members = []
    for mark in candidate.marks:
        across, volume = size(mark, scene.affine)
        members.append(
            {
                "source": mark.source,
                "slice_mm": _number(max(width for width, _ in across.values())),
                "volume_ml": _number(volume, 3),
                "shown": mark is candidate.shown,
                # On the mark and never on the row, which can show another model's mask.
                **(candidate_scores.score(scored[mark.source], mark) if mark.source in scored else {}),
            }
        )
    where = scene.where(candidate)
    return {
        "rank": number,
        "strength": strength,
        "sources": members,
        "slice_mm": _number(candidate.slice_mm),
        "longest_mm": _number(candidate.longest_mm),
        "volume_ml": _number(candidate.volume_ml, 3),
        "voxel_count": candidate.voxels,
        "side": candidate.side,
        "place": place_name(where),
        "level": scene.nearest_level(candidate),
        "slice": candidate.slice,
        "slices": list(candidate.slices),
        "mean_hu": _number(candidate.mean_hu),
        "contrast_hu": _number(candidate.contrast_hu),
        "centroid_ras": [_number(value, 3) for value in candidate.centroid_ras],
        "point_ras": [_number(value, 3) for value in candidate.point_ras],
        "point_slice": candidate.point_slice,
        "bounds_ras": [[_number(value, 3) for value in corner] for corner in candidate.bounds_ras],
        "several": candidate.several,
        "cut_off": candidate.cut_off,
        "checks": [{"kind": fact.kind, "words": fact.words, "verdict": verdict} for fact, (verdict, _) in checks],
    }


# ---------------------------------------------------------------- opening a candidate


def _candidate(record, number):
    rows = record["result"]["candidates"] if record["result"] else []
    if not 1 <= number <= len(rows):
        raise NotFound("Lesion candidate not found")
    return rows[number - 1]


def _mask_file(service, record, number):
    """The candidate's mask on the scan's grid, written the first time it is opened."""
    reference = service.store.revision(record["case_id"], record["revision_id"])
    folder = _folder(service, record["case_id"]) / record["id"]
    return opened_mask(service, Path(reference["ct_file"]), folder, number, number - 1, "The marks of this search are missing. Search again.")


def opened_mask(service, ct, folder, number, index, missing):
    """One of a folder's marks as a mask file on the scan's grid, written the first time it is opened.

    The mark is the record and the file only a copy of it. A file that holds anything else, such as
    another candidate's mask, would be shown and saved under this one's name, so it is written again.
    """
    path, marks = folder / f"mask-{number}.nii.gz", folder / "marks.npz"

    def state():
        try:
            return hash_file(marks), index, hash_file(path) if path.is_file() else None
        except OSError:
            raise NotFound(missing) from None

    if _CHECKED.get(path) == state():
        return path
    image, affine = imaging._image(ct)
    # As for an empty draft: a dense scan-sized array each, so one at a time across processes.
    with (service.settings.data_dir / "empty-mask-generation.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            mask = load_mark(marks, index, image.shape)
        except (OSError, KeyError, IndexError):
            raise NotFound(missing) from None
        if not _holds(path, mask, image, affine):
            imaging._save_mask(mask, image, path)
        _CHECKED[path] = state()
    return path


def _holds(path, mask, image, affine):
    """Whether a mask file is this mask on this grid."""
    if not path.is_file():
        return False
    try:
        return np.array_equal(imaging._binary_values(path, image, affine)[0], mask)
    except Exception as exc:  # A damaged file fails in as many ways as gzip, NIfTI and the checks have.
        log.warning("An opened mask could not be read and is written again (%s)", type(exc).__name__)
        return False


def _name(row):
    return f"Lesion, {row['place']}" if row["place"] else f"Lesion candidate {row['rank']}"


def candidate_revision(service, case_id, alias):
    """A read-only view of one candidate over the case's segments, as a correction candidate has."""
    match = _ALIAS.fullmatch(alias)
    if match is None:
        raise NotFound("Lesion candidate not found")
    record, number = service.store.lesion_search(case_id, match[1]), int(match[2])
    row = _candidate(record, number)
    structure = {
        "id": f"lesion:{record['id']}-{number}",
        "name": _name(row),
        "task": KIND,
        "group": "Custom",
        "color": COLOR,
        "mask_file": str(_mask_file(service, record, number)),
        **{key: row[key] for key in ("volume_ml", "voxel_count", "centroid_ras", "bounds_ras")},
        "qc": [],
    }
    return candidate_view(service, case_id, alias, record, structure, "lesion_search_candidate")


def candidate_view(service, case_id, alias, record, structure, source):
    """A revision with one unsaved structure added. `record` names the image and revision it was found on.

    It rests on the active revision when that shows the same image, so a list stays usable after a
    lesion from it was saved.
    """
    base = service.store.revision(case_id, service.store.get("cases", case_id).get("active_revision_id") or record["revision_id"])
    if service.store.resolve_reference(base)["id"] != record["reference_image_id"]:
        base = service.store.revision(case_id, record["revision_id"])
    return {
        **base,
        "id": alias,
        "parent_id": base["id"],
        "structures": [*base["structures"], {**structure, "reference_image_id": record["reference_image_id"]}],
        "source": source,
        "review_status": "unreviewed",
        "model_url": None,
        "model_manifest_url": None,
        "surface_assets": [],
    }


def open_draft(service, case_id, search_id, number, revision_id, method="nninteractive"):
    """A correction draft that starts as one candidate's mask. Nothing is saved until the reader saves it."""
    record = service.store.lesion_search(case_id, search_id)
    row = _candidate(record, number)
    if service.store.resolve_reference(service.store.revision(case_id, revision_id))["id"] != record["reference_image_id"]:
        raise ValueError("This search belongs to another image. Open that image to use its lesions.")
    path = _mask_file(service, record, number)
    names = {source["id"]: source["name"] for source in record["sources"]}
    seed = {
        "type": KIND,
        "search_id": record["id"],
        "rank": number,
        "sources": [names.get(member["source"], member["source"]) for member in row["sources"]],
        "mask_sha256": hash_file(path),
    }
    measured = {key: row[key] for key in ("volume_ml", "voxel_count", "centroid_ras", "bounds_ras")}
    return service.reviews.create_structure(case_id, revision_id, _name(row), color=COLOR, method=method, seed=seed, seed_mask=path, measured=measured)


# ---------------------------------------------------------------- the reader's verdict


def judge(service, case_id, search_id, outcome, number=None, point_ras=None):
    """Record which candidate was right, that none was, or, with no outcome, that the verdict is withdrawn.

    Each verdict is added to the record, so a change of mind leaves the earlier one readable.
    """
    if outcome not in ("candidate", "none", None):
        raise ValueError("A verdict is a candidate, none of these, or withdrawn")
    if (outcome == "candidate") != (number is not None):
        raise ValueError("Name the candidate that is right, and only then")
    if point_ras is not None:
        if outcome != "none":
            raise ValueError("Only “none of these” takes a point for where the lesion is")
        record = service.store.lesion_search(case_id, search_id)
        image, affine = imaging._image(Path(service.store.revision(case_id, record["revision_id"])["ct_file"]))
        point_ras = [float(value) for value in point_ras]
        imaging._voxel(affine, image.shape, point_ras)

    def add(record):
        if not record["result"]:
            raise ValueError("This search has not finished")
        if number is not None:
            _candidate(record, number)
        record["verdicts"].append({"outcome": outcome, "rank": number, "point_ras": point_ras, "at": now(), "by": identity.actor_id()})

    record = service.store.change_lesion_search(case_id, search_id, add)
    return _shown(_with_slices(service, record), _job(service, record))


def _unnamed(source):
    """A source as an export gives it. A saved segment's name is the reader's own text, and its ID says which it is."""
    hidden = {"reason", "name"} if source.get("kind") == "saved" else {"reason"}
    return {key: value for key, value in source.items() if key not in hidden}


def export(service, case_id):
    """The case's finished searches for counting later, without the typed text or any of its words."""
    service.store.get("cases", case_id)
    listed = []
    for record, _ in service.store.lesion_searches(case_id):
        record = _with_slices(service, _with_scores(record))
        if not (result := record["result"]):
            continue
        listed.append(
            {
                "search_id": record["id"],
                "revision_id": record["revision_id"],
                "reference_image_id": record["reference_image_id"],
                "created_at": record["created_at"],
                "completed_at": result["completed_at"],
                "software": result["software"],
                "facts": [{key: fact[key] for key in ("kind", "value")} for fact in result["facts"]],
                "words_not_understood": len(result["unread"]),
                "words_not_checked": len(result["unchecked"]),
                "sources": [_unnamed(entry) for entry in record["sources"]],
                "anatomy": [_unnamed(entry) for entry in record["anatomy"]],
                "candidates": [
                    {**row, "checks": [{key: check[key] for key in ("kind", "verdict")} for check in row["checks"]]} for row in result["candidates"]
                ],
                "verdict": _verdict(record),
                "verdicts": [{key: value for key, value in entry.items() if key != "by"} for entry in record["verdicts"]],
            }
        )
    return {
        "format": "scan3d-lesion-searches-v1",
        "notice": NOTICE,
        "case_id": case_id,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "searches": listed,
    }
