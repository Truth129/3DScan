"""Persistent, explicitly accepted direct and nnInteractive corrections in RAS.

A prediction is a draft mask, never an active segmentation revision. Immutable
candidate aliases reuse the CT review transport without adding temporary masks
to case history or rebuilding surfaces while the reviewer is still clicking.
"""

from __future__ import annotations

import hashlib
import fcntl
import json
from pathlib import Path
import re
import shutil

import numpy as np

from .fileio import atomic_json, code_fingerprint, hash_file as _digest
from . import __version__, imaging, inference_paths, run_warnings, voxtell
from .errors import NotFound
from .identity import actor_id
from .interactive_prompts import mark_name, materialize_prompt, normalize_options, normalize_prompts
from .relationships import (
    INDEPENDENT,
    ancestors,
    effective_relationship,
    normalize_relationship,
    reciprocal_updates,
    relationship_dirty,
    relationship_suggestions,
)
from .store import ReviewConflict, identifier, now, safe_id


_ALIAS = re.compile(r"review-([a-f0-9]{32})-(0|[1-9][0-9]{0,9})")
_MEASUREMENTS = {"volume_ml", "voxel_count", "bounds_ras", "centroid_ras", "qc"}
_OVERLAP_CHUNK_VOXELS = 4 * 1024 * 1024
# One AI mark can make the model drop parts of the mask it never touched, and
# the volume totals can hide that. These decide when an AI candidate warns of it.
_INTERIOR_DEPTH_MM = 2.0
_FAR_FROM_MARKS_MM = 40.0
_FAR_REMOVAL_SHARE = 0.05
# Caps on sampled voxels, mask lookups and mark voxels. With all three reached,
# on a 30 million voxel synthetic mask, the check took under half a second.
_FAR_SAMPLES = 1024 * 1024
_FAR_LOOKUPS = 128 * 1024 * 1024
_FAR_MARKS = 1024 * 1024


def _count_foreground(values, check_cancel):
    """Count complete binary masks in native order with bounded cancellation gaps."""
    count = 0
    with np.nditer(values, flags=["external_loop", "buffered", "zerosize_ok"], op_flags=["readonly"], order="K", buffersize=_OVERLAP_CHUNK_VOXELS) as chunks:
        for chunk in chunks:
            check_cancel()
            count += int(np.count_nonzero(chunk))
    return count


def _count_overlap(target, peer, check_cancel):
    """Compare matching ROI views without copying either complete source mask."""
    count = 0
    with np.nditer(
        [target, peer], flags=["external_loop", "buffered", "zerosize_ok"], op_flags=[["readonly"], ["readonly"]], order="K", buffersize=_OVERLAP_CHUNK_VOXELS
    ) as chunks:
        for selected, other in chunks:
            check_cancel()
            # Validated peers may be float-valued zero/one NIfTIs. Logical AND
            # preserves binary semantics without a whole-volume bool conversion.
            count += int(np.count_nonzero(np.logical_and(selected, other)))
    return count


def _erase_overlap(target, peer, check_cancel):
    """Update only a private writable peer's ROI, flushing bounded buffer writes."""
    with np.nditer(
        [target, peer], flags=["external_loop", "buffered", "zerosize_ok"], op_flags=[["readonly"], ["readwrite"]], order="K", buffersize=_OVERLAP_CHUNK_VOXELS
    ) as chunks:
        for selected, other in chunks:
            check_cancel()
            other[selected] = False


def _prompt_digest(prompts):
    return hashlib.sha256(json.dumps(prompts, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _summary(before_count, after_count, added, removed, voxel_volume_ml):
    return dict(
        before_voxels=before_count,
        after_voxels=after_count,
        changed_voxels=added + removed,
        added_voxels=added,
        removed_voxels=removed,
        voxel_volume_ml=voxel_volume_ml,
        before_volume_ml=before_count * voxel_volume_ml,
        after_volume_ml=after_count * voxel_volume_ml,
        volume_delta_ml=(after_count - before_count) * voxel_volume_ml,
    )


def _candidate_changes(candidate, selected):
    return {entry["id"]: entry for entry in candidate.get("affected_structures", [])} or {
        selected["id"]: dict(
            id=selected["id"],
            mask_file=candidate["mask_file"],
            summary=candidate["summary"],
            relationship=candidate.get("relationship", selected.get("relationship")),
        )
    }


def _changed_structure(structure, change):
    entry = dict(structure)
    if not change.get("metadata_only"):
        entry = {key: value for key, value in entry.items() if key not in _MEASUREMENTS}
        entry.update(
            mask_file=change["mask_file"],
            volume_ml=change["summary"]["after_volume_ml"],
            voxel_count=change["summary"]["after_voxels"],
            bounds_ras=None,
            centroid_ras=None,
            qc=[],
        )
    if change.get("relationship") is not None:
        entry["relationship"] = change["relationship"]
    return entry


def _mark_voxels(prompts, affine, shape):
    """Native voxels of every mark, as the engine's own rasterizer gave them; a description has none."""
    voxels = [np.zeros((0, 3), dtype=np.int64)]
    for prompt in prompts:
        if prompt["kind"] == "text":
            continue
        mark = materialize_prompt(prompt, affine, shape)
        if mark["kind"] == "point":
            voxels.append(np.asarray([mark["voxel"]], dtype=np.int64))
        elif mark["kind"] == "bbox":
            low, high = np.asarray(mark["bbox_ijk"]).T
            voxels.append(np.indices(high - low).reshape(3, -1).T + low)
        else:
            voxels.append(np.argwhere(mark["image"]) + np.asarray(mark["interaction_bbox"])[:, 0])
    voxels = np.concatenate(voxels)
    # Only marks covering several whole slices pass this; an even stride then
    # thins them, which can move the 40 mm edge by part of that stride.
    return voxels[:: max(1, -(-len(voxels) // _FAR_MARKS))]


def _far_removal_share(before, after, affine, prompts):
    """Share of the saved mask's interior that the candidate removed far from every mark.

    Interior voxels have every voxel centre within 2 mm, through the full affine,
    inside the saved mask, so surface jitter and parts thinner than about 4 mm do
    not count. Distance to the marks is exact in patient millimetres. A large mask
    is sampled on an even voxel lattice, so the share is then an estimate. None
    when the saved mask has no interior.
    """
    from scipy.spatial import cKDTree

    bounds = imaging._foreground_bounds(before)
    if bounds is None:
        return None
    matrix = np.asarray(affine, dtype=np.float64)[:3, :3]
    reach = np.ceil(_INTERIOR_DEPTH_MM * np.linalg.norm(np.linalg.inv(matrix), axis=1) + 1e-7).astype(int)
    offsets = np.indices(reach * 2 + 1).reshape(3, -1).T - reach
    lengths = np.linalg.norm(offsets @ matrix.T, axis=1)
    # Nearest first, so most voxels at the surface drop out after a few lookups.
    order = np.argsort(lengths, kind="stable")
    offsets = offsets[order][(lengths[order] > 0) & (lengths[order] <= _INTERIOR_DEPTH_MM + 1e-7)]
    low, high = bounds
    size = high - low + 1
    # The zero halo holds every offset, and counts the grid's edge as outside the mask.
    padded = np.zeros(tuple(size + 2 * reach), dtype=bool)
    padded[tuple(slice(r, r + s) for r, s in zip(reach, size))] = before[tuple(slice(a, b + 1) for a, b in zip(low, high))]
    limit = max(1, min(_FAR_SAMPLES, _FAR_LOOKUPS // max(1, len(offsets))))
    step = max(1, int(np.ceil((np.count_nonzero(padded) / limit) ** (1 / 3))))
    samples = np.argwhere(padded[tuple(slice(r, r + s, step) for r, s in zip(reach, size))]) * step + reach
    samples = samples[:: max(1, -(-len(samples) // limit))]
    flat, strides = padded.reshape(-1), np.asarray(padded.strides) // padded.itemsize
    inside = samples @ strides
    for delta in offsets @ strides:
        inside = inside[flat[inside + delta]]
    if not len(inside):
        return None
    voxels = np.stack(np.unravel_index(inside, padded.shape), axis=1) - reach + low
    lost = voxels[~after[tuple(voxels.T)]]
    marks = _mark_voxels(prompts, affine, before.shape)
    if len(lost) and len(marks):
        nearest = cKDTree(marks @ matrix.T).query(lost @ matrix.T, distance_upper_bound=_FAR_FROM_MARKS_MM + 1)[0]
        lost = lost[nearest > _FAR_FROM_MARKS_MM]
    return len(lost) / len(inside)


def _continued(candidate, payload, ct_digest, before_digest):
    """Whether a stored result holds this job's first Apply steps, with its marks, options and sources."""
    steps = candidate.get("batches_snapshot") or []
    return (
        bool(steps)
        and payload["batches"][: len(steps)] == steps
        and candidate.get("prompts_snapshot") == payload["prompts"][: steps[-1]["end"]]
        and candidate.get("options") == payload["options"]
        and (candidate.get("ct_sha256"), candidate.get("before_mask_sha256")) == (ct_digest, before_digest)
    )


def _stored_result(review, payload, ct_digest, before_digest):
    """The stored result of the longest run of this job's first Apply steps, or None.

    It must be the engine's own output for the same marks, options and sources, as the store
    recorded it; the engine checks the file's hash, its own card and build, and the steps' kind
    before it rebuilds from the bytes. Among equals the latest wins, which after a re-run on
    another card is that card's. Relationships change other masks only, so they need not match.
    """
    from .interactive import RESULT_IDENTITY

    best, longest = None, 0
    for candidate in review.get("candidates", {}).values():
        steps, provenance = candidate.get("batches_snapshot") or [], candidate.get("provenance") or {}
        if (
            len(steps) < longest
            or not _continued(candidate, payload, ct_digest, before_digest)
            or not candidate.get("mask_sha256")
            or provenance.get("output_mask_sha256") != candidate["mask_sha256"]
        ):
            continue
        best, longest = candidate, len(steps)
    if best is None:
        return None
    engine = {key: best["provenance"].get(key) for key in RESULT_IDENTITY}
    return dict(mask_path=best["mask_file"], mask_sha256=best["mask_sha256"], batches=longest, engine=engine)


def _replay_lines(review, payload, ct_digest, before_digest, check, voxel_volume_ml):
    """How far replays moved results the reader saw: this run's `check`, after those of the results it repeats or continues.

    A run that continues from a replayed result moves nothing itself, and its mask still holds what the
    replay moved. A result from before the replay, as after an Undo, has none of that.
    """
    earlier = [candidate for candidate in review.get("candidates", {}).values() if _continued(candidate, payload, ct_digest, before_digest)]
    checks = [(candidate.get("provenance") or {}).get("replay_check") for candidate in earlier]
    return list(
        dict.fromkeys(
            f"Repeating the earlier steps moved {moved['changed_voxels']:,} voxels ({moved['changed_voxels'] * voxel_volume_ml:.2f} mL) of the result you saw "
            f"after Apply step {moved['batches']}; recheck the whole structure before saving"
            for moved in [*checks, check]
            if moved and moved["changed_voxels"]
        )
    )


def public_review(record):
    """Return review state without source paths, checkpoint paths or mask paths."""
    result = {
        key: record.get(key)
        for key in (
            "id",
            "case_id",
            "revision_id",
            "structure_id",
            "status",
            "generation",
            "prompts",
            "job_id",
            "error",
            "accepted_revision_id",
            "created_at",
            "updated_at",
            "options",
            "batches",
            "relationship",
            "relationship_suggestions",
            "method",
        )
    }
    result["method"] = record.get("method", "nninteractive")
    candidate = record.get("candidate")
    result["candidate"] = (
        {
            key: candidate[key]
            for key in (
                "generation",
                "revision_id",
                "summary",
                "created_at",
                "relationship",
                "overlaps",
                "warnings",
                "total_changed_voxels",
                "relationship_changed",
                "preview_3d_ready",
                "model_manifest_url",
                "gpu_name",
            )
            if key in candidate
        }
        if candidate
        else None
    )
    if candidate:
        result["candidate"]["affected_structures"] = [
            {key: entry[key] for key in ("id", "name", "role", "summary", "metadata_only", "relationship") if key in entry}
            for entry in candidate.get("affected_structures", [])
        ]
    applied = record.get("batches", [])[-1]["end"] if record.get("batches") else 0
    result.update(
        applied_prompt_count=applied,
        pending_count=max(0, len(record["prompts"]) - applied),
        dirty=not candidate or candidate["generation"] != record["generation"],
    )
    # Only `batches` decides, because a row from before undo cleared its card can still hold one.
    result["inference_path"] = record.get("inference_path") if record.get("batches") else None
    result["relationship_dirty"] = relationship_dirty(record)
    result["new_structure"] = bool(record.get("new_structure"))
    if record.get("new_structure"):
        result["target"] = {key: value for key, value in record["target"].items() if key != "mask_file"}
        result["preview_revision_id"] = f"review-{record['id']}-0"
        result["seeded"] = bool(record.get("seed"))
    return result


def _generation(value):
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 2**31:
        raise ValueError("A valid correction generation is required")
    return value


def _method(value):
    if value not in ("direct", "nninteractive"):
        raise ValueError("Correction method must be direct or nninteractive")
    return value


class ReviewManager:
    def __init__(self, service):
        self.service = service
        self.store = service.store

    def _base(self, review):
        base = self.store.revision(review["case_id"], review["revision_id"])
        from .image_assets import bind_structures, public_image_asset

        asset = self.store.resolve_reference(base)
        if review.get("reference_image_id", asset["id"]) != asset["id"]:
            raise ReviewConflict("The correction belongs to another reference image")
        base = {
            **base,
            "reference_image_id": asset["id"],
            "image_asset": public_image_asset(asset),
            "structures": bind_structures(base["structures"], asset["id"]),
        }
        selected = next((s for s in base["structures"] if s["id"] == review["structure_id"]), None)
        if selected is None and review.get("new_structure"):
            selected = review.get("target")
            if (
                not selected
                or selected["id"] != review["structure_id"]
                or selected.get("task") != "custom"
                or not re.fullmatch(r"custom:[a-f0-9]{32}", selected["id"])
            ):
                raise ValueError("The provisional structure identity is invalid")
            selected = bind_structures([selected], asset["id"])[0]
        if selected is None:
            raise ValueError("The selected structure is unavailable in the source revision")
        return base, selected

    def create(self, case_id, revision_id, structure_id, relationship=None, method="nninteractive"):
        method = _method(method)
        safe_id(case_id)
        case = self.store.get("cases", case_id)
        base = self.store.revision(case_id, revision_id)
        if case.get("active_revision_id") != revision_id:
            raise ReviewConflict("Start a correction from the active revision")
        if structure_id not in {s["id"] for s in base["structures"]}:
            raise ValueError("Structure does not belong to the selected revision")
        asset = self.store.resolve_reference(base)
        initial = effective_relationship(base["structures"], structure_id)
        chosen = initial if relationship is None else normalize_relationship(relationship, base["structures"], structure_id)
        record = dict(
            id=identifier(),
            case_id=case_id,
            revision_id=revision_id,
            structure_id=structure_id,
            reference_image_id=asset["id"],
            status="draft",
            generation=0,
            prompts=[],
            job_id=None,
            candidate=None,
            candidates={},
            options=normalize_options(),
            batches=[],
            error=None,
            accepted_revision_id=None,
            relationship=chosen,
            initial_relationship=initial,
            relationship_suggestions=relationship_suggestions(base["structures"], structure_id),
            created_at=now(),
            updated_at=now(),
            schema_version=2,
            method=method,
            created_by=actor_id(),
        )
        # A reused draft can hold a job that has ended, which only a read settles.
        return self.get(case_id, self.store.open_review(record)["id"])

    def create_structure(
        self,
        case_id,
        revision_id,
        name,
        group="Custom",
        color="#e3a35d",
        relationship=None,
        method="nninteractive",
        *,
        seed=None,
        seed_mask=None,
        measured=None,
    ):
        """Create a draft target, without changing the segmentation history.

        It starts empty, or as `seed_mask`, a mask on this image's grid, with `seed` recording where
        that came from and `measured` its volume and place. A seeded draft gets its mask as a first
        result, so it can be saved as it is or corrected from there.
        """
        method = _method(method)

        def label(value, maximum, field):
            if not isinstance(value, str):
                raise ValueError(f"The segment {field} must be text")
            result = value.strip()
            if not result or len(result) > maximum or any(ord(char) < 32 or ord(char) == 127 for char in result):
                raise ValueError(f"The segment {field} must contain 1 to {maximum} printable characters")
            return result

        name, group = label(name, 128, "name"), label(group, 64, "group")
        if not isinstance(color, str) or not re.fullmatch(r"#[a-fA-F0-9]{6}", color):
            raise ValueError("The segment color must be a six-digit hex color")
        case = self.store.get("cases", case_id)
        base = self.store.revision(case_id, revision_id)
        if case.get("active_revision_id") != revision_id:
            raise ReviewConflict("Start a new segment from the active revision")
        asset = self.store.resolve_reference(base)
        session_id, structure_id = identifier(), f"custom:{identifier()}"
        chosen = normalize_relationship(relationship, base["structures"], structure_id)
        directory = self.store.case_dir(case_id) / "reviews" / session_id
        image, _ = imaging._image(Path(base["ct_file"]))
        baseline = directory / "baseline.nii.gz"
        # Remote reviewers can create targets concurrently. Bound dense empty
        # CT-sized allocations across API threads/processes, independently of
        # the inference queue; no GPU work is required to create a draft.
        with (self.service.settings.data_dir / "empty-mask-generation.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if seed_mask is None:
                imaging._save_mask(np.zeros(image.shape, dtype=np.uint8), image, baseline)
            else:
                baseline.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(seed_mask, baseline)
        target = dict(
            id=structure_id,
            name=name,
            task="custom",
            group=group,
            color=color.lower(),
            reference_image_id=asset["id"],
            mask_file=str(baseline),
            **(measured or dict(volume_ml=0.0, voxel_count=0, centroid_ras=None, bounds_ras=None)),
            qc=[],
            relationship=chosen,
        )
        record = dict(
            id=session_id,
            case_id=case_id,
            revision_id=revision_id,
            structure_id=structure_id,
            reference_image_id=asset["id"],
            new_structure=True,
            target=target,
            status="draft",
            generation=0,
            prompts=[],
            job_id=None,
            candidate=None,
            candidates={},
            options=normalize_options({"start_empty": seed_mask is None}),
            batches=[],
            relationship=chosen,
            initial_relationship=dict(INDEPENDENT),
            relationship_suggestions=[],
            error=None,
            accepted_revision_id=None,
            created_at=now(),
            updated_at=now(),
            schema_version=2,
            method=method,
            created_by=actor_id(),
            **({"seed": seed} if seed else {}),
        )
        self.store.save("review_sessions", record)
        if not seed:
            return record
        # A copy of the seed, with its overlaps and 3D preview, on the CPU lane.
        self.store.enqueue_review(case_id, session_id, 0, "review_predict")
        return self.get(case_id, session_id)

    def get(self, case_id, session_id):
        safe_id(case_id)
        return self.store.reconcile_review(case_id, session_id)

    def list(self, case_id):
        self.store.get("cases", case_id)
        return [self.get(case_id, record["id"]) for record in self.store.list("review_sessions", case_id)]

    def _prompts(self, review, prompts):
        base, _ = self._base(review)
        image, affine = imaging._image(Path(base["ct_file"]))
        normalized = normalize_prompts(prompts, affine, image.shape)
        if review.get("method") == "direct" and any(prompt["kind"] not in {"scribble", "scissors"} for prompt in normalized):
            raise ValueError("Direct editing supports paint and erase strokes or 3D scissors only")
        if review.get("method") != "direct" and any(prompt["kind"] == "scissors" for prompt in normalized):
            raise ValueError("3D scissors are only available in direct editing")
        for number, prompt in enumerate(normalized, 1):
            # A new description VoxTell cannot run here is refused now, not at a job. One already in
            # the draft is kept, so a draft still opens after VoxTell is removed.
            if prompt["kind"] == "text" and prompt not in review["prompts"]:
                voxtell.check(prompt["text"])
            # A run rasterizes every pending mark, so one that selects no voxel centre would fail
            # each Run AI or Apply, good marks with it, and a reloaded draft has no Undo. A mark
            # already in the draft is left alone: an older build's still saves, and the run names it.
            if prompt["kind"] in {"lasso", "scribble"} and prompt not in review["prompts"]:
                try:
                    materialize_prompt(prompt, affine, image.shape, mark_name(prompt, number, review.get("method") == "direct"))
                except ValueError as exc:
                    raise ValueError(f"{exc}. Draw it larger.") from None
        return normalized

    def update(self, case_id, session_id, expected_generation, prompts, options=None, relationship=None):
        review = self.get(case_id, session_id)
        _generation(expected_generation)
        base, selected = self._base(review)
        chosen = normalize_relationship(relationship, base["structures"], selected["id"]) if relationship is not None else None
        return self.store.change_review(
            case_id,
            session_id,
            expected_generation,
            self._prompts(review, prompts),
            options=normalize_options(options) if options is not None else None,
            relationship=chosen,
        )

    def predict(self, case_id, session_id, generation, full_refine=False, inference_path=None, replay=False, polarity_guard=False):
        review = self.get(case_id, session_id)
        if not isinstance(full_refine, bool):
            raise ValueError("Whole-object refinement must be a boolean")
        if not isinstance(polarity_guard, bool):
            raise ValueError("Include only adds must be a boolean")
        if review.get("method") == "direct" and full_refine:
            raise ValueError("Whole-object AI refinement is unavailable in direct editing")
        if review.get("method") == "direct" and polarity_guard:
            raise ValueError("Include only adds is an AI assist option")
        if replay and full_refine:
            raise ValueError("A re-run repeats the draft's own steps, so it cannot add a whole-object refinement")
        return self.store.enqueue_review(
            case_id,
            session_id,
            _generation(generation),
            "review_predict",
            full_refine=full_refine,
            inference_path=inference_path,
            replay=replay,
            polarity_guard=polarity_guard,
        )

    def accept(self, case_id, session_id, generation):
        self.get(case_id, session_id)
        return self.store.enqueue_review(case_id, session_id, _generation(generation), "review_accept")

    def discard(self, case_id, session_id, expected_generation=None):
        review = self.get(case_id, session_id)
        generation = review["generation"] if expected_generation is None else _generation(expected_generation)
        return self.store.change_review(case_id, session_id, generation, discard=True)

    def candidate_revision(self, case_id, alias):
        match = _ALIAS.fullmatch(alias)
        if match is None:
            raise NotFound("Correction candidate not found")
        review = self.get(case_id, match[1])
        if review["status"] == "discarded":
            raise NotFound("Correction candidate was discarded")
        base, selected = self._base(review)
        candidate = review.get("candidates", {}).get(match[2])
        if candidate is None and review.get("new_structure") and match[2] == "0":
            summary = {"after_volume_ml": selected["volume_ml"], "after_voxels": selected["voxel_count"]}
            candidate = dict(revision_id=alias, mask_file=selected["mask_file"], summary=summary)
        if not candidate or candidate["revision_id"] != alias or not Path(candidate["mask_file"]).is_file():
            raise NotFound("Correction candidate not found")
        changes = _candidate_changes(candidate, selected)
        structures = [
            _changed_structure(structure, changes[structure["id"]]) if structure["id"] in changes else dict(structure) for structure in base["structures"]
        ]
        if review.get("new_structure") and selected["id"] not in {entry["id"] for entry in structures}:
            structures.append(_changed_structure(selected, changes[selected["id"]]))
        parent = f"review-{review['id']}-0" if review.get("new_structure") and match[2] != "0" else base["id"]
        return {
            **base,
            "id": alias,
            "parent_id": parent,
            "structures": structures,
            "source": "direct_edit_candidate" if review.get("method") == "direct" else "nninteractive_candidate",
            "review_status": "unreviewed",
            "model_url": None,
            "model_manifest_url": (f"/api/cases/{case_id}/revisions/{alias}/model-manifest" if candidate.get("preview_3d_ready") else None),
            "surface_assets": candidate.get("surface_assets", []) if candidate.get("preview_3d_ready") else [],
            "preview_3d_ready": bool(candidate.get("preview_3d_ready")),
        }

    def _surface_preview(self, job, review, base, selected, changes, after, image, affine):
        """Prepare affected display assets while the target's decoded mask lives.

        The ledger belongs to this immutable candidate, not case history. Base
        geometry/assets retain their keys, so the viewer only fetches changed
        anatomy and preserves its camera, CT and WebGL context.
        """
        from . import surfaces

        by_id = {item["id"]: item for item in base["structures"]}
        if review.get("new_structure"):
            by_id[selected["id"]] = selected
        changed = {item["id"]: item for item in changes}
        assets = {asset["id"]: {key: asset[key] for key in ("id", "key", "triangles")} for asset in base.get("surface_assets", [])}
        for identity, structure in by_id.items():
            self._running(job, "predicting")
            change = changed.get(identity)
            needs_asset = identity not in assets and structure.get("voxel_count") != 0
            if not (needs_asset or change and not change.get("metadata_only")):
                continue
            source = _changed_structure(structure, change) if change else dict(structure)
            prepared = surfaces.prepare_surface(
                source,
                self.service.surface_cache,
                decoded_mask=(after, image, affine) if identity == selected["id"] else None,
                progress=lambda message: self.service.stage(job, message),
            )
            if prepared["triangles"]:
                assets[identity] = {key: prepared[key] for key in ("id", "key", "triangles")}
            else:
                assets.pop(identity, None)
        alias = f"review-{review['id']}-{review['generation']}"
        return dict(
            preview_3d_ready=True,
            model_manifest_url=f"/api/cases/{job['case_id']}/revisions/{alias}/model-manifest",
            surface_assets=[assets[identity] for identity in by_id if identity in assets],
        )

    def _running(self, job, status):
        self.service.check_cancel(job)
        review = self.store.get("review_sessions", job["payload"]["session_id"])
        if (
            review["case_id"] != job["case_id"]
            or review["generation"] != job["payload"]["generation"]
            or review["status"] != status
            or review.get("job_id") != job["id"]
        ):
            raise InterruptedError("Correction job superseded by another draft")
        return review

    def _overlaps(self, job, base, selected, after, image, affine, directory, target, summary):
        """Prefilter spatially, then hold only the target and one peer mask at a time."""
        relationship = normalize_relationship(job["payload"]["relationship"], base["structures"], selected["id"])
        updates = reciprocal_updates(base["structures"], selected, relationship)
        voxel_ml = summary["voxel_volume_ml"]
        changed_relationship = (selected.get("relationship") or INDEPENDENT) != relationship
        affected = [
            dict(
                id=selected["id"],
                name=selected["name"],
                role="target",
                summary=summary,
                mask_file=str(target) if summary["changed_voxels"] else selected["mask_file"],
                metadata_only=not bool(summary["changed_voxels"]),
                relationship=relationship,
            )
        ]
        overlaps, warnings, checked = [], [], {}
        bounds = imaging._foreground_bounds(after)
        target_bounds = None
        if bounds is not None:
            corners = imaging._world(affine, imaging._corners(bounds[0] - 0.5, bounds[1] + 0.5))
            target_bounds = np.stack((corners.min(axis=0), corners.max(axis=0)))
        parents = {entry["id"]: (entry.get("relationship") or {}).get("parent_id") for entry in base["structures"]}
        parents[selected["id"]] = relationship.get("parent_id")
        protected = ancestors(selected["id"], parents)
        protected.update(entry["id"] for entry in base["structures"] if selected["id"] in ancestors(entry["id"], parents))
        exclusive = set(relationship["exclusive_with"])
        # Every foreground voxel lies in this inclusive native-IJK box. The
        # entire target is authoritative, including unchanged baseline overlap;
        # a model's most recent prediction box is not sufficient here.
        region = tuple(slice(int(low), int(high) + 1) for low, high in zip(*bounds)) if bounds is not None else None
        target_region = after[region] if region is not None else None
        check_cancel = lambda: self.service.check_cancel(job)
        self.service.stage(job, "Checking explicit sibling relationships and preserved overlaps")
        for entry in base["structures"]:
            self.service.check_cancel(job)
            peer_id = entry["id"]
            if peer_id == selected["id"]:
                continue
            next_relationship = updates.get(peer_id)
            metadata_changed = next_relationship is not None and (entry.get("relationship") or INDEPENDENT) != next_relationship
            changed_relationship |= metadata_changed
            peer_bounds = entry.get("bounds_ras")
            disjoint = target_bounds is None or entry.get("voxel_count") == 0
            if peer_bounds is not None:
                box = np.asarray(peer_bounds, dtype=float)
                if box.shape == (2, 3) and np.isfinite(box).all() and target_bounds is not None:
                    disjoint |= bool(np.any(target_bounds[1] < box[0] - 1e-4) or np.any(box[1] < target_bounds[0] - 1e-4))
            overlap = 0
            peer_count = entry.get("voxel_count", 0)
            result_path = entry["mask_file"]
            if not disjoint:
                digest = _digest(entry["mask_file"])
                # Validate every source voxel and the full reference geometry,
                # then retain NIfTI's native layout for read-only overlap work.
                peer, _, _, _ = imaging._binary_values(Path(entry["mask_file"]), image, affine)
                peer_count = _count_foreground(peer, check_cancel)
                overlap = _count_overlap(target_region, peer[region], check_cancel)
                if overlap:
                    checked[peer_id] = dict(id=peer_id, mask_file=entry["mask_file"], sha256=digest)
                    removed = peer_id in exclusive
                    reason = (
                        "explicit_sibling"
                        if removed
                        else "parent_or_child"
                        if peer_id in protected
                        else relationship["kind"]
                        if relationship["kind"] == "independent"
                        else "unselected"
                    )
                    overlaps.append(
                        dict(
                            id=peer_id,
                            name=entry["name"],
                            voxel_count=overlap,
                            volume_ml=overlap * voxel_ml,
                            policy="removed" if removed else "preserved",
                            reason=reason,
                        )
                    )
                    if removed:
                        result_path = str(directory / f"peer-{hashlib.sha256(peer_id.encode()).hexdigest()}.nii.gz")
                        # Only a truly affected exclusive sibling needs a dense
                        # writable mask. Source arrays may be shared/read-only.
                        writable = np.array(peer, dtype=bool, order="K", copy=True)
                        _erase_overlap(target_region, writable[region], check_cancel)
                        imaging._save_mask(writable, image, Path(result_path))
                        del writable
                        if overlap == peer_count:
                            warnings.append(run_warnings.emptied(entry["name"]))
                    elif peer_id not in protected:
                        warnings.append(run_warnings.preserved(entry["name"]))
                if _digest(entry["mask_file"]) != digest:
                    raise ValueError("An overlapping source mask changed during candidate preparation")
                del peer
            removed = overlap if peer_id in exclusive else 0
            if removed or metadata_changed:
                checked.setdefault(peer_id, dict(id=peer_id, mask_file=entry["mask_file"], sha256=_digest(entry["mask_file"])))
                affected.append(
                    dict(
                        id=peer_id,
                        name=entry["name"],
                        role="exclusive_sibling",
                        summary=_summary(peer_count, peer_count - removed, 0, removed, voxel_ml),
                        mask_file=result_path,
                        metadata_only=not bool(removed),
                        relationship=next_relationship or entry.get("relationship") or dict(INDEPENDENT),
                    )
                )
        for entry in affected:
            entry["mask_sha256"] = _digest(entry["mask_file"])
        for entry in checked.values():
            self.service.check_cancel(job)
            if _digest(entry["mask_file"]) != entry["sha256"]:
                raise ValueError("An overlapping source mask changed during candidate preparation")
        return dict(
            relationship=relationship,
            affected_structures=affected,
            overlaps=overlaps,
            warnings=warnings,
            checked_sources=list(checked.values()),
            relationship_changed=bool(changed_relationship),
            total_changed_voxels=sum(entry["summary"]["changed_voxels"] for entry in affected),
        )

    def run_predict(self, job, runtime):
        review = self._running(job, "predicting")
        # Before anything is created, because a queued job can outlive its proof. Direct and
        # relationship-only jobs name no path, so this reads no file for them.
        inference_path = inference_paths.require(job.get("inference_path"))
        base, selected = self._base(review)
        directory = self.store.case_dir(job["case_id"]) / "reviews" / review["id"] / "candidates" / job["id"]
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / "mask.nii.gz"
        ct = Path(base["ct_file"])
        mask_path = Path(selected["mask_file"])
        ct_digest, before_digest = _digest(ct), _digest(mask_path)
        decoded = None
        if job["payload"].get("relationship_only"):
            alias = job["payload"].get("reuse_candidate_revision_id")
            previous = next((entry for entry in review.get("candidates", {}).values() if entry["revision_id"] == alias), None)
            if alias:
                if (
                    not previous
                    or previous["ct_sha256"] != ct_digest
                    or previous["before_mask_sha256"] != before_digest
                    or previous.get("prompts_snapshot") != job["payload"]["prompts"]
                    or previous.get("options") != job["payload"]["options"]
                    or previous.get("batches_snapshot") != job["payload"]["batches"]
                    or _digest(previous["mask_file"]) != previous["mask_sha256"]
                ):
                    raise ValueError("The prediction source changed; apply a new prediction")
                shutil.copyfile(previous["mask_file"], target)
                provenance = {**previous.get("provenance", {}), "reused_prediction": True, "source_candidate": alias}
            else:
                if job["payload"]["prompts"]:
                    raise ValueError("Unapplied prompts require a neural prediction")
                if job["payload"]["options"]["start_empty"]:
                    reference, _ = imaging._image(ct)
                    imaging._save_mask(np.zeros(reference.shape, dtype=np.uint8), reference, target)
                else:
                    shutil.copyfile(mask_path, target)
                started_as = review["seed"]["type"] if review.get("seed") else "base_mask"
                provenance = dict(engine="mask-relationship-processing", version=__version__, reused_prediction=False, source=started_as)
        elif job["payload"].get("method") == "direct":
            from .direct_edit import apply_strokes

            provenance, decoded = apply_strokes(
                ct,
                mask_path,
                job["payload"]["prompts"],
                target,
                options=job["payload"]["options"],
                progress=lambda message: self.service.stage(job, message),
                cancelled=lambda: self.service.cancelled(job),
            )
        else:
            stored = _stored_result(review, job["payload"], ct_digest, before_digest)
            provenance = runtime.predict(
                ct,
                mask_path,
                job["payload"]["prompts"],
                target,
                progress=lambda message: self.service.stage(job, message),
                cancelled=lambda: self.service.cancelled(job),
                session_key=f"{review['id']}:{review['revision_id']}:{before_digest}",
                options=job["payload"]["options"],
                batches=job["payload"]["batches"],
                # Only when set, so the default path's request and a draft with nothing stored are exactly today's.
                **({"inference_path": inference_path} if inference_path else {}),
                **({"stored": stored} if stored else {}),
            )
            if inference_path:
                # The engine measures its card as it loads, so this can only follow the run.
                inference_path.confirm(provenance.get("device"), provenance.get("gpu_name"), provenance.get("cuda_version"))
            if bound := job.get("inference_path"):
                provenance["inference_path"] = bound["id"]
        self._running(job, "predicting")
        self.service.stage(job, "Checking the candidate on the reference CT grid")
        if decoded is None:
            image, affine = imaging._image(ct)
            before, _, _ = imaging._binary(mask_path, image, affine)
            after, _, _ = imaging._binary(target, image, affine)
        else:
            before, after, image, affine = decoded
            del decoded
        if review.get("seed"):
            # The segment is new to the case, so all of it is a change, the mask it started from too.
            before = np.zeros_like(after)
        # Count in bounded chunks; avoid allocating several full CT-sized XOR,
        # addition and removal workspaces beside the model's resident tensors.
        before_flat, after_flat = before.reshape(-1), after.reshape(-1)
        before_count = after_count = added = removed = 0
        for start in range(0, before_flat.size, 4 * 1024 * 1024):
            self.service.check_cancel(job)
            a, b = before_flat[start : start + 4 * 1024 * 1024], after_flat[start : start + 4 * 1024 * 1024]
            before_count += int(np.count_nonzero(a))
            after_count += int(np.count_nonzero(b))
            added += int(np.count_nonzero(b & ~a))
            removed += int(np.count_nonzero(a & ~b))
        voxel_volume_ml = abs(float(np.linalg.det(affine[:3, :3]))) / 1000
        summary = _summary(before_count, after_count, added, removed, voxel_volume_ml)
        # A direct edit changes only what was drawn or cut; the model can change anything it re-predicts.
        # An Exclude description has no place in the scan, so its removals would all read as far from
        # the marks. An Include one only adds, so the check still holds for what the marks' steps removed.
        described = any(prompt["kind"] == "text" and not prompt["include"] for prompt in job["payload"]["prompts"])
        far = (
            None
            if job["payload"].get("method") == "direct" or not removed or described
            else _far_removal_share(before, after, affine, job["payload"]["prompts"])
        )
        del before, before_flat, after_flat, a, b
        overlap = self._overlaps(job, base, selected, after, image, affine, directory, target, summary)
        if far is not None and far >= _FAR_REMOVAL_SHARE:
            overlap["warnings"].insert(
                0,
                f"AI assist removed {far:.0%} of the original mask's interior more than {_FAR_FROM_MARKS_MM:.0f} mm from every mark; "
                "check the whole structure before saving",
            )
        # A stored result that could not be rebuilt from, as after a re-run on another card, was still
        # compared with the replay at its step: those are voxels the reader already inspected. The
        # draft's later results hold them too, until it is saved.
        overlap["warnings"][:0] = _replay_lines(review, job["payload"], ct_digest, before_digest, provenance.get("replay_check"), voxel_volume_ml)
        # Only steps this run made; a relationship-only Apply repeats none. Not found is a valid answer.
        steps = [] if provenance.get("reused_prediction") else provenance.get("batch_statistics") or []
        if any(step.get("kind") == "text" and step.get("found_voxels") == 0 for step in steps):
            overlap["warnings"].insert(0, "VoxTell found nothing for this description.")
        # For AI candidates too, so Candidate in 3D shows what Save keeps, including a loss far from the marks.
        preview = self._surface_preview(job, review, base, selected, overlap["affected_structures"], after, image, affine)
        del after
        if _digest(ct) != ct_digest or _digest(mask_path) != before_digest:
            raise ValueError("The source CT or mask changed during interactive prediction")
        candidate = dict(
            generation=review["generation"],
            revision_id=f"review-{review['id']}-{review['generation']}",
            mask_file=str(target),
            summary=summary,
            created_at=now(),
            provenance=provenance,
            prompts_snapshot=job["payload"]["prompts"],
            options=job["payload"]["options"],
            batches_snapshot=job["payload"]["batches"],
            prompts_sha256=_prompt_digest(job["payload"]["prompts"]),
            ct_sha256=ct_digest,
            before_mask_sha256=before_digest,
            mask_sha256=_digest(target),
            **overlap,
            **preview,
        )
        # From provenance, because a relationship-only Apply reuses this card's mask and names no path.
        if "inference_path" in provenance and provenance.get("gpu_name"):
            candidate["gpu_name"] = provenance["gpu_name"]
        atomic_json(directory / "candidate.json", candidate)
        self.service.check_cancel(job)
        return self.store.publish_review_candidate(job, candidate)

    def run_accept(self, job):
        review = self._running(job, "accepting")
        if self.store.get("cases", job["case_id"]).get("active_revision_id") != review["revision_id"]:
            raise ValueError("The active revision changed; start a review from the current revision")
        candidate = review.get("candidate")
        if not candidate or candidate["generation"] != review["generation"] or candidate["revision_id"] != job["payload"].get("candidate_revision_id"):
            raise ValueError("The candidate changed; inspect the current preview before accepting")
        allow_empty = review.get("method") == "direct" and not review.get("new_structure")
        if (not candidate["summary"]["after_voxels"] and not allow_empty) or not (
            candidate.get("total_changed_voxels", candidate["summary"]["changed_voxels"]) or candidate.get("relationship_changed")
        ):
            raise ValueError("Only a changed candidate can be accepted" if allow_empty else "Only a nonempty, changed candidate can be accepted")
        base, selected = self._base(review)
        ct = Path(base["ct_file"])

        def verify_sources():
            self._running(job, "accepting")
            if (
                _digest(ct) != candidate["ct_sha256"]
                or _digest(selected["mask_file"]) != candidate["before_mask_sha256"]
                or _digest(candidate["mask_file"]) != candidate["mask_sha256"]
            ):
                raise ValueError("A correction source or candidate changed; generate a new candidate")
            records = {entry["id"]: entry for entry in base["structures"]}
            for entry in candidate.get("checked_sources", []):
                self.service.check_cancel(job)
                if entry["id"] not in records or records[entry["id"]]["mask_file"] != entry["mask_file"] or _digest(entry["mask_file"]) != entry["sha256"]:
                    raise ValueError("An overlapping source mask changed; generate a new candidate")
            for entry in candidate.get("affected_structures", []):
                self.service.check_cancel(job)
                if _digest(entry["mask_file"]) != entry["mask_sha256"]:
                    raise ValueError("An affected candidate mask changed; generate a new candidate")

        verify_sources()
        changes = _candidate_changes(candidate, selected)
        if candidate.get("relationship", INDEPENDENT) != job["payload"].get("relationship", INDEPENDENT):
            raise ReviewConflict("The segment relationship changed; inspect its current candidate")
        structures = []
        for structure in base["structures"]:
            entry = dict(structure)
            if entry["id"] in changes:
                change = changes[entry["id"]]
                if not change.get("metadata_only"):
                    entry = {key: value for key, value in entry.items() if key not in _MEASUREMENTS}
                    entry["mask_file"] = change["mask_file"]
                if change.get("relationship") is not None:
                    entry["relationship"] = change["relationship"]
            structures.append(entry)
        is_new = bool(review.get("new_structure"))
        if is_new:
            if selected["id"] in {structure["id"] for structure in base["structures"]}:
                raise ReviewConflict("This new structure already belongs to the base revision")
            entry = {key: value for key, value in selected.items() if key not in _MEASUREMENTS}
            entry["mask_file"] = candidate["mask_file"]
            entry["relationship"] = candidate.get("relationship", INDEPENDENT)
            structures.append(entry)
        affected_ledger = public_review(review)["candidate"].get("affected_structures", [])
        source_hashes = {entry["id"]: entry["sha256"] for entry in candidate.get("checked_sources", [])}
        source_hashes[selected["id"]] = candidate["before_mask_sha256"]
        for entry in affected_ledger:
            entry["before_mask_sha256"] = source_hashes[entry["id"]]
            entry["after_mask_sha256"] = changes[entry["id"]]["mask_sha256"]
        method = review.get("method", "nninteractive")
        source = (
            ("direct_edit_new_structure" if is_new else "direct_edit_correction")
            if method == "direct"
            else ("nninteractive_new_structure" if is_new else "nninteractive_correction")
        )
        operation = dict(
            type=source,
            method=method,
            session_id=review["id"],
            generation=review["generation"],
            structure_id=review["structure_id"],
            input_revision_id=base["id"],
            prompts=job["payload"]["prompts"],
            prompts_sha256=candidate["prompts_sha256"],
            options=candidate.get("options"),
            batches=candidate.get("batches_snapshot"),
            summary=candidate["summary"],
            runtime=candidate.get("provenance"),
            relationship=candidate.get("relationship", INDEPENDENT),
            affected_structures=affected_ledger,
            overlaps=candidate.get("overlaps", []),
            warnings=candidate.get("warnings", []),
            total_changed_voxels=candidate.get("total_changed_voxels", candidate["summary"]["changed_voxels"]),
            relationship_changed=candidate.get("relationship_changed", False),
            ct_sha256=candidate["ct_sha256"],
            before_mask_sha256=candidate["before_mask_sha256"],
            after_mask_sha256=candidate["mask_sha256"],
            code_version=__version__,
            code_sha256=code_fingerprint(),
        )
        if is_new:
            operation["new_structure"] = {key: value for key, value in selected.items() if key != "mask_file"}
            operation["new_structure"]["relationship"] = candidate.get("relationship", INDEPENDENT)
            if review.get("seed"):
                operation["seed"] = review["seed"]
        self.service.stage(job, "Preparing the accepted correction and updating its surface")
        revision = self.service.build_revision(
            job["case_id"],
            ct,
            structures,
            source=source,
            parent=base["id"],
            operation=operation,
            acquisition=base.get("acquisition"),
            job=job,
            inference_manifest=base.get("inference_manifest"),
        )
        verify_sources()
        revision["review_status"] = "corrected"
        atomic_json(Path(revision["directory"]) / "revision.json", revision)
        return revision
