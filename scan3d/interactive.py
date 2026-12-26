"""Stateful, workstation-only nnInteractive correction of one binary mask.

Arrays retain nibabel's native i,j,k order. nnInteractive accepts voxel arrays
and does not apply image spacing or patient transforms; physical RAS prompts
are therefore transformed through the complete reference CT affine here.
Nothing in this module downloads weights, activates revisions, or imports a
GPU runtime merely to answer a readiness request.
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from importlib import metadata
from pathlib import Path
import gc
import hashlib
import os
import sys
import threading
import time

import numpy as np

from .config import device_request as configured_device
from .fileio import hash_file
from .imaging import _binary, _image, _save_mask, _voxel
from .segmentation import SegmentationCancelled, _device_info


ENGINE_VERSION = "2.9.0"
MODEL_ID = "nnInteractive_v2.0"
MODEL_REPOSITORY = "MIC-DKFZ/nnInteractive"
MODEL_REVISION = "363751c68475583a239472aa9fbcf1dc3e8b2ff7"
CHECKPOINT_SHA256 = "72d0ab9e82da353b590aab0983d2f172bcec3de7f7d74f9ea3479a1d5c08442a"
MODEL_LICENSE = "CC BY-NC-SA 4.0"
MIOPEN_FIND_MODE = "FAST"
# A stored result is rebuilt from only on the model, card, build and adapter code that made it,
# so a draft's later steps never continue another card's bytes, nor bytes an older adapter made
# (one from before Refine kept marks would otherwise get every earlier mark back).
RESULT_IDENTITY = (
    "engine",
    "engine_version",
    "checkpoint_sha256",
    "device",
    "gpu_name",
    "torch_version",
    "hip_version",
    "cuda_version",
    "wrapper_sha256",
    "batch_adapter_sha256",
    "prompt_rasterizer_sha256",
    # Only a history with a description has these, and the encoder's only when one of them needed
    # it, as its run recorded, so a draft without either compares as before.
    "voxtell_sha256",
    "text_encoder_sha256",
)


@contextmanager
def _kernel_settings():
    """Avoid exhaustive cold MIOpen search during this interactive GPU stage.

    nnInteractive enables convolution benchmarking in its constructor. On a
    cold ROCm cache that can spend minutes searching before the first result.
    FAST uses MIOpen's immediate/find database path; the reference grid, model,
    device, and numerical precision remain unchanged. Set this before torch's
    first MIOpen call and restore the process settings before another GPU job.
    """
    previous_mode = os.environ.get("MIOPEN_FIND_MODE")
    os.environ["MIOPEN_FIND_MODE"] = MIOPEN_FIND_MODE
    try:
        import torch

        previous_benchmark = torch.backends.cudnn.benchmark
        previous_threads = torch.get_num_threads()
        try:
            torch.backends.cudnn.benchmark = False
            torch.set_num_threads(min(8, os.cpu_count() or 1))
            yield
        finally:
            torch.backends.cudnn.benchmark = previous_benchmark
            torch.set_num_threads(previous_threads)
    finally:
        if previous_mode is None:
            os.environ.pop("MIOPEN_FIND_MODE", None)
        else:
            os.environ["MIOPEN_FIND_MODE"] = previous_mode


def _model_path() -> Path:
    default = Path(__file__).resolve().parents[1] / ".runtime" / "nninteractive" / MODEL_ID
    return Path(os.environ.get("SCAN3D_NNINTERACTIVE_MODEL", str(default))).expanduser().resolve()


def _identity(path: Path) -> tuple:
    path = Path(path).resolve()
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=32)
def _sha256(identity: tuple) -> str:
    return hash_file(identity[0])


def _model_files(directory: Path) -> list[Path]:
    # Deliberately load the pinned fold instead of guessing among checkpoints.
    # inference_info.json holds the channel of each prompt kind, and upstream guesses v1.0's without it,
    # so a folder that lacks it, such as v1.0's, is not this model.
    files = [directory / name for name in ("fold_0/checkpoint_final.pth", "plans.json", "dataset.json", "inference_info.json")]
    if any(not path.is_file() or path.stat().st_size == 0 for path in files):
        raise RuntimeError("The pinned nnInteractive model has not been installed completely")
    return files


def status() -> dict:
    """Lightweight availability, with no torch import, GPU probe, or local paths.

    File presence is checked here; checkpoint integrity and the selected device
    are verified by the worker process before any prediction.
    """
    versions = {}
    for name in ("nnInteractive", "nninteractive-client"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    installed = all(versions.values())
    try:
        _model_files(_model_path())
        model_available = True
    except (OSError, RuntimeError):
        model_available = False
    reason = None
    if not installed:
        reason = "nnInteractive and its matching client package are not installed"
    elif any(version != ENGINE_VERSION for version in versions.values()):
        reason = f"This correction adapter requires nnInteractive {ENGINE_VERSION} and its matching client"
    elif not model_available:
        reason = "The pinned nnInteractive model has not been installed completely"
    return {
        "installed": installed,
        "version": versions["nnInteractive"],
        "model_available": model_available,
        "available": reason is None,
        "reason": reason,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "license": MODEL_LICENSE,
    }


def _new_session(device_info: dict):
    import torch
    from nnInteractive.inference.inference_session import nnInteractiveInferenceSession

    session = nnInteractiveInferenceSession(
        device=torch.device(f"cuda:{device_info['gpu_index']}" if "gpu_index" in device_info else "cpu"),
        use_torch_compile=False,
        verbose=False,
        torch_n_threads=min(8, os.cpu_count() or 1),
        do_autozoom=True,
        interactions_storage="blosc2",
        enable_undo=True,
    )
    # The upstream constructor overrides this flag; change it before its model
    # initialization performs the first 192-cubed warmup convolution.
    torch.backends.cudnn.benchmark = False
    return session


def _prompts(prompts: list[dict], affine: np.ndarray, shape: tuple) -> list[dict]:
    from .interactive_prompts import normalize_prompts

    normalized = normalize_prompts(prompts, affine, shape)
    return [{**item, "voxel": _voxel(affine, shape, item["ras"]).tolist()} if item["kind"] == "point" else item for item in normalized]


def _batches(records, count, prompts=()):
    if not isinstance(records, list) or len(records) > 256:
        raise ValueError("Correction apply history must contain at most 256 batches")
    result, previous = [], 0
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Every correction apply boundary must be a record")
        end = record.get("end")
        full = record.get("full_refine", False)
        autozoom = record.get("autozoom", True)
        legacy = record.get("legacy", False)
        guard = record.get("polarity_guard", False)
        if (
            isinstance(end, bool)
            or not isinstance(end, int)
            or not previous <= end <= count
            or not all(isinstance(value, bool) for value in (full, autozoom, legacy, guard))
            or (end == previous and not full)
            or (guard and legacy)
        ):
            raise ValueError("Invalid correction apply boundary")
        # A description replaces the working mask's prompt state, so it is a step of its own.
        if any(prompt["kind"] == "text" for prompt in prompts[previous:end]) and (end != previous + 1 or full or legacy or guard):
            raise ValueError("A description runs as an Apply step of its own, with no other mark, guard or whole-mask refinement")
        # Only a guarded step names its guard, so every earlier record reads as it always has.
        result.append({"end": end, "autozoom": autozoom, "full_refine": full, "legacy": legacy, **({"polarity_guard": True} if guard else {})})
        previous = end
    if previous != count:
        raise ValueError("Apply history must cover every correction prompt")
    return result


def _stored(value, history):
    """A stored result for the first `batches` Apply steps of this history, or None."""
    if value is None:
        return None
    if (
        not isinstance(value, dict)
        or history is None
        or set(value) != {"mask_path", "mask_sha256", "batches", "engine"}
        or not isinstance(value["mask_path"], str)
        or not isinstance(value["mask_sha256"], str)
        or not isinstance(value["engine"], dict)
        or isinstance(value["batches"], bool)
        or not isinstance(value["batches"], int)
        or not 1 <= value["batches"] <= len(history)
    ):
        raise ValueError("Invalid stored correction result")
    return {**value, "mask_path": Path(value["mask_path"]).resolve()}


def _step_seed(session_key: str, index: int) -> int:
    """NumPy's seed for one Apply step of one draft.

    Upstream 2.9 seeds its own generator, so no engine step draws from NumPy's today. Should one
    again, a seed from the draft and the step's place, not the process, lets a replay, a restore or
    another worker draw what the first run drew.
    """
    return int.from_bytes(hashlib.sha256(f"{session_key}|{index}".encode()).digest()[:4], "big")


def _marks(prompts, affine, shape, start=0):
    """The engine's form of these normalized marks, numbered by their place in the draft.

    Descriptions are not marks: they have no place in the scan, and their result is the mask.
    """
    from .interactive_prompts import mark_name, materialize_prompt

    # A draft saved before such marks were refused can hold one; name it.
    return [
        materialize_prompt(prompt, affine, shape, mark_name(prompt, start + number)) for number, prompt in enumerate(prompts, 1) if prompt["kind"] != "text"
    ]


def _text_identity(prompts, encoder: bool) -> dict:
    """The VoxTell identity keys of a history, none when it has no description.

    `encoder` is whether a description in it needed the text encoder, as its run recorded it, never
    what is installed now, so a stored step restores with VoxTell's files moved aside.
    """
    if not any(prompt["kind"] == "text" for prompt in prompts):
        return {}
    from . import voxtell_engine

    return voxtell_engine.identity(encoder)


def _described(target, found, include):
    """The working mask with VoxTell's mask added (Include) or taken away (Exclude), in bounded slabs.

    Returns a copy, never the target itself, which upstream clears when it takes a new initial mask,
    with how many voxels changed and their box.
    """
    combined = target.copy()
    changed, low, high = 0, None, None
    for offset in range(0, target.shape[0], 16):
        view, mask = combined[offset : offset + 16], found[offset : offset + 16]
        view[mask] = 1 if include else 0
        difference = view != target[offset : offset + 16]
        count = int(np.count_nonzero(difference))
        if not count:
            continue
        changed += count
        extent = [np.flatnonzero(difference.any(axis=tuple(a for a in range(3) if a != axis))) for axis in range(3)]
        lows = np.array([offset + extent[0][0], extent[1][0], extent[2][0]])
        highs = np.array([offset + extent[0][-1], extent[1][-1], extent[2][-1]]) + 1
        low = lows if low is None else np.minimum(low, lows)
        high = highs if high is None else np.maximum(high, highs)
    box = [[int(a), int(b)] for a, b in zip(low, high)] if changed else None
    return combined, changed, box


def _summary(before: np.ndarray, after: np.ndarray, affine: np.ndarray) -> dict:
    # Slab reductions avoid allocating a full-volume difference mask per click.
    changed = before_count = after_count = 0
    for offset in range(0, before.shape[0], 16):
        initial = before[offset : offset + 16]
        current = after[offset : offset + 16]
        changed += int(np.count_nonzero(initial != current))
        before_count += int(np.count_nonzero(initial))
        after_count += int(np.count_nonzero(current))
    voxel_ml = abs(float(np.linalg.det(affine[:3, :3]))) / 1000
    return {
        "changed_voxels": changed,
        "before_voxel_count": before_count,
        "after_voxel_count": after_count,
        "before_volume_ml": before_count * voxel_ml,
        "after_volume_ml": after_count * voxel_ml,
    }


class InteractiveRuntime:
    """Keep one loaded model and CT between prompts, on one thread.

    The service runs this engine inside the supervised worker process from
    `interactive_worker`, never in the API process. Validation scripts may
    still run it directly in their own process.
    """

    def __init__(self):
        self._session = None
        self._model_identity = None
        self._model_provenance = None
        self._device = None
        self._ct_identity = None
        self._image = self._affine = self._baseline = self._target = None
        self._state_key = None
        self._applied = []
        self._applied_batches = []
        self._owner_thread = None
        # VoxTell loads at the first description and is dropped with the session.
        self._voxtell = None
        # Whether a description in `_applied` needed the text encoder.
        self._used_encoder = False

    @staticmethod
    def _cancel(cancelled):
        if cancelled():
            raise SegmentationCancelled("nnInteractive correction was cancelled")

    def _load_model(self, progress):
        readiness = status()
        if not readiness["available"]:
            raise RuntimeError(readiness["reason"])
        directory = _model_path()
        files = _model_files(directory)
        device_request = configured_device()
        identity = (tuple(_identity(path) for path in files), device_request)
        if self._session is not None and identity == self._model_identity:
            return
        self.release()
        progress("Loading the nnInteractive correction model")
        hashes = {path.relative_to(directory).as_posix(): _sha256(_identity(path)) for path in files}
        checkpoint_hash = hashes["fold_0/checkpoint_final.pth"]
        if checkpoint_hash != CHECKPOINT_SHA256:
            raise RuntimeError("nnInteractive checkpoint integrity does not match the pinned official model")
        device = _device_info(device_request)
        self._device = device
        self._session = _new_session(device)
        # Loading also warms the network. This runs on the same thread as prediction.
        self._session.initialize_from_trained_model_folder(str(directory), use_fold=0)
        if not self._session.supports_initial_label or not self._session.supported_interactions.get("points"):
            raise RuntimeError("This nnInteractive checkpoint cannot refine an existing mask with points")
        self._model_identity = identity
        self._model_provenance = {
            "engine": "nnInteractive",
            "engine_version": ENGINE_VERSION,
            "model_id": MODEL_ID,
            "model_repository": MODEL_REPOSITORY,
            "model_revision": MODEL_REVISION,
            "checkpoint_sha256": checkpoint_hash,
            "model_files_sha256": hashes,
            "license": MODEL_LICENSE,
            "device": device["selected_device"],
            "gpu_name": device.get("gpu_name"),
            "torch_version": device["torch"],
            "hip_version": device.get("hip"),
            "cuda_version": device.get("cuda"),
            "compile": False,
            "autozoom": True,
            "interaction_storage": "blosc2",
            # MIOpen is ROCm's. Other builds never read the setting, so it did not shape their result.
            "miopen_find_mode": MIOPEN_FIND_MODE if device.get("hip") else None,
            "convolution_benchmark": False,
            "torch_threads": min(8, os.cpu_count() or 1),
            "axis_order": "native_i_j_k",
            "coordinate_system": "RAS_mm",
            "wrapper_sha256": _sha256(_identity(Path(__file__))),
        }

    def predict(
        self,
        ct_path: Path,
        mask_path: Path,
        prompts: list[dict],
        output_path: Path,
        progress,
        cancelled,
        session_key: str,
        *,
        batches=None,
        options=None,
        stored=None,
    ) -> dict:
        thread = threading.get_ident()
        if self._owner_thread is not None and self._owner_thread != thread:
            raise RuntimeError("nnInteractive runtime must remain on its owning GPU worker thread")
        with _kernel_settings():
            return self._predict(ct_path, mask_path, prompts, output_path, progress, cancelled, session_key, batches=batches, options=options, stored=stored)

    def _predict(
        self,
        ct_path: Path,
        mask_path: Path,
        prompts: list[dict],
        output_path: Path,
        progress,
        cancelled,
        session_key: str,
        *,
        batches=None,
        options=None,
        stored=None,
    ) -> dict:
        """Write an uncommitted candidate, reusing an exact warm prompt prefix.

        Without one, as after Undo, an edited prompt, a failure or a new worker,
        `stored` names the stored result of this draft's first Apply steps. The
        session is rebuilt from its mask and the draft's marks with no forward
        pass, which gives the warm session's state at that step byte for byte,
        and only later steps run. Otherwise the original mask is reloaded and
        every step replays. A cancelled or failed prediction invalidates all
        warm state before another request.
        """
        thread = threading.get_ident()
        if self._owner_thread is not None and self._owner_thread != thread:
            raise RuntimeError("nnInteractive runtime must remain on its owning GPU worker thread")
        self._owner_thread = thread
        # Each step seeds NumPy's global generator; give the rest of the process its own back.
        generator = np.random.get_state()  # noqa: NPY002
        try:
            started = time.monotonic()
            self._cancel(cancelled)
            ct_path, mask_path, output_path = (Path(path).resolve() for path in (ct_path, mask_path, output_path))
            if output_path in {ct_path, mask_path}:
                raise ValueError("A correction must write a new candidate mask")
            if not isinstance(session_key, str) or not session_key:
                raise ValueError("A correction session key is required")
            ct_identity, mask_identity = _identity(ct_path), _identity(mask_path)
            image, affine = _image(ct_path)
            normalized = _prompts(prompts, affine, image.shape)
            settings = {"autozoom": True, "start_empty": False, **(options or {})}
            if set(settings) != {"autozoom", "start_empty"} or not all(isinstance(v, bool) for v in settings.values()):
                raise ValueError("Invalid correction options")
            # Standalone callers retain the original point-wise API. Application
            # jobs always supply their persisted Apply boundaries explicitly.
            history = _batches(batches, len(normalized), normalized) if batches is not None else None
            stored = _stored(stored, history)
            model_started = time.monotonic()
            self._load_model(progress)
            model_seconds = time.monotonic() - model_started
            self._owner_thread = thread
            self._cancel(cancelled)
            prepare_started = time.monotonic()
            if self._ct_identity != ct_identity:
                progress("Preparing the source CT for interactive correction")
                values = np.asanyarray(image.dataobj)
                if values.dtype.kind not in "buif" or not np.isfinite(values).all():
                    raise ValueError("Reference CT must contain finite scalar intensities")
                if float(values.min()) == float(values.max()):
                    raise ValueError("Reference CT has no intensity variation for interactive correction")
                # nnInteractive normalizes its own float32 copy. Do not window,
                # resample, reorient, or transpose the clinical reference here.
                self._session.set_image(values[None])
                self._ct_identity = ct_identity
                self._image, self._affine = image, affine
                self._state_key = None
            state_key = (session_key, ct_identity, mask_identity, settings["start_empty"], history is not None)
            prefix = (
                self._state_key == state_key
                and len(normalized) >= len(self._applied)
                and normalized[: len(self._applied)] == self._applied
                and (history is None or (len(history) >= len(self._applied_batches) and history[: len(self._applied_batches)] == self._applied_batches))
            )
            restored = refused = check = replay_check = None
            if not prefix:
                progress("Initializing correction from the saved segmentation")
                baseline, _, _ = _binary(mask_path, image, affine)
                self._baseline = baseline
                # Reuse the target for the same image, but never alias baseline.
                if self._target is None or self._target.shape != image.shape:
                    self._target = np.zeros(image.shape, dtype=np.uint8)
                self._session.set_target_buffer(self._target)
                initial = np.zeros_like(baseline) if settings["start_empty"] else baseline
                if stored is not None:
                    use, refused = self._stored_use(stored, history, normalized)
                    if use == "restore":
                        initial, _, _ = _binary(stored["mask_path"], image, affine)
                        restored = stored
                    elif use == "compare":
                        check = stored
                self._session.add_initial_seg_interaction(initial, run_prediction=False)
                # Fail before any prompt if an upstream version changes initial
                # mask semantics. Slab comparisons bound temporary memory even
                # for a whole-body CT rather than allocating a full-volume diff.
                if self._target.shape != initial.shape or any(
                    not np.array_equal(self._target[offset : offset + 16], initial[offset : offset + 16]) for offset in range(0, baseline.shape[0], 16)
                ):
                    raise RuntimeError("nnInteractive changed the saved mask during initialization")
                self._state_key, self._applied, self._applied_batches, self._used_encoder = state_key, [], [], False
                if restored is not None:
                    from .interactive_batch import keep_marks

                    count = restored["batches"]
                    end = history[count - 1]["end"]
                    progress(f"Continuing from the stored result of Apply step {count}")
                    # Every applied mark, because Refine whole mask and a description keep them too.
                    keep_marks(self._session, _marks(normalized[:end], affine, image.shape), cancelled)
                    self._applied, self._applied_batches = normalized[:end], history[:count]
                    self._used_encoder = bool(restored["engine"].get("text_encoder_sha256"))
            prepare_seconds = time.monotonic() - prepare_started
            # Marks this request did not run again: warm, restored, or none on a replay.
            started_from = len(self._applied)
            applied_now = 0
            changed_bbox = None
            prediction_started = time.monotonic()
            batch_statistics = []
            if history is None:
                for prompt in normalized[len(self._applied) :]:
                    self._cancel(cancelled)
                    if prompt["kind"] != "point":
                        raise ValueError("Drawing tools require persisted Apply batch boundaries")
                    np.random.seed(_step_seed(session_key, len(self._applied)))  # noqa: NPY002
                    progress(f"Refining segmentation with point {len(self._applied) + 1} of {len(normalized)}")
                    changed_bbox = self._session.add_point_interaction(prompt["voxel"], include_interaction=prompt["include"], run_prediction=True)
                    self._cancel(cancelled)
                    self._applied.append(prompt)
                    applied_now += 1
            else:
                from .interactive_batch import guard_polarity, polarity_snapshot, register_and_predict, refine_whole_mask

                for batch in history[len(self._applied_batches) :]:
                    self._cancel(cancelled)
                    # By the step's place in the draft, so a warm run, a restore and a replay agree.
                    np.random.seed(_step_seed(session_key, len(self._applied_batches)))  # noqa: NPY002
                    start, end = len(self._applied), batch["end"]
                    pending = normalized[start:end]
                    if batch["legacy"]:
                        for prompt in pending:
                            if prompt["kind"] != "point":
                                raise ValueError("Legacy prediction history supports points only")
                            changed_bbox = self._session.add_point_interaction(prompt["voxel"], include_interaction=prompt["include"], run_prediction=True)
                            self._cancel(cancelled)
                            applied_now += 1
                    elif pending and pending[0]["kind"] == "text":
                        stats, box = self._describe(pending[0], _marks(normalized[:start], affine, image.shape), image, affine, progress, cancelled)
                        self._used_encoder = self._used_encoder or stats["embedding"] == "encoder"
                        batch_statistics.append(stats)
                        changed_bbox = box or changed_bbox
                        applied_now += 1
                    elif pending:
                        marks = _marks(pending, affine, image.shape, start)
                        # Include only adds: a step whose marks share one polarity keeps to it. A mixed step is unguarded.
                        polarities = {prompt["include"] for prompt in pending}
                        guarded = batch.get("polarity_guard", False) and len(polarities) == 1
                        snapshot = polarity_snapshot(self._target) if guarded else None
                        stats = register_and_predict(self._session, marks, progress, cancelled, autozoom=batch["autozoom"])
                        if guarded:
                            self._cancel(cancelled)
                            stats["polarity_guard"] = guard_polarity(self._session, self._target, snapshot, polarities.pop())
                        batch_statistics.append(stats)
                        changed_bbox = stats.get("changed_bbox_ijk", changed_bbox)
                        applied_now += stats["prediction_regions"]
                    if batch["full_refine"]:
                        progress("Refining the whole current mask")
                        marks = _marks(normalized[:end], affine, image.shape)
                        full_stats = refine_whole_mask(self._session, progress, cancelled, autozoom=batch["autozoom"], marks=marks)
                        batch_statistics.append(full_stats)
                        changed_bbox = full_stats.get("changed_bbox_ijk", changed_bbox)
                        applied_now += full_stats["prediction_regions"]
                    self._cancel(cancelled)
                    self._applied = normalized[:end]
                    self._applied_batches.append(batch)
                    if check is not None and len(self._applied_batches) == check["batches"]:
                        # The reader saw the stored result of this step; say how far the replay moved from it.
                        moved = self._changed_since(check, image, affine)
                        replay_check = None if moved is None else {"batches": check["batches"], "changed_voxels": moved}
            prediction_seconds = time.monotonic() - prediction_started
            self._cancel(cancelled)
            if self._target.dtype != np.uint8 or self._target.min() < 0 or self._target.max() > 1:
                raise RuntimeError("nnInteractive returned a nonbinary candidate mask")
            summary = _summary(self._baseline, self._target, affine)
            provenance = {
                **self._model_provenance,
                **summary,
                "prompts": normalized,
                "prompt_count": len(normalized),
                "predictions_this_request": applied_now,
                "apply_batches": history,
                "options": settings,
                "batch_statistics": batch_statistics,
                "autozoom": settings["autozoom"],
                "batch_adapter_sha256": _sha256(_identity(Path(__file__).with_name("interactive_batch.py"))),
                "prompt_rasterizer_sha256": _sha256(_identity(Path(__file__).with_name("interactive_prompts.py"))),
                "reused_prompt_prefix": prefix,
                "restored": {"batches": restored["batches"], "mask_sha256": restored["mask_sha256"]} if restored else None,
                "stored_result_refused": refused,
                "replay_check": replay_check,
                "started_from_prompts": started_from,
                "last_changed_bbox_ijk": changed_bbox,
                "source_ct_sha256": _sha256(ct_identity),
                "input_mask_sha256": _sha256(mask_identity),
                **_text_identity(normalized, self._used_encoder),
            }
            if any(prompt["kind"] == "text" for prompt in normalized):
                from . import voxtell_engine

                provenance["voxtell"] = voxtell_engine.provenance(self._used_encoder)
            self._cancel(cancelled)
            artifact_started = time.monotonic()
            _save_mask(self._target, image, output_path)
            provenance["output_mask_sha256"] = _sha256(_identity(output_path))
            provenance["elapsed_seconds"] = time.monotonic() - started
            provenance["timings"] = {
                "model_seconds": model_seconds,
                "prepare_seconds": prepare_seconds,
                "prediction_seconds": prediction_seconds,
                "write_seconds": time.monotonic() - artifact_started,
            }
            return provenance
        except BaseException:
            self.release()
            raise
        finally:
            np.random.set_state(generator)  # noqa: NPY002

    def _stored_use(self, stored, history, normalized):
        """Whether a stored result can rebuild this session ("restore") or only check a replay ("compare"), and why not restore."""
        path = stored["mask_path"]
        if not path.is_file() or _sha256(_identity(path)) != stored["mask_sha256"]:
            return None, "The stored mask does not match its recorded hash"
        if any(batch["legacy"] for batch in history[: stored["batches"]]):
            return "compare", "Pointwise steps from before per-step results always replay"
        current = {
            **self._model_provenance,
            "batch_adapter_sha256": _sha256(_identity(Path(__file__).with_name("interactive_batch.py"))),
            "prompt_rasterizer_sha256": _sha256(_identity(Path(__file__).with_name("interactive_prompts.py"))),
            # The stored result's own steps, and the encoder as its run recorded it, by its pinned hashes.
            **_text_identity(normalized[: history[stored["batches"] - 1]["end"]], bool(stored["engine"].get("text_encoder_sha256"))),
        }
        if any(current.get(key) != stored["engine"].get(key) for key in RESULT_IDENTITY):
            return "compare", "Another model, card, build or adapter version made the stored result"
        return "restore", None

    def _describe(self, prompt, marks, image, affine, progress, cancelled):
        """Apply one description: VoxTell's mask joins (Include) or leaves (Exclude) the working mask.

        The result enters nnInteractive as a new initial mask, as a restore does, with no forward
        pass. That reset drops every prompt channel, so `marks`, every mark applied before it, are
        registered again in order, as Refine whole mask does; later steps refine from there, and a
        restore after this step rebuilds the same state.
        """
        from . import voxtell_engine
        from .interactive_batch import keep_marks

        if self._voxtell is None:
            self._voxtell = voxtell_engine.VoxTell()
        found, stats = self._voxtell.find(image, affine, prompt["text"], prompt["include"], progress, cancelled, self._device)
        self._cancel(cancelled)
        if found.shape != self._target.shape or found.dtype != bool:
            raise RuntimeError("VoxTell returned a mask off the reference CT grid")
        combined, changed, box = _described(self._target, found, prompt["include"])
        self._session.add_initial_seg_interaction(combined, run_prediction=False)
        if any(not np.array_equal(self._target[offset : offset + 16], combined[offset : offset + 16]) for offset in range(0, combined.shape[0], 16)):
            raise RuntimeError("nnInteractive changed the described mask when it took it")
        keep_marks(self._session, marks, cancelled)
        return {**stats, "changed_voxels": changed}, box

    def find(self, ct_path: Path, phrase: str, output_path: Path, progress, cancelled) -> dict:
        """Write VoxTell's mask for one phrase, apart from any correction this engine holds.

        An empty mask is a valid answer. nnInteractive's model is not needed and not loaded, and a warm
        correction keeps its state, because VoxTell only takes the card for its own pass.
        """
        from . import voxtell_engine

        self._cancel(cancelled)
        image, affine = _image(Path(ct_path))
        device = self._device or _device_info(configured_device())
        if self._voxtell is None:
            self._voxtell = voxtell_engine.VoxTell()
        with _kernel_settings():
            found, stats = self._voxtell.find(image, affine, phrase, True, progress, cancelled, device)
        self._cancel(cancelled)
        if found.shape != tuple(image.shape) or found.dtype != bool:
            raise RuntimeError("VoxTell returned a mask off the reference CT grid")
        _save_mask(found, image, Path(output_path))
        encoder = stats["embedding"] == "encoder"
        return {
            **voxtell_engine.provenance(encoder),
            **voxtell_engine.identity(encoder),
            "found_voxels": stats["found_voxels"],
            "patches": stats["patches"],
            "seconds": round(stats["seconds"], 3),
            "device": device["selected_device"],
            "gpu_name": device.get("gpu_name"),
            "torch_version": device["torch"],
            "cuda_version": device.get("cuda"),
        }

    def _changed_since(self, stored, image, affine):
        """Voxels of the target that differ from a stored result, in bounded slabs; None if it is gone."""
        try:
            expected, _, _ = _binary(stored["mask_path"], image, affine)
        except (OSError, ValueError):
            # A notice, not the run: a stored file removed since it was checked skips the comparison.
            return None
        return sum(int(np.count_nonzero(self._target[offset : offset + 16] != expected[offset : offset + 16])) for offset in range(0, image.shape[0], 16))

    def release(self):
        """Free warm CT/model state before TotalSegmentator needs the GPU."""
        session, device, voxtell = self._session, self._device, self._voxtell
        self._session = self._voxtell = None
        self._model_identity = self._model_provenance = self._device = None
        self._ct_identity = self._state_key = None
        self._image = self._affine = self._baseline = self._target = None
        self._applied = []
        self._applied_batches = []
        self._used_encoder = False
        self._owner_thread = None
        if session is not None:
            # A vendor session may fail before creating its optional executor.
            # Cleanup must also work for that partially initialized state.
            executor = getattr(session, "executor", None)
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)
            del session
            gc.collect()
        if voxtell is not None:
            del voxtell
            gc.collect()
        torch = sys.modules.get("torch")
        if device is not None and "gpu_index" in device and torch is not None:
            try:
                with torch.cuda.device(device["gpu_index"]):
                    torch.cuda.empty_cache()
            except RuntimeError:
                # Cleanup cannot hide the original GPU/cancellation failure.
                pass
