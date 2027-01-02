"""Persistent import, processing and revision orchestration shared by HTTP and CLI."""

import hashlib
import fcntl
import json
import logging
import os
from pathlib import Path
import re
import shutil
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager

from . import __version__, identity, inference_paths
from .accounts import Accounts
from .activity import Activity
from .config import Settings
from .fileio import atomic_json, code_fingerprint, extract_zip
from .errors import Conflict
from .janitor import Janitor, empty_rebuildable, generation_locks, maintenance_lock, remove_tree
from .orthanc_models import series_source
from .store import DIRECT_KINDS, EXPORT_KINDS, LANES, OUTBOUND_KINDS, PRIVATE_STRUCTURE_KEYS, Store, identifier, job_lane, now

log = logging.getLogger(__name__)

_LOADING = "Images are still loading. Try again in a minute."


class Service:
    def __init__(self, settings=None):
        self.settings = settings or Settings.from_env()
        self.store = Store(self.settings.data_dir)
        self.accounts = Accounts(self.store)
        self.activity = Activity()
        self.janitor = Janitor(self)
        self.janitor_thread = None
        # The janitor holds this while it sweeps the shared caches, so no job can start under it.
        self.claiming = threading.Lock()
        # Set when a purge finishes. Only the GPU lane may stop the warm engine, so it does when idle.
        self.release_engine = threading.Event()
        self.stop_event = threading.Event()
        self.threads = {}
        self.worker_lock = None
        self.interactive_runtime = None
        self._reviews = None
        self._orthanc = None
        self._orthanc_exports = None
        self._orthanc_view_exports = None
        self._osirix_roi_exports = None
        self._view_file_exports = None
        self._archive_imports = None
        self._archive_seg_exports = None
        self._archive_view_exports = None
        self._direct_seg_exports = None
        self._direct_view_exports = None
        self._report_exports = {}
        self._print_exports = None
        self._lane_guard = threading.Lock()
        self._running_lanes = 0
        self._preparation_slots = None

    @property
    def thread(self):
        """The GPU lane's thread; health checks also report the CPU lane."""
        return self.threads.get("gpu")

    @property
    def reviews(self):
        if self._reviews is None:
            from .review import ReviewManager

            self._reviews = ReviewManager(self)
        return self._reviews

    @property
    def orthanc(self):
        if self._orthanc is None:
            from .orthanc_imports import OrthancImports

            self._orthanc = OrthancImports(self)
        return self._orthanc

    @property
    def orthanc_exports(self):
        if self._orthanc_exports is None:
            from .orthanc_exports import OrthancExports

            self._orthanc_exports = OrthancExports(self)
        return self._orthanc_exports

    @property
    def orthanc_view_exports(self):
        if self._orthanc_view_exports is None:
            from .orthanc_view_exports import OrthancViewExports

            self._orthanc_view_exports = OrthancViewExports(self)
        return self._orthanc_view_exports

    @property
    def osirix_roi_exports(self):
        if self._osirix_roi_exports is None:
            from .osirix_roi_exports import OsirixRoiExports

            self._osirix_roi_exports = OsirixRoiExports(self)
        return self._osirix_roi_exports

    @property
    def view_file_exports(self):
        if self._view_file_exports is None:
            from .dicom_view_files import ViewFileExports

            self._view_file_exports = ViewFileExports(self)
        return self._view_file_exports

    @property
    def archive_imports(self):
        """Imports from the DICOMweb archive, which exists only when SCAN3D_DICOMWEB_URL is set."""
        if self._archive_imports is None:
            from .archive.imports import WebImports

            self._archive_imports = WebImports(self)
        return self._archive_imports

    def _importer(self, kind):
        return {"orthanc_import": self.orthanc, "archive_import": self.archive_imports}.get(kind)

    @property
    def archive_seg_exports(self):
        if self._archive_seg_exports is None:
            from .archive.exports import ArchiveSegExports

            self._archive_seg_exports = ArchiveSegExports(self)
        return self._archive_seg_exports

    @property
    def archive_view_exports(self):
        if self._archive_view_exports is None:
            from .archive.exports import ArchiveViewExports

            self._archive_view_exports = ArchiveViewExports(self)
        return self._archive_view_exports

    @property
    def direct_seg_exports(self):
        if self._direct_seg_exports is None:
            from .archive.sends import DirectSegExports

            self._direct_seg_exports = DirectSegExports(self)
        return self._direct_seg_exports

    @property
    def direct_view_exports(self):
        if self._direct_view_exports is None:
            from .archive.sends import DirectViewExports

            self._direct_view_exports = DirectViewExports(self)
        return self._direct_view_exports

    def _report_exporter(self, name):
        if name not in self._report_exports:
            from . import report_exports

            self._report_exports[name] = getattr(report_exports, name)(self)
        return self._report_exports[name]

    @property
    def orthanc_report_exports(self):
        return self._report_exporter("OrthancReportExports")

    @property
    def report_file_exports(self):
        return self._report_exporter("ReportFileExports")

    @property
    def archive_report_exports(self):
        return self._report_exporter("ArchiveReportExports")

    @property
    def direct_report_exports(self):
        return self._report_exporter("DirectReportExports")

    @property
    def print_exports(self):
        if self._print_exports is None:
            from .print_exports import PrintExports

            self._print_exports = PrintExports(self)
        return self._print_exports

    def import_kind(self, case_id):
        """Where a case's images came from: "orthanc", "dicomweb", or None for a folder or ZIP."""
        return (self.store.get("cases", case_id).get("import_source") or {}).get("kind")

    def from_archive(self, case_id):
        """Whether a case came from the DICOMweb archive, so its exports are stored there rather than in Orthanc."""
        return self.import_kind(case_id) == "dicomweb"

    def _exporter(self, kind):
        return {
            "orthanc_export": self.orthanc_exports,
            "orthanc_view_export": self.orthanc_view_exports,
            "orthanc_roi_export": self.osirix_roi_exports,
            "view_file_export": self.view_file_exports,
            "archive_seg_export": self.archive_seg_exports,
            "archive_view_export": self.archive_view_exports,
            "direct_seg_export": self.direct_seg_exports,
            "direct_view_export": self.direct_view_exports,
            "orthanc_report_export": self.orthanc_report_exports,
            "report_file_export": self.report_file_exports,
            "archive_report_export": self.archive_report_exports,
            "direct_report_export": self.direct_report_exports,
            "print_file_export": self.print_exports,
        }[kind]

    def _interactive(self):
        if self.interactive_runtime is None:
            # The warm engine runs in a supervised child process that the
            # first prediction starts; this process never imports torch.
            from .interactive_worker import InteractiveWorker

            self.interactive_runtime = InteractiveWorker()
        return self.interactive_runtime

    def _release_interactive(self):
        runtime, self.interactive_runtime = self.interactive_runtime, None
        if runtime is not None:
            runtime.release()

    def start(self, lanes=LANES, janitor=False):
        """Run one thread per lane while this process holds the data-dir lock.

        The GPU lane runs TotalSegmentator and nnInteractive one job at a time;
        the CPU lane runs work that never touches the GPU. A CLI command starts
        only the lane its job needs, so it never begins unrelated work there.
        Only the API server runs the janitor, which finishes each purge.
        """
        if any(thread.is_alive() for thread in (*self.threads.values(), self.janitor_thread) if thread):
            return
        lock = (self.settings.data_dir / "worker.lock").open("a")
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            return
        self.worker_lock = lock
        self.store.recover()
        self.orthanc.recover()
        self.archive_imports.recover()
        self.orthanc_exports.recover()
        self.orthanc_view_exports.recover()
        self.osirix_roi_exports.recover()
        self.view_file_exports.recover()
        self.archive_seg_exports.recover()
        self.archive_view_exports.recover()
        self.direct_seg_exports.recover()
        self.direct_view_exports.recover()
        self.orthanc_report_exports.recover()
        self.report_file_exports.recover()
        self.archive_report_exports.recover()
        self.direct_report_exports.recover()
        self.print_exports.recover()
        # Only a lane writes here, and none runs yet, so what is left came from a hard stop. It names no case.
        for leftover in (self.settings.data_dir / "orthanc-staging").glob("transfer-*"):
            try:
                remove_tree(leftover)
            except OSError as exc:
                # One a `sudo` run left must not stop the service starting.
                log.warning("Could not remove the Orthanc staging leftover %s (%s)", leftover.name, exc.strerror)
        # A report run's scratch (reports._measure) that a hard stop left; for the same reason no run owns it.
        for leftover in (self.settings.data_dir / "cases").glob("*/reports/*/work-*"):
            shutil.rmtree(leftover, ignore_errors=True)
        self.stop_event.clear()
        self._running_lanes = len(lanes) + janitor
        self.threads = {lane: threading.Thread(target=self._loop, args=(lane,), daemon=True, name=f"scan3d-{lane}-worker") for lane in lanes}
        for thread in self.threads.values():
            thread.start()
        if janitor:
            # Kept apart from `threads`, which health reports as lanes.
            self.janitor_thread = threading.Thread(target=self.janitor.run, daemon=True, name="scan3d-janitor")
            self.janitor_thread.start()

    def stop(self):
        self.stop_event.set()
        self.janitor.wake.set()
        # Running jobs observe the stop as a cancellation; one deadline bounds
        # the whole shutdown rather than each lane in turn.
        deadline = time.monotonic() + 15
        for thread in (*self.threads.values(), self.janitor_thread):
            if thread:
                thread.join(timeout=max(0, deadline - time.monotonic()))

    def _loop(self, lane):
        try:
            while not self.stop_event.is_set():
                try:
                    job = self._claim(lane)
                    if job:
                        self.execute(job)
                    elif lane == "gpu" and self.release_engine.is_set():
                        # A deleted case's images may sit in the warm engine.
                        self.release_engine.clear()
                        self._release_interactive()
                    else:
                        self.stop_event.wait(0.25)
                except Exception:
                    log.exception("%s worker iteration failed", lane.upper())
                    self.stop_event.wait(1)
        finally:
            if lane == "gpu":
                try:
                    self._release_interactive()
                except Exception:
                    log.exception("Could not release the interactive inference runtime")
            self._lane_finished()

    def _lane_finished(self):
        with self._lane_guard:
            self._running_lanes -= 1
            last = not self._running_lanes
        # Hold the lock until every lane and the janitor have finished, so no other process can
        # start workers or a janitor, or recover a job, while one still runs here.
        if last and self.worker_lock:
            self.worker_lock.close()
            self.worker_lock = None

    def _claim(self, lane):
        with self.claiming:
            return self.store.claim(lane)

    @contextmanager
    def idle(self, own=0):
        """Every guard the shared caches need, held while the body runs. Yields None, or why not.

        Claims happen only in the process holding `worker.lock`, and stop while this holds `claiming`. Then no
        job runs, no request is in flight or admitted, and no API process writes a review volume.
        """
        if self.worker_lock is None:
            # The server takes the lock once, at start (`scan3d/api.py`), so waiting would not help.
            yield "Another 3DScan command was running when 3DScan started. Restart 3DScan, then try again."
            return
        with self.claiming:
            if self.store.running_job():
                yield "Jobs are running. Try again when they finish."
                return
            with self.activity.quiet(own) as quiet, generation_locks(self.settings.data_dir) as generating:
                yield None if quiet and generating else _LOADING

    def new_case(self, label=None):
        record = dict(
            id=identifier(),
            label=label or "New imaging case",
            created_at=now(),
            status="importing",
            active_revision_id=None,
            selected_series_uid=None,
            phase=None,
            series=[],
            references={},
        )
        # Counted from before its row exists, so nothing can purge the case under the request still filling it.
        self.activity.hold(record["id"])
        return self.store.create_case(record)

    def finish_import(self, case, source):
        from .dicom import index_dicom

        series = index_dicom(source)
        if not series:
            raise ValueError("No supported DICOM image series found")
        case.update(series=series, source_dir=str(source), status="imported")
        return self.store.save("cases", case)

    def import_local(self, path, label=None):
        path = self.settings.import_path(path)
        data_dir = self.settings.data_dir.resolve()
        # From inside it, an import would copy another case's scans into a new case.
        if path == data_dir or data_dir in path.parents or path in data_dir.parents:
            raise ValueError("Select a scan outside the application's data directory")
        case = self.new_case(label)
        destination = self.store.case_dir(case["id"]) / "dicom"
        try:
            if path.is_dir():
                # Copy input files so subsequent external moves or edits cannot change a case.
                total = 0
                for file in path.rglob("*"):
                    if file.is_symlink():
                        raise ValueError("Local imports cannot contain symlinks")
                    if not file.is_file():
                        continue
                    total += file.stat().st_size
                    if total > self.settings.upload_limit:
                        raise ValueError("Import exceeds size limit")
                    output = destination / file.relative_to(path)
                    output.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(file, output)
            elif zipfile.is_zipfile(path):
                destination.mkdir(parents=True, exist_ok=True)
                extract_zip(path, destination, self.settings.upload_limit)
            else:
                raise ValueError("Select a DICOM directory or ZIP archive")
            return self.finish_import(case, destination)
        except Exception as exc:
            case.update(status="import_failed", error=str(exc))
            self.store.save("cases", case)
            raise

    def process(self, case_id, series_uid, profile, phase, *, cardiac_phase=None, rr_percent=None, expected_active_revision_id=None):
        """Prepare a reference image for viewing, without running segmentation.

        `expected_active_revision_id` is the active revision the page showed, so a page behind someone
        else's save cannot replace it with a bare image. Older pages and the command line send none.
        """
        from .acquisition import acquisition_labels

        case = self.store.get("cases", case_id)
        selected = next((s for s in case["series"] if s["uid"] == series_uid), None)
        if not selected:
            raise ValueError("Select a series belonging to this case")
        if selected.get("supported") is False:
            raise ValueError(selected.get("unsupported_reason") or "This series is unavailable for volume preparation")
        if reason := self.settings.modality_unavailable(selected.get("modality", "CT")):
            raise ValueError(reason)
        if selected.get("modality", "CT") != "CT" and (cardiac_phase is not None or rr_percent is not None):
            raise ValueError("Cardiac CT timing does not apply to a static MR volume")
        acquisition = acquisition_labels(series_uid, profile, phase, cardiac_phase=cardiac_phase, rr_percent=rr_percent)
        # Beside the payload, which becomes the new revision's acquisition.
        fields = {} if expected_active_revision_id is None else {"expected_active_revision_id": expected_active_revision_id}
        return self.store.enqueue(case_id, "process", acquisition, **fields)

    def segment_case(
        self,
        case_id,
        revision_id,
        task=None,
        robust_crop=False,
        body_seg=False,
        remove_small_blobs=False,
        high_order_resampling=False,
        inference_path=None,
        *,
        tasks=None,
        report=None,
    ):
        """Queue a segmentation of one task, or of `tasks` in order. With `report`, that report is queued
        on the revision it saves (`reports.segment`)."""
        from .segmentation_options import default_task, normalize_options

        parent = self.store.revision(case_id, revision_id)
        if self.store.get("cases", case_id).get("active_revision_id") != revision_id:
            raise ValueError("The active revision changed; start segmentation from the current image")
        acquisition = parent.get("acquisition") or {}
        profile = acquisition.get("profile", "chest_abdomen")
        reference = self.store.resolve_reference(parent)
        if "segmentation" not in reference["capabilities"]:
            raise ValueError("This source image does not support segmentation")
        if reason := self.settings.modality_unavailable(reference["modality"]):
            raise ValueError(reason)
        options = normalize_options(
            profile,
            dict(
                tasks=list(tasks or [task or default_task(reference["modality"])]),
                robust_crop=robust_crop,
                body_seg=body_seg,
                remove_small_blobs=remove_small_blobs,
                high_order_resampling=high_order_resampling,
            ),
            modality=reference["modality"],
        )
        # Top-level and public, so the card is still named once a failure overwrites the stage.
        fields = {} if inference_path is None else {"inference_path": inference_paths.binding(inference_path)}
        payload = dict(revision_id=revision_id, options=options, reference_image_id=reference["id"], **({"report": report} if report else {}))
        return self.store.enqueue(case_id, "segment", payload, **fields)

    def include_all_outputs(self, case_id):
        """Restore saved model outputs omitted by the former anatomy filter."""
        case = self.store.get("cases", case_id)
        if not case.get("active_revision_id"):
            raise ValueError("The case has no completed segmentation")
        return self.store.enqueue(case_id, "include_all", {"revision_id": case["active_revision_id"]})

    def cancelled(self, job):
        return self.stop_event.is_set() or self.store.get("jobs", job["id"]).get("cancel_requested", False)

    def check_cancel(self, job):
        if self.cancelled(job):
            raise InterruptedError("Processing cancelled")

    def cancel_job(self, job_id):
        job = self.store.get("jobs", job_id)
        if importer := self._importer(job["kind"]):
            return importer.cancel(job_id)
        if job["kind"] in EXPORT_KINDS:
            # The generic path below would report a remote delivery as cancelled
            # while it may still run, and each kind words that in its own way.
            return self._exporter(job["kind"]).cancel(job_id)
        if job["status"] in ("queued", "running"):
            changes = dict(cancel_requested=True)
            if job["status"] == "queued":
                changes.update(status="cancelled", stage="Cancelled")
            job = self.store.update_job(job_id, **changes)
        return job

    def trash_case(self, case_id):
        """Hide the case first, so this is never refused, then stop its work. Cancelled jobs stay cancelled."""
        self.store.trash_case(case_id, identity.actor_id())
        stopped = continuing = 0
        for job in self.store.list("jobs", case_id):
            if job["status"] not in ("queued", "running"):
                continue
            try:
                result = self.cancel_job(job["id"])
            except Exception:
                # The Trash transaction has already flagged this job, so a failed cancel only skips the tidy-up.
                log.exception("Could not stop job %s", job["id"])
                continue
            # A send Orthanc has started finishes, and a queued one with a live receipt may too. So
            # does a direct send that has begun.
            state = (result.get("payload") or {}).get("delivery_state")
            sending = (job["kind"] in OUTBOUND_KINDS and (result["status"] == "failed" or state)) or (
                job["kind"] in DIRECT_KINDS and result["status"] == "running" and state == "starting"
            )
            continuing += bool(sending)
            stopped += not sending
        return {"id": case_id, "jobs_stopped": stopped, "sends_continuing": continuing}

    def check_purge(self, case_id):
        self.store.check_purge(case_id, lambda: self.activity.busy(case_id))

    def purge_case(self, case_id):
        """Step 1 of Delete forever. The janitor removes the files once this has committed."""
        self.store.purge_case(case_id, identity.actor_id(), lambda: self.activity.busy(case_id))
        self.janitor.wake.set()
        return {"id": case_id}

    def clear_caches(self):
        """Empty the rebuildable caches for an admin, refused with a reason while anything could be using them."""
        with maintenance_lock(self.settings.data_dir, exclusive=True) as held:
            if not held:
                raise Conflict("A backup, a deletion or another 3DScan command is running. Try again when it finishes.")
            # This request is itself in flight.
            with self.idle(own=1) as refusal:
                if refusal:
                    raise Conflict(refusal)
                try:
                    freed = empty_rebuildable(self.settings.data_dir)
                except OSError as exc:
                    # Such as a file a `sudo` run wrote. Only its name, a key or a cache folder's, never a label.
                    name = Path(exc.filename).name if exc.filename else "a file"
                    raise Conflict(f"3DScan cannot remove {name} in its caches. Check its owner and permissions, then try again.") from None
        self.accounts.audit("cache.clear", identity.actor_id(), detail={"bytes": freed})
        return freed

    def stage(self, job, name):
        self.check_cancel(job)
        self.store.update_job(job["id"], stage=name)

    @property
    def surface_cache(self):
        return self.settings.data_dir / "surface-cache"

    def ct_revision(self, case_id, revision_id):
        # A candidate is a read-only CT context, never an accepted revision or
        # a new CT volume. Its immutable generation authorizes the mask paths.
        if revision_id.startswith("review-"):
            return self.reviews.candidate_revision(case_id, revision_id)
        if revision_id.startswith("lesion-"):
            from .lesion_search import candidate_revision

            return candidate_revision(self, case_id, revision_id)
        if revision_id.startswith("finding-"):
            from .disease_findings import finding_revision

            return finding_revision(self, case_id, revision_id)
        return self.store.revision(case_id, revision_id)

    def _analyze(self, ct, structure, geometry, on_decoded=None):
        """Reuse exact measurements only for identical mask bytes and CT grids."""
        from . import imaging, surfaces

        identity = {
            "mask": surfaces.hash_file(Path(structure["mask_file"])),
            "geometry": geometry,
            "implementation": hashlib.sha256(Path(imaging.__file__).read_bytes()).hexdigest(),
        }
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        path = self.settings.data_dir / "analysis-cache" / key[:2] / f"{key}.json"
        required = {"volume_ml", "voxel_count", "centroid_ras", "bounds_ras", "qc"}
        try:
            record = json.loads(path.read_text())
            analysis = record["analysis"]
            digest = hashlib.sha256(json.dumps(analysis, sort_keys=True, allow_nan=False).encode()).hexdigest()
            if isinstance(analysis, dict) and record["key"] == key and record["sha256"] == digest and required <= analysis.keys():
                return analysis, True
        except (OSError, ValueError, KeyError, TypeError):
            pass
        reference, affine = imaging._image(ct)
        decoded = imaging._binary(Path(structure["mask_file"]), reference, affine)
        analysis = imaging.analyze_mask(ct, Path(structure["mask_file"]), decoded_mask=decoded)
        atomic_json(
            path, {"key": key, "analysis": analysis, "sha256": hashlib.sha256(json.dumps(analysis, sort_keys=True, allow_nan=False).encode()).hexdigest()}
        )
        if on_decoded:
            on_decoded(decoded)
        return analysis, False

    @staticmethod
    def _requested_workers():
        requested = int(os.environ.get("SCAN3D_POSTPROCESS_WORKERS", "4"))
        if requested < 1:
            raise ValueError("SCAN3D_POSTPROCESS_WORKERS must be positive")
        return min(requested, os.cpu_count() or 1)

    def _preparation_budget(self):
        """Both lanes, and API demo builds, can prepare revisions at once.

        Their mask workers share one service-wide budget, so concurrent jobs
        never hold more dense-mask workspaces or native CPU threads together
        than one job could before.
        """
        with self._lane_guard:
            if self._preparation_slots is None:
                self._preparation_slots = threading.BoundedSemaphore(self._requested_workers())
            return self._preparation_slots

    @staticmethod
    def _preparation_workers(geometry):
        requested = Service._requested_workers()
        available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
                    break
        except OSError:
            pass
        # Full masks, decompression/copies and foreground/QC workspaces coexist.
        # Reserve most RAM for the CT cache, API, browser and inference process.
        voxels = 1
        for extent in geometry["shape"]:
            voxels *= extent
        memory_limit = max(1, available // max(1, voxels * 12 * 4))
        return max(1, min(requested, memory_limit))

    def execute(self, job):
        try:
            if importer := self._importer(job["kind"]):
                importer.run(job)
                return
            elif job["kind"] in EXPORT_KINDS:
                self._exporter(job["kind"]).run(job)
                return
            elif job["kind"] == "process":
                revision = self._process(job)
            elif job["kind"] == "segment":
                # Stop the warm review worker, returning its VRAM, only when
                # TotalSegmentator inference is requested.
                self._release_interactive()
                revision = self._segment(job)
            elif job["kind"] == "review_predict":
                # The lane decision also decides runtime use: CPU work gets none.
                self.reviews.run_predict(job, self._interactive() if job_lane(job) == "gpu" else None)
                return
            elif job["kind"] == "review_accept":
                revision = self.reviews.run_accept(job)
            elif job["kind"] == "coronary_analysis":
                from .coronary import run as run_coronary

                # A research result beside the revision, never a new one, so it completes its own job.
                run_coronary(self, job)
                return
            elif job["kind"] == "report":
                from .reports import run as run_report

                # As coronary analysis: a research result beside the revision.
                run_report(self, job)
                return
            elif job["kind"] == "lesion_search":
                from .lesion_search import run as run_lesion_search

                # As the two above. It releases the review worker itself, and only for a model it has to run.
                run_lesion_search(self, job)
                return
            elif job["kind"] == "disease_findings":
                from .disease_findings import run as run_disease_findings

                # As the three above.
                run_disease_findings(self, job)
                return
            elif job["kind"] == "refine":
                revision = self._refine(job)
            elif job["kind"] == "grow_branch":
                revision = self._grow_branch(job)
            elif job["kind"] == "correction":
                revision = self._correct(job)
            elif job["kind"] == "dicom_seg_import":
                from .dicom_seg_jobs import run_import

                revision = run_import(self, job)
            elif job["kind"] == "include_all":
                revision = self._include_all(job)
            else:
                raise ValueError("Unknown job kind")
            self.check_cancel(job)
            # A refine or correction is built on the revision its page showed, and must not replace one someone saved meanwhile.
            # So is a prepare from a page that named one; only a prepare job carries it, beside its payload.
            expected = (
                job["payload"]["revision_id"]
                if job["kind"] in ("segment", "include_all", "review_accept", "dicom_seg_import", "refine", "grow_branch", "correction")
                else job.get("expected_active_revision_id")
            )
            review_guard = {key: job["payload"][key] for key in ("session_id", "generation")} if job["kind"] == "review_accept" else None
            self.store.commit_revision(revision, job, expected_active_revision_id=expected, review_guard=review_guard)
            if job["kind"] == "segment" and job["payload"].get("report"):
                self._queue_report(job, revision)
        except InterruptedError as exc:
            self.store.update_job(job["id"], status="cancelled", stage="Cancelled", error=str(exc))
            if job["kind"].startswith("review_"):
                self.reviews.get(job["case_id"], job["payload"]["session_id"])
        except Exception as exc:
            log.exception("Job %s failed", job["id"])
            # A named path's interpreter and environment stay in the journal, out of public text.
            error = inference_paths.public_error(exc) if job.get("inference_path") else str(exc)
            self.store.update_job(job["id"], status="failed", stage="Failed", error=error)
            if job["kind"].startswith("review_"):
                self.reviews.get(job["case_id"], job["payload"]["session_id"])

    def _queue_report(self, job, revision):
        """The report a recipe segmentation was run for, on the revision it saved. A report that cannot
        start there, say a required structure was not found, leaves the segmentation done: the report's
        status says why."""
        from .reports import start

        try:
            start(self, job["case_id"], revision["id"], job["payload"]["report"], requested_by=job.get("requested_by"))
        except ValueError as exc:
            log.info("Report %s not queued after job %s: %s", job["payload"]["report"], job["id"], exc)
        except Exception:
            log.exception("Report %s not queued after job %s", job["payload"]["report"], job["id"])

    def _process(self, job):
        from . import dicom

        case = self.store.get("cases", job["case_id"])
        series = next(s for s in case["series"] if s["uid"] == job["payload"]["series_uid"])
        if series.get("supported") is False:
            raise ValueError(series.get("unsupported_reason") or "This series is unavailable for volume preparation")
        if reason := self.settings.modality_unavailable(series.get("modality", "CT")):
            raise ValueError(reason)
        case_dir = self.store.case_dir(case["id"])
        self.stage(job, "Checking and converting selected DICOM series")
        digest = hashlib.sha256()
        for name in sorted(series["files"]):
            with Path(name).open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(chunk)
        conversion = case_dir / "converted" / digest.hexdigest()
        ct = conversion / "reference.nii.gz"
        if not ct.is_file():
            conversion.mkdir(parents=True, exist_ok=True)
            ct = dicom.convert_series(series["files"], conversion)
        self.check_cancel(job)
        modality = series.get("modality", "CT")
        self.stage(job, f"Preparing {modality} for viewing; segmentation has not been requested")
        image_source = {key: series[key] for key in ("study_uid", "frame_of_reference_uid", "sop_class_uids") if key in series}
        archive = series_source(case, series["uid"])["import_source"]
        if archive and archive.get("series_uid") == series["uid"]:
            image_source.update(
                source_archive_key=archive["source_key"], source_content_sha256=archive["content_digest"], source_manifest_sha256=archive["manifest_sha256"]
            )
        return self.build_ct_revision(
            case["id"],
            ct,
            acquisition=job["payload"],
            image_source=image_source,
            modality=modality,
            presentation_metadata=series,
            frame_selector=series.get("frame_selector"),
        )

    def _reference_for_build(
        self, case_id, image_file, geometry, *, parent=None, acquisition=None, image_source=None, frame_selector=None, modality=None, presentation_metadata=None
    ):
        from .image_assets import create_image_asset, assert_reference_image

        if parent:
            previous = self.store.revision(case_id, parent)
            asset = self.store.resolve_reference(previous)
            if modality is not None and modality != asset["modality"]:
                raise ValueError("A derived revision must keep its reference image modality")
            assert_reference_image(asset, image_file, geometry)
            series_uid = (acquisition or {}).get("series_uid")
            if series_uid is not None and series_uid != asset["source"].get("series_uid"):
                raise ValueError("A derived revision must keep its reference image series")
            if frame_selector is not None and frame_selector != asset["frame_selector"]:
                raise ValueError("A derived revision must keep its reference image frame")
            if image_source is not None:
                requested = create_image_asset(
                    case_id,
                    image_file,
                    acquisition=acquisition,
                    source=image_source,
                    frame_selector=asset["frame_selector"],
                    modality=asset["modality"],
                    presentation_metadata=presentation_metadata,
                )
                if requested["source"] != asset["source"]:
                    raise ValueError("A derived revision must keep its reference image source")
        else:
            asset = create_image_asset(
                case_id,
                image_file,
                acquisition=acquisition,
                source=image_source,
                frame_selector=frame_selector,
                modality=modality or "CT",
                presentation_metadata=presentation_metadata,
            )
            try:
                existing = self.store.get("image_assets", asset["id"])
            except KeyError:
                pass
            else:
                if existing["case_id"] != case_id:
                    raise ValueError("Reference image belongs to another case")
                # Immutable presentation metadata belongs to the source asset;
                # evolving adapter defaults apply only to newly seen images.
                asset = assert_reference_image(existing, image_file, geometry)
        return self.store.register_image_asset(asset)

    def build_ct_revision(self, case_id, ct, acquisition=None, *, image_source=None, frame_selector=None, modality="CT", presentation_metadata=None):
        """A scalar image revision; the method name remains a CT compatibility alias."""
        from . import imaging

        geometry = imaging.geometry(ct)
        asset = self._reference_for_build(
            case_id,
            ct,
            geometry,
            acquisition=acquisition,
            image_source=image_source,
            frame_selector=frame_selector,
            modality=modality,
            presentation_metadata=presentation_metadata,
        )
        from .image_assets import public_image_asset

        revision_id = identifier()
        directory = self.store.case_dir(case_id) / "revisions" / revision_id
        directory.mkdir(parents=True, exist_ok=True)
        result = dict(
            id=revision_id,
            case_id=case_id,
            parent_id=None,
            kind="ct" if asset["modality"] == "CT" else "image",
            created_at=now(),
            review_status="unreviewed",
            source="dicom",
            operation=None,
            geometry=geometry,
            structures=[],
            qc=[],
            directory=str(directory),
            ct_file=str(ct),
            acquisition=acquisition,
            reference_image_id=asset["id"],
            image_asset=public_image_asset(asset),
            synthetic=bool(self.store.get("cases", case_id).get("synthetic")),
            model_url=None,
            model_manifest_url=None,
            surface_assets=[],
            mesh_statistics={},
            pipeline_version=__version__,
            pipeline_code_sha256=code_fingerprint(),
            inference_manifest=None,
        )
        atomic_json(directory / "revision.json", result)
        return result

    def _inference(self, job, ct, profile, options, modality, *, allow_empty=False, before_run=None):
        """A segmentation run's masks and manifest, and whether an earlier run of this case gave them.

        With `allow_empty`, a run that marked nothing is kept and reused as an answer. Without it, one
        is run again, and refused as before. `before_run` is called only when a model has to run.
        """
        from . import candidate_scores, saved_runs, segmentation

        case_dir = self.store.case_dir(job["case_id"])
        self.stage(job, "Checking selected task, settings and reusable model outputs")
        source_options = {"modality": modality} if modality != "CT" else {}
        # Before the lookup, because a hit never reaches the device check. The default path passes
        # no keyword, so what it fingerprints and runs is what it always was.
        if inference_path := inference_paths.require(job.get("inference_path")):
            source_options["inference_path"] = inference_path
        fingerprint = segmentation.model_fingerprint(profile, options=options, **source_options)
        cache_parameters = {
            "input_sha256": segmentation._digest(ct),
            "profile": profile,
            "options": options,
            "versions": fingerprint["versions"],
            "device": fingerprint["device_request"],
            "wrapper_sha256": fingerprint["wrapper_sha256"],
            "pipeline_version": __version__,
            # Only for a model that scores its pieces. Every other key stays what it was, so its saved runs are still found.
            **candidate_scores.identity(options["tasks"]),
        }
        key = hashlib.sha256(json.dumps(cache_parameters, sort_keys=True).encode()).hexdigest()
        inference = case_dir / "inference" / key
        cached = inference / saved_runs.NAME
        run_manifest = {}
        if cached.exists():
            try:
                cache_record = saved_runs.read(inference)
                structures = cache_record["structures"]
                if (
                    (not structures and not allow_empty)
                    or not saved_runs.belongs(cache_record, inference, cache_parameters["input_sha256"])
                    or not all(saved_runs.unchanged(cache_record, structure) for structure in structures)
                    or not fingerprint["weights_complete"]
                    or cache_record["model_fingerprint"]["digest"] != fingerprint["digest"]
                ):
                    cached.unlink()
                else:
                    run_manifest = cache_record["manifest"]
            except (ValueError, KeyError, TypeError):
                cached.unlink()
            if not cached.exists():
                log.warning("Job %s: a saved run is from another model version or is not what it saved, so the model runs again", job["id"])
        reused = cached.exists()
        if not reused:
            inference.mkdir(parents=True, exist_ok=True)
            if before_run:
                before_run()
            if allow_empty:
                source_options["allow_empty"] = True
            structures = segmentation.segment(
                ct, inference, profile, lambda name: self.stage(job, name), lambda: self.cancelled(job), options=options, **source_options
            )
            self.check_cancel(job)
            run_manifest = json.loads((inference / "inference.json").read_text())
            candidate_scores.attach(structures, inference, run_manifest)
            saved_runs.write(inference, structures, run_manifest)
        return structures, run_manifest, reused

    def _segment(self, job):
        from .segmentation_options import normalize_options, run_source

        parent = self.store.revision(job["case_id"], job["payload"]["revision_id"])
        if self.store.get("cases", job["case_id"]).get("active_revision_id") != parent["id"]:
            raise ValueError("The active revision changed; start segmentation from the current image")
        ct = Path(parent["ct_file"])
        acquisition = parent.get("acquisition") or {}
        profile = acquisition.get("profile", "chest_abdomen")
        reference = self.store.resolve_reference(parent)
        if "segmentation" not in reference["capabilities"]:
            raise ValueError("This source image does not support segmentation")
        if job["payload"].get("reference_image_id", reference["id"]) != reference["id"]:
            raise ValueError("Segmentation job belongs to another reference image")
        options = normalize_options(profile, job["payload"]["options"], modality=reference["modality"])
        structures, run_manifest, reused = self._inference(job, ct, profile, options, reference["modality"])
        self.stage(job, "Checking masks and generating surfaces")
        from .segmentation_merge import REPLACEMENT_POLICY, merge_task_outputs

        spared = []
        if job["payload"].get("report"):
            from .reports import spare

            # A report's segmentation keeps other tasks' segments it does not read; the cache above keeps every output.
            structures, spared = spare(job["payload"]["report"], parent["structures"], structures, options["tasks"])
        merged, replacement = merge_task_outputs(parent["structures"], structures, options["tasks"], reference_image_id=reference["id"])
        operation = {"type": "segment", "input_revision_id": parent["id"], "options": options, **replacement}
        if spared:
            operation["spared"] = spared
        if bound := job.get("inference_path"):
            operation["runtime"] = self._run_record(bound, run_manifest, reused)
        result = self.build_revision(
            job["case_id"],
            ct,
            merged,
            source=run_source(options),
            parent=parent["id"],
            acquisition=acquisition,
            job=job,
            operation=operation,
            inference_manifest=run_manifest,
        )
        result["segmentation_settings"] = options
        result["segmentation_runs"] = [
            *parent.get("segmentation_runs", []),
            {
                "tasks": options["tasks"],
                "options": options,
                "input_revision_id": parent["id"],
                **{key: run_manifest[key] for key in ("run_id", "engine_version", "started_at", "finished_at") if key in run_manifest},
                "model_fingerprint_digest": run_manifest.get("model_fingerprint", {}).get("digest"),
                "replacement_policy": REPLACEMENT_POLICY,
            },
        ]
        atomic_json(Path(result["directory"]) / "revision.json", result)
        return result

    @staticmethod
    def _run_record(bound, manifest, reused):
        """What ran a segment revision, publicly, under nnInteractive's provenance names.

        It sits on the operation because children do not inherit that, and a later revision can
        merge masks from several runs. The manifest stays as the run left it, because
        include-all compares it with the run's own file. On a reused result the values are the
        original run's, which `reused` explains.
        """
        measured = manifest.get("runtime", {})
        return {
            "inference_path": bound["id"],
            "gpu_name": measured.get("gpu_name"),
            "device": measured.get("selected_device"),
            "torch_version": measured.get("torch"),
            "hip_version": measured.get("hip"),
            "cuda_version": measured.get("cuda"),
            "reused": reused,
            "results_moved_to_cpu": any(task.get("results_moved_to_cpu") for task in manifest.get("tasks", [])),
        }

    def build_revision(
        self,
        case_id,
        ct,
        structures,
        source,
        parent=None,
        operation=None,
        directory=None,
        acquisition=None,
        job=None,
        extra_qc=None,
        inference_manifest=None,
        *,
        image_source=None,
        frame_selector=None,
    ):
        from . import imaging, run_warnings, surfaces
        from .image_assets import bind_structures, public_image_asset

        geometry = imaging.geometry(ct)
        asset = self._reference_for_build(
            case_id, ct, geometry, parent=parent, acquisition=acquisition, image_source=image_source, frame_selector=frame_selector
        )
        structures = bind_structures(structures, asset["id"])
        revision_id = identifier()
        directory = directory or self.store.case_dir(case_id) / "revisions" / revision_id
        directory.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        analysis_hits = 0
        measurement_timings = {}
        reviewed_structures = [None] * len(structures)
        prepared_surfaces = [None] * len(structures)
        workers = min(len(structures), self._preparation_workers(geometry))
        if not workers:
            raise ValueError("No anatomical masks were produced")
        if job:
            self.store.update_job(job["id"], measurements=[], progress={"phase": "measurements", "completed": 0, "total": len(structures)})

        def prepare(index, structure):
            if job:
                self.check_cancel(job)
            entry = dict(structure)
            measured = time.perf_counter()
            surface = None
            surface_seconds = 0.0

            def prepare_decoded(decoded):
                nonlocal surface, surface_seconds
                surface_start = time.perf_counter()
                surface = surfaces.prepare_surface(
                    entry, self.surface_cache, decoded_mask=decoded, progress=(lambda _: self.check_cancel(job)) if job else None
                )
                surface_seconds += time.perf_counter() - surface_start

            if "volume_ml" not in entry:
                analysis, hit = self._analyze(ct, entry, geometry, on_decoded=prepare_decoded)
                entry.update(analysis)
            else:
                hit = True
            analysis_seconds = time.perf_counter() - measured - surface_seconds
            if surface is None:
                surface = surfaces.prepare_surface(entry, self.surface_cache, progress=(lambda _: self.check_cancel(job)) if job else None)
            entry.setdefault("qc", [])
            return index, entry, hit, analysis_seconds, surface

        slots = self._preparation_budget()

        def budgeted(index, structure):
            with slots:
                return prepare(index, structure)

        # Limit both concurrent dense-mask workspaces and native CPU work. A
        # decoded mask feeds QC and contour extraction in the same worker.
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="scan3d-mask") as executor:
            futures = [executor.submit(budgeted, index, structure) for index, structure in enumerate(structures)]
            try:
                for completed_count, future in enumerate(as_completed(futures), 1):
                    index, entry, hit, elapsed, surface = future.result()
                    reviewed_structures[index] = entry
                    prepared_surfaces[index] = surface
                    analysis_hits += int(hit)
                    measurement_timings[entry["id"]] = elapsed
                    if job:
                        self.stage(job, f"Checked {completed_count}/{len(structures)} structures ({entry['name']}); preparing display surfaces")
                        measurements = [{k: v for k, v in s.items() if k not in PRIVATE_STRUCTURE_KEYS} for s in reviewed_structures if s]
                        self.store.update_job(
                            job["id"], measurements=measurements, progress={"phase": "measurements", "completed": completed_count, "total": len(structures)}
                        )
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
        measurements_seconds = time.perf_counter() - started
        if job:
            self.stage(job, "Generating display meshes")
        mesh_completed = 0

        def progress(name):
            nonlocal mesh_completed
            if not job:
                return
            self.stage(job, name)
            count = re.search(r"(\d+)/(\d+)", name)
            if count:
                mesh_completed = max(0, int(count[1]) - 1)
            elif name.startswith("Packaging surface:"):
                mesh_completed = len(structures)
            self.store.update_job(
                job["id"],
                progress={"phase": "meshes", "completed": mesh_completed, "total": len(structures), "timings_seconds": {"measurements": measurements_seconds}},
            )

        model_started = time.perf_counter()
        display = surfaces.build_model(reviewed_structures, directory / "model.glb", progress=progress, cache_dir=self.surface_cache)
        # Aggregation reads prepared assets; report extraction/cache work from
        # preparation, rather than counting each structure twice as a cache hit.
        display["cache"] = {key: sum(s["cache"][key] for s in prepared_surfaces) for key in display["cache"]}
        display["timings_seconds"] = {
            key: value + sum(s["timings_seconds"][key] for s in prepared_surfaces) for key, value in display["timings_seconds"].items()
        }
        assets = [{k: a[k] for k in ("id", "key", "triangles")} for a in display.pop("surface_assets", [])]
        timings = {
            "preparation_seconds": measurements_seconds,
            "display_seconds": time.perf_counter() - model_started,
            "total_seconds": time.perf_counter() - started,
            "measurement_cache_hits": analysis_hits,
            "measurement_structures": measurement_timings,
            "preparation_workers": workers,
            "measurement_cpu_seconds": sum(measurement_timings.values()),
            "parallel_stage_times_are_summed_worker_seconds": True,
        }
        result = dict(
            id=revision_id,
            case_id=case_id,
            parent_id=parent,
            kind="segmentation",
            created_at=now(),
            review_status="unreviewed",
            source=source,
            operation=operation,
            geometry=geometry,
            structures=reviewed_structures,
            synthetic=bool(self.store.get("cases", case_id).get("synthetic")),
            directory=str(directory),
            ct_file=str(ct),
            acquisition=acquisition,
            reference_image_id=asset["id"],
            image_asset=public_image_asset(asset),
            model_url=f"/api/cases/{case_id}/revisions/{revision_id}/model.glb",
            model_manifest_url=f"/api/cases/{case_id}/revisions/{revision_id}/model-manifest",
            surface_assets=assets,
            mesh_statistics={"display": display, "detailed": None},
            processing_timings=timings,
            pipeline_version=__version__,
            pipeline_code_sha256=code_fingerprint(),
            inference_manifest=inference_manifest,
        )
        previous = self.store.revision(case_id, parent) if parent else None
        result["run_warnings"] = run_warnings.after(run_warnings.of(self.store, previous) if previous else [], result, previous)
        # A phantom stays one whatever runs on it.
        scan_notes = [line for line in previous.get("qc", []) if line.startswith("Synthetic")] if previous else []
        own = {line for entry in reviewed_structures for line in entry["qc"]}
        result["qc"] = sorted({*own, *run_warnings.lines(result["run_warnings"]), *scan_notes, *(extra_qc or [])})
        if previous:
            for key in ("segmentation_settings", "segmentation_runs"):
                if key in previous:
                    result[key] = previous[key]
        # A readable provenance file travels with all case derivatives.
        atomic_json(directory / "revision.json", result)
        if job:
            self.store.update_job(
                job["id"],
                progress={
                    "phase": "complete",
                    "completed": len(structures),
                    "total": len(structures),
                    "timings_seconds": {"measurements": measurements_seconds, "display": timings["display_seconds"]},
                },
            )
        return result

    def ensure_detailed(self, case_id, revision_id):
        """Generate detailed geometry only for an explicit export request."""
        from . import surfaces

        revision = self.store.revision(case_id, revision_id)
        if not revision["structures"]:
            raise ValueError("This image has no segmentation surfaces yet")
        target = Path(revision["directory"]) / "detailed.glb"
        if target.is_file() and revision.get("mesh_statistics", {}).get("detailed"):
            return target
        # One export at a time across API threads/processes bounds memory use.
        with (self.settings.data_dir / "detailed-export.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            revision = self.store.revision(case_id, revision_id)
            if not target.is_file() or not revision.get("mesh_statistics", {}).get("detailed"):
                started = time.perf_counter()
                report = surfaces.build_model(revision["structures"], target, detailed=True, cache_dir=self.surface_cache)
                report.pop("surface_assets", None)
                self.store.record_detailed_export(case_id, revision_id, report, time.perf_counter() - started)
        return target

    def optimize_assets(self, case_id):
        from . import surfaces

        case = self.store.get("cases", case_id)
        if not case.get("active_revision_id"):
            raise ValueError("The case has no completed segmentation")
        revision = self.store.revision(case_id, case["active_revision_id"])
        report = surfaces.import_display_assets(
            revision["structures"],
            Path(revision["directory"]) / "model.glb",
            self.surface_cache,
            revision["mesh_statistics"]["display"]["display_simplification"],
        )
        assets = report["surface_assets"]
        self.store.attach_surface_assets(case_id, revision["id"], assets)
        return {
            "case_id": case_id,
            "revision_id": revision["id"],
            "surface_count": len(assets),
            "status": "optimized",
            "cache": report["cache"],
            "timings_seconds": report["timings_seconds"],
        }

    def _refine(self, job):
        from . import imaging

        payload = job["payload"]
        parent = self.store.revision(job["case_id"], payload["revision_id"])
        selected = next((s for s in parent["structures"] if s["id"] == payload["structure_id"]), None)
        if not selected:
            raise ValueError("Unknown structure")
        self.stage(job, "Applying refinement to a copy of the selected mask")
        folder = self.store.case_dir(job["case_id"]) / "refinements" / job["id"]
        folder.mkdir(parents=True, exist_ok=True)
        output = folder / "mask.nii.gz"
        changes = imaging.refine_mask(Path(parent["ct_file"]), Path(selected["mask_file"]), output, payload["operation"])
        structures = []
        for entry in parent["structures"]:
            copy = dict(entry)
            if entry["id"] == selected["id"]:
                copy = {k: v for k, v in copy.items() if k not in ("volume_ml", "voxel_count", "bounds_ras", "centroid_ras", "qc")}
                copy["mask_file"] = str(output)
            structures.append(copy)
        operation = dict(**payload, **changes, code_version=__version__, code_sha256=code_fingerprint())
        return self.build_revision(
            job["case_id"],
            Path(parent["ct_file"]),
            structures,
            source="refinement",
            parent=parent["id"],
            operation=operation,
            acquisition=parent.get("acquisition"),
            job=job,
            inference_manifest=parent.get("inference_manifest"),
        )

    def _grow_branch(self, job):
        """Save the mask the request grew as a new revision; the request already applied the rule and its limits."""
        payload = job["payload"]
        parent = self.store.revision(job["case_id"], payload["revision_id"])
        selected = next((s for s in parent["structures"] if s["id"] == payload["structure_id"]), None)
        if not selected:
            raise ValueError("Unknown structure")
        self.stage(job, "Saving the grown branch")
        structures = []
        for entry in parent["structures"]:
            copy = dict(entry)
            if entry["id"] == selected["id"]:
                copy = {k: v for k, v in copy.items() if k not in ("volume_ml", "voxel_count", "bounds_ras", "centroid_ras", "qc")}
                copy["mask_file"] = payload["mask_file"]
            structures.append(copy)
        operation = dict(
            type="grow_branch",
            structure_id=selected["id"],
            point_ras=payload["point_ras"],
            seed_voxel=payload["seed_voxel"],
            threshold=payload["threshold"],
            provenance=f"Grow branch, CAS-Net probability ≥ {payload['threshold']:g}",
            added_voxels=payload["added_voxels"],
            added_ml=payload["added_ml"],
            code_version=__version__,
            code_sha256=code_fingerprint(),
        )
        return self.build_revision(
            job["case_id"],
            Path(parent["ct_file"]),
            structures,
            source="grow_branch",
            parent=parent["id"],
            operation=operation,
            acquisition=parent.get("acquisition"),
            job=job,
            inference_manifest=parent.get("inference_manifest"),
        )

    def _include_all(self, job):
        from . import imaging, saved_runs, segmentation, surfaces

        parent = self.store.revision(job["case_id"], job["payload"]["revision_id"])
        if self.store.get("cases", job["case_id"])["active_revision_id"] != parent["id"]:
            raise ValueError("The active revision changed; retry including outputs from the current revision")
        manifest = parent.get("inference_manifest") or {}
        run_id = manifest.get("run_id", "")
        if manifest.get("status") != "completed" or not re.fullmatch(r"run-[a-f0-9]{32}", run_id):
            raise ValueError("This revision has no completed native inference run to restore")
        runs = list((self.store.case_dir(job["case_id"]) / "inference").glob(f"*/{run_id}"))
        if len(runs) != 1 or not (runs[0] / "inference.json").is_file():
            raise ValueError("The original saved inference outputs are unavailable; no inference was rerun")
        run = runs[0]
        if json.loads((run / "inference.json").read_text()) != manifest:
            raise ValueError("The saved inference manifest does not match this revision")
        ct = Path(parent["ct_file"])
        self.stage(job, "Verifying the saved inference run and reference CT")
        if segmentation._digest(ct) != manifest.get("input_sha256"):
            raise ValueError("The saved inference run belongs to a different reference CT")
        tasks = manifest.get("tasks", [])
        if not tasks or len({t["task"] for t in tasks}) != len(tasks):
            raise ValueError("The saved inference task manifest is incomplete")
        outputs = []
        # Only a sealed record of this very run vouches for its scores and hashes. Without one the masks
        # are restored as they are, without scores.
        record = saved_runs.sealed_of_run(run.parent, run_id)
        kept = {saved["id"]: saved.get("candidate_scores") for saved in record["structures"]} if record else {}
        # A run saved before anatomical groups keeps its own names and groups.
        legacy = manifest.get("structure_names") != "anatomical_groups"
        from .segmentation_options import task_ids

        reference = self.store.resolve_reference(parent)
        allowed_tasks = set(task_ids(reference["modality"]))
        for task in tasks:
            task_name = task["task"]
            labels = task.get("labels", [])
            if task_name not in allowed_tasks or task.get("status") != "completed" or not labels or len(set(labels)) != len(labels):
                raise ValueError("The saved inference task manifest is incomplete")
            for name in labels:
                if not re.fullmatch(r"[A-Za-z0-9_]+", name):
                    raise ValueError("Invalid saved structure name")
                path = run / task_name / f"{name}.nii.gz"
                if not path.is_file():
                    raise ValueError(f"Saved output {task_name}:{name} is unavailable; no inference was rerun")
                group, color = segmentation._appearance(name, task_name, legacy)
                outputs.append(
                    dict(
                        id=f"{task_name}:{name}",
                        name=segmentation._structure_name(name, task_name, legacy),
                        task=task_name,
                        group=group,
                        color=color,
                        mask_file=str(path),
                    )
                )
                if scores := kept.get(outputs[-1]["id"]):
                    outputs[-1]["candidate_scores"] = scores
        # Keep every current mask, including Slicer edits and refinement results.
        # Only presentation metadata is refreshed for the expanded anatomy groups.
        appearances = {s["id"]: s for s in outputs}
        structures = []
        for original in parent["structures"]:
            entry = dict(original)
            if entry["id"] in appearances:
                entry.update({key: appearances[entry["id"]][key] for key in ("group", "color")})
            structures.append(entry)
        existing = {s["id"] for s in structures}
        missing = [entry for entry in outputs if entry["id"] not in existing]
        geometry = imaging.geometry(ct)
        added, empty = [], []
        for index, entry in enumerate(missing, 1):
            self.stage(job, f"Checking saved label {index}/{len(missing)}: {entry['name']}")
            # A label the run left empty has no saved hash, and has to be empty still.
            if record and entry["id"] not in manifest.get("empty_labels", []) and not saved_runs.unchanged(record, entry):
                raise ValueError(f"Saved output {entry['id']} was changed after its run; no inference was rerun")

            def prepare(decoded):
                if decoded[0].any():
                    surfaces.prepare_surface(entry, self.surface_cache, decoded_mask=decoded, progress=lambda _: self.check_cancel(job))

            # A cold mask is decoded once for validation, measurements and surface
            # extraction. Existing measurements and display meshes remain cached.
            analysis, _ = self._analyze(ct, entry, geometry, on_decoded=prepare)
            if not analysis["voxel_count"]:
                empty.append(entry["id"])
                continue
            if record and entry["id"] in manifest.get("empty_labels", []):
                raise ValueError(f"Saved output {entry['id']} was changed after its run; no inference was rerun")
            entry.update(analysis)
            structures.append(entry)
            added.append(entry["id"])
        operation = dict(
            type="include_all_outputs",
            source_run_id=run_id,
            added_structure_ids=added,
            empty_labels=empty,
            code_version=__version__,
            code_sha256=code_fingerprint(),
        )
        return self.build_revision(
            job["case_id"],
            ct,
            structures,
            source="include_all_outputs",
            parent=parent["id"],
            operation=operation,
            acquisition=parent.get("acquisition"),
            job=job,
            inference_manifest=manifest,
        )

    def _correct(self, job):
        from . import slicer_io

        parent = self.store.revision(job["case_id"], job["payload"]["revision_id"])
        folder = self.store.case_dir(job["case_id"]) / "corrections" / job["id"]
        folder.mkdir(parents=True, exist_ok=True)
        self.stage(job, "Validating Slicer correction geometry and segment identifiers")
        structures = slicer_io.import_segmentation(
            Path(parent["ct_file"]), Path(job["payload"]["seg_file"]), parent["structures"], folder, require_source_hash=True
        )
        for structure in structures:
            for key in ("volume_ml", "voxel_count", "centroid_ras", "bounds_ras", "qc"):
                structure.pop(key, None)
        revision = self.build_revision(
            job["case_id"],
            Path(parent["ct_file"]),
            structures,
            source="slicer_correction",
            parent=parent["id"],
            operation={"type": "slicer_import", "code_version": __version__, "code_sha256": code_fingerprint()},
            acquisition=parent.get("acquisition"),
            job=job,
            inference_manifest=parent.get("inference_manifest"),
        )
        revision["review_status"] = "corrected"
        (Path(revision["directory"]) / "revision.json").write_text(json.dumps(revision, indent=2))
        return revision

    def wait(self, job_id, timeout=3600):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            job = self.store.get("jobs", job_id)
            if job["status"] not in ("queued", "running"):
                return job
            time.sleep(0.25)
        raise TimeoutError("Job remains active; inspect its status through the app")
