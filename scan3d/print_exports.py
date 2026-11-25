"""A saved revision's segments as a file to 3D print: a CPU-lane job and its prepared file.

The job reads the revision's own masks on its reference grid and builds the surfaces with
`print_meshes`. Its file lives in `cases/<case>/print-exports/<job>/`, so Delete forever removes it
with the case, and the janitor's cache sweeps never touch it. The export ID is the job ID.
Everything the job needs stays on the server, so a queued export survives a restart; one that was
running fails, and is started again from the dialog.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil

from . import identity, imaging, print_meshes
from .errors import NotFound
from .fileio import hash_file
from .identifiers import identifier
from .store import now, public_job, safe_id

KIND = "print_file_export"
_INTERRUPTED = "Export interrupted. Start the export again."
_FILE = "scan3d-print"


class PrintExports:
    kind = KIND

    def __init__(self, service):
        self.service = service

    def _folder(self, case_id, export_id):
        # Never Store.case_dir, which would make the folder of a case being deleted.
        return self.service.settings.data_dir / "cases" / safe_id(case_id) / "print-exports" / safe_id(export_id)

    def _saved(self, case_id, revision_id):
        # A candidate alias is an unsaved proposal: there is nothing saved to print yet.
        if revision_id.startswith("review-"):
            raise NotFound("Save the segmentation before printing it")
        return self.service.store.revision(case_id, revision_id)

    def availability(self, case_id, revision_id):
        revision = self._saved(case_id, revision_id)
        exports = [public_job(job) for job in self.service.store.list("jobs", case_id) if job["kind"] == KIND and job.get("revision_id") == revision_id]
        result = {"available": True, "exports": exports}
        if not revision["structures"]:
            result.update(available=False, reason="This revision has no segments to print.")
        return result

    def start(self, case_id, revision_id, request):
        """Queue an export of `request["structures"]`, in overlap rank, highest first."""
        if revision_id.startswith("review-"):
            raise ValueError("Save the segmentation before printing it.")
        revision = self.service.store.revision(case_id, revision_id)
        known = {structure["id"] for structure in revision["structures"]}
        chosen = [{"id": item["id"], "filament": item["filament"]} for item in request["structures"]]
        if not chosen or len({item["id"] for item in chosen}) != len(chosen):
            raise ValueError("Choose each segment once.")
        if any(item["id"] not in known for item in chosen):
            raise ValueError("A chosen segment is not in this revision.")
        if request["format"] not in print_meshes.FORMATS or request["smoothing"] not in print_meshes.SMOOTHING:
            raise ValueError("Unknown print format or smoothing.")
        self.service.store.get("cases", case_id)
        job = dict(
            id=identifier(),
            case_id=case_id,
            kind=KIND,
            status="queued",
            stage="Queued",
            error=None,
            revision_id=revision_id,
            created_at=now(),
            payload={
                "format": request["format"],
                "smoothing": request["smoothing"],
                "resolve_overlaps": bool(request["resolve_overlaps"]),
                "structures": chosen,
            },
            cancel_requested=False,
            requested_by=identity.actor_id(),
        )
        return self.service.store.save("jobs", job)

    def run(self, job):
        folder = self._folder(job["case_id"], job["id"])
        try:
            self._run(job, folder)
        except BaseException:
            # Only this export's own partial output.
            shutil.rmtree(folder, ignore_errors=True)
            raise

    def _run(self, job, folder):
        service, payload = self.service, job["payload"]
        service.stage(job, "Reading masks")
        revision = service.store.revision(job["case_id"], job["revision_id"])
        by_id = {structure["id"]: structure for structure in revision["structures"]}
        if any(item["id"] not in by_id for item in payload["structures"]):
            raise ValueError("A chosen segment is no longer in this revision. Start the export again.")
        chosen = [{**by_id[item["id"]], "filament": item["filament"]} for item in payload["structures"]]
        reference, affine = imaging._image(Path(revision["ct_file"]))
        count = iter(range(1, len(chosen) + 1))

        def load(structure):
            service.stage(job, f"Reading masks ({next(count)} of {len(chosen)})")
            # Refuses a mask off the reference grid.
            mask, _, _ = imaging._binary(Path(structure["mask_file"]), reference, affine)
            return mask

        built = print_meshes.build(
            chosen,
            load,
            affine,
            smoothing=payload["smoothing"],
            resolve_overlaps=payload["resolve_overlaps"],
            stage=lambda text: service.stage(job, text),
        )
        service.stage(job, "Writing the file")
        _, extension = print_meshes.FORMATS[payload["format"]]
        path = folder / f"{_FILE}.{extension}"
        report = print_meshes.write(payload["format"], built, path)
        service.check_cancel(job)
        result = {
            "format": payload["format"],
            "smoothing": payload["smoothing"],
            "resolve_overlaps": payload["resolve_overlaps"],
            # The request in rank order, so a dialog opened later can offer this file for the same settings.
            "structures": payload["structures"],
            **report,
            "sha256": hash_file(path),
            "skipped": built.skipped,
        }
        service.store.update_job(job["id"], status="completed", stage="Print file ready", error=None, completed_at=now(), result=result)

    def prepared_file(self, case_id, revision_id, export_id):
        """A finished export's verified file, its media type and download name, or NotFound."""
        self._saved(case_id, revision_id)
        try:
            job = self.service.store.get("jobs", export_id)
        except (NotFound, ValueError):
            # A malformed ID is no export either, as for a SEG file.
            job = None
        if job is None or job["case_id"] != case_id or job["kind"] != KIND or job.get("revision_id") != revision_id or job["status"] != "completed":
            raise NotFound("No prepared print file")
        media_type, extension = print_meshes.FORMATS[job["result"]["format"]]
        path = self._folder(case_id, export_id) / f"{_FILE}.{extension}"
        try:
            intact = not path.is_symlink() and path.stat().st_size == job["result"]["bytes"] and hash_file(path) == job["result"]["sha256"]
        except OSError:
            intact = False
        if not intact:
            raise NotFound("The prepared print file is missing or changed. Export it again.")
        # Names no patient: the file may leave this machine without its case.
        return path, media_type, f"scan3d-print-{revision_id[:8]}-{export_id[-8:]}.{extension}"

    def recover(self):
        """After `Store.recover`: an export that was running failed. A queued one still runs, as its inputs are all here."""
        for job in self.service.store.list("jobs"):
            if job["kind"] == KIND and job["status"] == "failed" and job.get("stage") == "Interrupted" and job.get("error") != _INTERRUPTED:
                self.service.store.update_job(job["id"], error=_INTERRUPTED, completed_at=now())
                shutil.rmtree(self._folder(job["case_id"], job["id"]), ignore_errors=True)

    def cancel(self, job_id):
        with self.service.store.connection() as con:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute("SELECT data FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                raise NotFound("Job not found")
            job = json.loads(row["data"])
            if job["status"] in ("queued", "running"):
                job["cancel_requested"] = True
                if job["status"] == "queued":
                    job.update(status="cancelled", stage="Cancelled", completed_at=now())
                con.execute("UPDATE jobs SET status=?,data=? WHERE id=?", (job["status"], json.dumps(job, allow_nan=False), job_id))
        return job
