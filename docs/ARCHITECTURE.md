# Architecture

3DScan is a local workbench for reviewing AI segmentation of CT scans. It imports DICOM, runs
TotalSegmentator on request, lets a reader correct masks by hand or with nnInteractive, which can
start from a structure VoxTell finds from a description, keeps an exact history of saved changes,
and shows the result in a browser viewer. It is for research use and complements a diagnostic
viewer rather than replacing one.

[API.md](API.md) is the HTTP contract and data model. To run the software, see
[INSTALL.md](INSTALL.md), [CONFIGURATION.md](CONFIGURATION.md), [USER_GUIDE.md](USER_GUIDE.md),
[ORTHANC.md](ORTHANC.md), [ARCHIVES.md](ARCHIVES.md) and [DEVELOPMENT.md](DEVELOPMENT.md).

![3DScan system architecture](diagrams/architecture.svg)

`docs/diagrams/render_architecture.py` generates the diagram.

## Design rules

- **Masks are authoritative.** Binary masks on the source voxel grid are the only input to
  measurements, edits and exports.
- **Saved work is immutable.** Every change creates a new revision. Undo activates an earlier one.
- **Geometry is physical.** Positions are patient RAS millimetres with the full affine.
- **The browser renders, the server computes.** The server parses DICOM, runs inference and edits
  masks.
- **Expensive work is explicit.** Opening a scan does not segment it, and viewing never starts
  inference.

## Components

| Where    | Component            | Role                                                                                                |
| -------- | -------------------- | --------------------------------------------------------------------------------------------------- |
| Server   | API process          | `scan3d serve`: FastAPI, two lane threads, the janitor, CPU pools, built viewer files               |
| Server   | TotalSegmentator     | A subprocess per task, started by the GPU lane in the job's interpreter                             |
| Server   | nnU-Net worker       | The same kind of subprocess for a pinned nnU-Net model                                              |
| Server   | nnInteractive worker | A long-lived supervised child with the warm nnInteractive and VoxTell models for one inference path |
| Browser  | Main thread          | Vue 3 workspace, Cornerstone3D, vtk.js and Three.js rendering                                       |
| Browser  | CT worker            | Web Worker that decodes slabs, holds the source and reslices frames                                 |
| Optional | Orthanc              | A separate DICOM server, reached only over its REST API                                             |
| Optional | DICOMweb archive     | Any archive reached over QIDO-RS, WADO-RS and STOW-RS                                               |
| Optional | DICOM nodes          | Receivers of direct sends by C-STORE                                                                |

### Code map

| Path                                                                    | Contents                                                |
| ----------------------------------------------------------------------- | ------------------------------------------------------- |
| `scan3d/api.py`, `api_*.py`, `api_models.py`                            | HTTP app, error mapping, routes, request bodies         |
| `scan3d/access.py`, `accounts.py`, `identity.py`                        | Route rules, accounts, sessions, audit, password hash   |
| `scan3d/service.py`, `store.py`, `config.py`, `__main__.py`             | Lanes, revision building, SQLite, settings, the CLI     |
| `scan3d/janitor.py`, `activity.py`, `disk_usage.py`                     | Delete forever, Clear caches, requests in flight, sizes |
| `scan3d/dicom.py`, `enhanced_mr.py`, `modalities.py`, `image_assets.py` | Series validation, conversion, image identity           |
| `scan3d/segmentation*.py`                                               | TotalSegmentator runs, task catalog, result merging     |
| `scan3d/nnunet_models.py`, `nnunet_worker.py`, `cas_net.py`             | Pinned nnU-Net models, CAS-Net and their worker         |
| `scan3d/run_warnings.py`                                                | Which run warnings a revision's masks still carry       |
| `scan3d/sc_crop.py`                                                     | Spinal cord box for the Spinal Cord Toolbox models      |
| `scan3d/liver_crop.py`                                                  | Liver box for OpenPVHV                                  |
| `scan3d/totalspineseg.py`                                               | TotalSpineSeg's grids and disc and vertebra numbering   |
| `scan3d/review.py`, `relationships.py`, `direct_edit.py`, `scissors.py` | Correction sessions and deterministic edits             |
| `scan3d/interactive*.py`                                                | nnInteractive engine, worker, batching, prompts         |
| `scan3d/voxtell.py`, `voxtell_engine.py`                                | VoxTell descriptions: status, phrase bank, engine       |
| `scan3d/inference_paths.py`                                             | Inference paths: discovery, binding, child environment  |
| `scan3d/imaging.py`, `surfaces.py`, `surface_glb.py`                    | Masks, measurements, slice geometry, GLB surfaces       |
| `scan3d/review_volume.py`, `volume_mask_union.py`                       | Volume and frame transport, display unions              |
| `scan3d/agreement.py`, `portable_export.py`, `slicer_io.py`             | Agreement metrics, offline HTML, Slicer exchange        |
| `scan3d/print_meshes.py`, `print_exports.py`                            | 3D print surfaces, 3MF and STL files, and their job     |
| `scan3d/coronary.py`, `vessel_geometry.py`, `ffr_physics.py`            | Research CT-FFR job, centrelines and areas, pressure    |
| `scan3d/lumen_ct.py`                                                    | Lumen mask widths corrected from the CT values          |
| `scan3d/lesion_search.py`, `lesion_text.py`                             | Lesion search job, sources, verdicts; reading the text  |
| `scan3d/lesion_candidates.py`, `lesion_ranking.py`                      | Candidate lesions' geometry, and ranking by the text    |
| `scan3d/candidate_scores.py`, `panther.py`                              | PANTHER's model score for each candidate                |
| `scan3d/saved_runs.py`                                                  | A finished run's record, checked before it is reused    |
| `scan3d/disease_findings.py`, `disease_worker.py`                       | Findings by organ: the job, and the model's own process |
| `scan3d/reports.py`, `*_report.py`, `report_worker.py`                  | Measurement reports, their definitions and worker       |
| `scan3d/orthanc*.py`, `dicom_*.py`, `osirix_roi*.py`                    | Orthanc connector, DICOM SEG and view, OsiriX ROIs      |
| `scan3d/archive/`                                                       | DICOMweb client, imports, STOW exports, C-STORE sends   |
| `web/src/App.vue`, `web/src/components/`, `web/src/lib/use-*.ts`        | Workspace shell, panels and composables                 |
| `web/src/components/AuthGate.vue`, `web/src/lib/session.ts`             | Sign-in form, overlay and session state                 |
| `web/src/components/CaseLibrary.vue`, `web/src/lib/library.ts`          | The Library: search, rename, Trash and storage          |
| `web/src/lib/ct-volume.ts`, `ct-worker.ts`                              | Source session and worker                               |
| `web/src/lib/cornerstone-*.ts`, `vtk-*.ts`                              | Slice review, MPR and the native 3D view                |
| `web/src/lib/scene.ts`, `ct-volume-renderer.ts`, `gpu-ct-plane.ts`      | The Three.js renderer                                   |
| `web/src/lib/volume-memory-budget.ts`, `portable-viewer.ts`             | Client memory ledger, offline viewer                    |

## Data flow

```mermaid
flowchart TD
  INPUT["DICOM folder, ZIP or local path"] --> IMPORT["Copy originals and index series"]
  ARCHIVE["Orthanc or DICOMweb series snapshot"] --> COPY["CPU import job<br/>Verify identity, publish originals"]
  COPY --> SELECT
  IMPORT --> SELECT["Select one series"]
  SELECT --> OPEN["Queue process job"]
  OPEN --> CONVERT["Validate and convert to a reference NIfTI"]
  CONVERT --> IMAGE["Image-only revision<br/>No segmentation starts"]
  IMAGE --> VIEW["Review images and render CT"]
  IMAGE --> SEGIMPORT["Upload DICOM SEG<br/>Source and exact-grid checks"]
  IMAGE --> REQUEST["Request segmentation<br/>Task, options, license and inference path checks"]
  REQUEST --> INFER["Reuse cached inference or run TotalSegmentator"]
  SEGIMPORT --> MASKS["Native binary masks"]
  INFER --> MASKS
  MASKS --> ARTIFACTS["QC, voxel measurements and surfaces<br/>Unchanged results come from cache"]
  ARTIFACTS --> SAVE["Commit a new revision"]
  SAVE --> VIEW
  VIEW --> METHOD{"Correction method"}
  METHOD --> DIRECT["Direct paint, erase, 3D scissors<br/>CPU lane"]
  METHOD --> AI["nnInteractive prompts and VoxTell descriptions<br/>GPU lane, supervised worker"]
  DIRECT --> CANDIDATE["Candidate masks<br/>Overlap policy and change summary"]
  AI --> CANDIDATE
  CANDIDATE --> PREVIEW["Linked candidate preview"]
  PREVIEW -->|"Keep editing"| METHOD
  PREVIEW -->|"Discard"| VIEW
  PREVIEW -->|"Save"| ARTIFACTS
  SAVE -->|"Undo: activate an earlier revision"| VIEW
```

- **Import** copies originals into the case, and pydicom indexes every series. Unsupported series
  stay visible with the reason.
- **Prepare** is a `process` job. It runs dcm2niix on exactly one series, unless
  `converted/<sha256>/` already holds it, then checks the geometry and creates an image-only
  revision. Scan-region and timing labels never select frames, change intensities or choose a task.
  JPEG and RLE frames that stop early are refused first, because dcm2niix fills in the rest
  of the slice without an error. It also misreads some whole lossless JPEG: 16-bit samples with
  predictors 5 to 7, a point transform or restart intervals. GDCM decodes a series with any of these.
- **Segment** is a `segment` job. It runs one TotalSegmentator task on the active revision at full
  resolution and keeps every nonempty output. Its cache key covers the image hash, options, package
  versions, wrapper code and device request.

## Store and revision model

All state lives under `SCAN3D_DATA_DIR`:

```text
scan3d.sqlite3           Records, in WAL mode
worker.lock              Held by the process that runs jobs
maintenance.lock         Shared by backup, demo, import and optimize; exclusive to delete files
cases/<case>/
  dicom/                 Originals from uploads and local imports
  sources/<job>/         Originals from Orthanc or DICOMweb, with source-import.json
  converted/<sha256>/    Reference NIfTI and conversion log
  inference/<key>/       Model runs and their manifests; a CAS-Net run also keeps
                         <task>-probability.nii.gz, uint8 round(p * 255) on the scan grid
  revisions/<id>/        revision.json, model.glb and on-demand exports
  refinements/, corrections/, reviews/, seg-imports/, dicom-exports/, grow-branch/
  dicom-view-captures/   Retained 3D view captures, each named by its SHA-256
  dicom-report-images/   Retained report pages and pictures, each named by its SHA-256
  coronary/<key>/        Coronary analysis: result.json, then complete.json
  lesions/<search>/      Lesion search: marks.npz, and mask-<rank>.nii.gz once opened
  lesions/voxtell/<key>/ VoxTell's mask for one phrase, then complete.json
  findings/<run>/        Findings by organ: result.json, marks.npz, worker.log, and mask-<rank>.nii.gz
                         once opened
  reports/<report>/<key>/ Measurement report: pictures, result.json, then complete.json
  uploads/               Slicer corrections as received
  synthetic/             The demo phantom
surface-cache/, review-cache/, analysis-cache/, agreement-cache/, cinematic-cache/
orthanc-staging/         Archive downloads in progress; leftovers go at each start
import-uploads/          Staged browser uploads, removed after a day of inactivity
```

SQLite holds JSON records in `cases`, `image_assets`, `revisions`, `jobs`, `review_sessions` and
`lesion_searches`. A record is committed only after its files are complete. Records store absolute paths.

- **Image assets** describe one source image and never change. Child revisions must keep the same
  source image.
- **Added series.** A series added from Orthanc or a DICOMweb archive keeps its own source record in
  `added_sources`, so an export binds to that series' files. It must come from the case's own study.
- **Revisions** form a tree through `parent_id`.
- **Structures** are a revision's segments, each with a stable ID and a private mask file. Masks are
  independent, so overlaps are preserved.
- **Activation.** A case has one active revision. `Store.commit_revision` publishes a revision,
  activates it and completes its job in one transaction, guarded by the expected active revision.
  Activate and prepare send the active revision the page shows, so a stale page cannot replace a
  newer save.
- **Replacing results.** A segmentation run replaces every structure from its task, plus any other
  structure, reviewer-added or not, whose anatomical name matches ignoring case, underscores and
  whitespace, so `total_v3:liver` replaces `total:liver`. Voxels are never subtracted. A
  conflicting result fails before anything is published.
- **Warnings.** A revision can hold masks of several runs. Its record lists each run's and saved
  correction's warnings with the structures they concern, in `run_warnings`
  (`scan3d/run_warnings.py`), and `qc` shows them. Every kind of new revision takes that list from its
  parent, and a warning goes when none of its structures is left.
  - A line that names its task goes when that task runs again. If the task marked nothing, the run's
    other structures hold the line until then.
  - After its own revision, a correction's line starts with the name of its segment.
  - An overlap line goes when either mask is replaced or corrected again, which measures it anew.
  - A revision saved before this list existed is never rewritten, so its `qc` can lack an earlier run's
    warnings. The next revision made from it works the list out from its history and shows them again.
- **Vertebral bodies.** `vertebrae_pp` and `vertebrae_pp_refined` mark bodies under Whole body's
  vertebra labels. Their outputs match only each other's, so `vertebrae_pp_refined:vertebrae_L1`,
  named `Vertebral body L1`, stays beside `total:vertebrae_L1`.
- **Comparing models.** A pinned nnU-Net model's structures match only that model's, so
  `mrsegmentator:liver` and `total:liver` stay side by side. Its run has the source `nnunet_model`.
  A model that reads the scan itself gets the voxel sizes in the NIfTI header, as from upstream's
  SimpleITK reader (`header_spacing`). On an oblique scan the affine's own lengths differ from them in
  the last digits, and nnU-Net and CAS-Net round their grid at exact halves, so those could move it by
  a slice. A header that contradicts the affine or uses other units is not used.
  A pinned model can run another first in the same worker: FLAMeS runs HD-BET and sets every voxel
  outside its brain mask to zero. Both models' weights are checked before the run.
  A pinned model can also crop to a helper's box first and let its folds vote: the Spinal Cord
  Toolbox lesion model runs on the box the sc-crop detector finds around the cord, keeps the voxels
  at least three of its five folds mark, and puts the mask back into the full image. The detector
  runs in the worker on the CPU through onnxruntime.
  OpenPVHV crops to the liver instead. As upstream does, a pinned TotalSegmentator model marks the
  liver on the scan resampled to 6 mm, and the box around it grows by 20 mm. The liver never comes from
  the case's own segments, which a person can edit. It follows from the scan, both models' files and
  `liver_crop.py`, whose hashes are all in the result's identity, so no edit can make a cached result
  stale. The run's manifest keeps the box and the liver's volume in its task's `crop`. Every liver has
  these veins, so a run that marks neither fails, and one empty mask adds a QC message that this does
  not show the veins are absent or blocked.
  A pinned model can also run in two passes on its own grid: TotalSpineSeg resamples the scan to
  1 mm, runs a first network, numbers its discs, gives every second disc to a second network as a
  second channel, numbers the vertebrae from the discs, and returns the labels to the scan's grid
  with the full affine.
  PANTHER's mask is its network's own, with no piece merged, smoothed or dropped, so each candidate
  is a connected piece on the scan's grid. What its shape filter would have said is in the run's
  `inference.json`, as the task's `shape_filter` (`distance`, `limit`, `upstream_would_delete`).
  Nothing reads it.
  The worker also keeps each candidate's model score, the mean lesion softmax over the piece. It takes
  the softmax from the two resampled channels it already holds for the argmax, and writes no probability
  file. Each score is saved under a SHA-256 of its piece's voxels and place on the scan's grid
  (`scan3d/candidate_scores.py`), in the run's `<task>-report.json` as `candidate_scores` and with the
  segment, which carries it from revision to revision. Reading a score takes the fingerprint of the
  piece as the mask holds it now, so an edited piece finds none, its neighbours keep theirs, and a
  damaged mask file borrows none. The way a fingerprint is made is part of the saved data: a change to
  it loses every score saved before. Segment never reuses a PANTHER run from before scores, because the
  key of a run that has them includes `panther.py`'s hash. No other model's key changed. Every key includes
  the hash of `segmentation.py`, so a change there makes each case run its models again.
- **Reusing a run.** `inference/<key>/complete.json` holds a finished run's segments and manifest, the
  SHA-256 of each mask and probability file under its segment's ID, and a SHA-256 of itself, its seal
  (`scan3d/saved_runs.py`). Before a run is reused, the record must match its seal and the
  `inference.json` beside it, name the requested scan's SHA-256, and have its files in this case's folder
  for that run, each with its saved hash. If not, or if a field is missing, the model runs again. A run
  stored before seals is still reused, without scores. Its files only have to be there, so a mask or a
  label changed since then is not noticed. An edit writes a new mask file, so it never stops a reuse.
- **Restoring a run.** `include-all` never runs a model. It compares the run's own `inference.json` with the
  revision and the scan. Scores come only from a sealed record of that same run, and with one a mask
  that no longer has its saved hash is refused. Where that record is gone, was changed, is from before
  seals or is a later run's, the masks are restored without scores and without a comparison of hashes.

Other tables:

- **`case_summaries`** holds each case without its file paths, for the case list. Triggers drop a
  summary on any write to `cases`, so a writer that skips it makes the list read the full record,
  never a stale one.
- **Accounts** live in `users`, `sessions`, `one_time_codes`, `last_seen`, `case_access` and
  `audit_events`, with no foreign keys and no owner column in `cases`.
- **`case_opened`** orders each account's case list. A **`trash`** row hides its case, and nothing
  on disk moves until Delete forever.

Each `Store` keeps one idle connection open, because closing the last connection to a WAL database
checkpoints it and slows every write.

A **backup** leaves out sessions, links, the folder of a case deleted forever, unnamed surface
assets, the caches that rebuild (review, analysis, agreement, cinematic and contour), staged
uploads and archive staging. [USER_GUIDE.md](USER_GUIDE.md#back-up-the-case-library) says how to
restore one.

**Delete forever** (`scan3d/janitor.py`) runs in steps that can each run again, so a purge resumes
at the next start:

1. `Store.purge_case` deletes every row of the case in one transaction and marks its `trash` row
   `purging`. Triggers then refuse any insert for a `purging` or `purged` ID, from any build.
2. The janitor, a thread of the API server once it holds `worker.lock`, takes an exclusive
   `maintenance.lock`, removes the case's folder, uploads and review-cache entries, and empties the
   write log.
3. When no job runs, no request is in flight and no review volume is being written, it removes
   orphaned review entries, the caches rebuilt on a miss and unnamed surface assets. It empties the
   log again and marks the case `purged`, and the idle GPU lane drops its warm engine.

What the janitor cannot remove keeps its cases `purging`, tried again each minute. Each start also
removes any folder of a purged case that came back.

## Jobs and lanes

Jobs are SQLite rows. `Service.start` locks `worker.lock` and runs one thread per lane, so one
process per data directory executes jobs. [API.md](API.md#job) lists the job kinds.

| Lane | Job kinds                                                                                |
| ---- | ---------------------------------------------------------------------------------------- |
| GPU  | `segment`, `disease_findings`; `review_predict` or `lesion_search` that runs a model     |
| CPU  | Every other kind, including `review_predict` for direct edits or relationship-only Apply |

- GPU jobs never overlap, whichever GPU they use, which keeps TotalSegmentator's shared settings and
  first-time weight downloads safe. The lane runs even when inference uses the CPU device.
- CPU work never waits behind a segmentation. Review jobs run before queued batch work in each lane.
- Exports, `coronary_analysis`, `report`, `lesion_search` and `disease_findings` complete their own jobs
  and commit no revision.
- A correction saved during a segmentation stays active. The segmentation fails at commit, and a
  retry from the current revision reuses its cached inference.

**Restart.** Running jobs fail as `Interrupted`, and draft sessions return to an editable state.
Queued jobs stay queued, except DICOM exports, file exports included, which fail locally because a
send must be requested explicitly.

**Cancellation** stops a queued job at once and a running job at its next check, but a send already
started finishes. Trash cancels a case's jobs this way, and a job that starts afterwards stops at
its first check.

**Requests in flight** are counted in memory (`scan3d/activity.py`) by `SessionGate`, for each
request it admits, in all and per case, so a purge waits for its case and the shared cache steps
for everything. Public routes and the API docs are not counted, and Restore and Delete forever
count in all only.

A request that makes a case counts it before its row exists, and a volume build counts its case
until its thread ends.

## Inference

`SCAN3D_DEVICE` selects the device on the default [inference path](#inference-paths), as
[INSTALL.md](INSTALL.md#choosing-how-ai-runs) describes. A GPU request never falls back, and a
TotalSegmentator report that shows CPU execution after one is rejected.

`scripts/check_gpu.py` writes a proof file, which [`/api/health`](API.md#system-routes) reports
without loading PyTorch.

The API process never imports PyTorch. Before it runs the model, a `segment` job checks its device
in a short-lived child, `python -P -m scan3d.segmentation`, from the job's interpreter, and no
answer within 5 minutes fails the job. A server without AI packages still serves the viewer and
direct editing.

### The nnInteractive worker

The first prediction starts `python -P -m scan3d.interactive_worker` from the job's interpreter. It
keeps the model and image warm between Apply actions and exchanges newline-delimited JSON over an
inherited socket pair. It is a separate process so a GPU driver fault fails one job, not the server,
and because only process exit returns all GPU memory.

- **Cancellation** is cooperative first. After 10 seconds its process group is killed.
- **Failure.** A crash, a GPU or model failure, or 600 seconds without progress
  (`SCAN3D_NNINTERACTIVE_STALL_SECONDS`) fails that job only. The next prediction starts a fresh
  worker.
- **Restore.** A request may name the stored result of its first Apply steps. If its hash and the
  worker's model, card and build match, a cold worker loads it and registers those marks with no
  forward pass; otherwise it replays from the original mask
  ([API.md](API.md#what-a-run-records)). An older worker ignores the field, so the protocol stays 1.
- **Exit.** The worker exits before a `segment` job, at shutdown, if the API process dies, and when
  a request names another [inference path](#inference-paths). The next worker starts only after
  that exit, so one inference process exists across all GPUs. The job reports
  `Switching the AI worker to <label>`.
- **VoxTell** loads in the same worker at the first description and stays loaded until a run fails
  or is cancelled or the worker exits. Its network waits in main memory and moves to the worker's
  card only for each pass. If the card runs out of memory, the pass runs once more with its sums in
  main memory.
- **The text encoder**, for a description outside VoxTell's phrase bank, runs on the CPU only. It
  loads for each new description and is freed at once. The worker process keeps the vectors it
  made, even after VoxTell is released.

The models are pinned. nnInteractive's checkpoint, and every VoxTell and text encoder file, is
checked against its pinned hash before it loads. Requests never download them, and VoxTell runs
with Hugging Face's libraries offline.

### Inference paths

A PyTorch build drives one vendor's GPUs, so with two vendors' cards a choice of card is a choice
of interpreter. An inference path is that pair: an interpreter and a device.
`scan3d/inference_paths.py` holds the rules, [API.md](API.md#inference-paths) has the rows, requests
and refusals, and [INSTALL.md](INSTALL.md#add-a-second-gpu) adds a path.

- **`default`** is the API's own interpreter with `SCAN3D_DEVICE` and the proof in
  `SCAN3D_GPU_PROOF`. It is implicit and always available: a stale proof earns a caution and blocks
  nothing.
- **An added path** is one proof file, `<SCAN3D_INFERENCE_PATH_DIR>/<id>.json`, written by
  `scripts/check_gpu.py --path ID` from inside that interpreter. The file is the whole
  registration, so adding one needs no restart, and moving it out removes the path.

**Discovery.** `rows()` reads the folder on every call, with no PyTorch and no child process, so
opening a panel never touches a busy card. `available` never means a scan will fit: the device
check at job start is the live authority.

**Frozen at enqueue, checked at execution.**

- `binding()` refuses an unknown or unavailable path with no job row. The job stores
  `{id, label, identity}` at its top level, and `require()` compares that identity with the current
  proof as the job starts.
- An added path never re-routes: a job runs on its card or fails naming it.
- `InferencePath.confirm` must see the proven card and build, before TotalSegmentator starts and
  after an nnInteractive prediction, where a mismatch keeps no result.

**Cache identity.** An added path's `device_request` becomes `<id>|<device>|<gpu_name>`, so a run on
another card never reuses a saved result. The default path passes nothing new, so adding or
removing a path leaves its key alone.

**Environment.** A child of an added path takes its environment only from
`InferencePath.environment()`, which withholds the variables listed in
[CONFIGURATION.md](CONFIGURATION.md#ai-compute). Children of `default` inherit the API's untouched.
Discovery requires the API's engine versions on every path, so weights, the task catalog and the
version recorded in a DICOM SEG stay true.

## Corrections

A review session binds a case, a base revision and one target structure. Its method is fixed when
it starts:

- **Direct** edits (paint, erase, 3D scissors) are deterministic, run on the CPU lane, and replay in
  order from the immutable source mask.
- **nnInteractive** takes include and exclude prompts on the GPU lane: points in RAS, and boxes,
  scribbles and lassos on native slices. It can also refine a whole mask, and take a description in
  words, which VoxTell finds in the whole scan.

Upstream's refinement resets every prompt channel, so the adapter registers the draft's marks again
after it, and they keep guiding later runs. Its random sampling has a fixed seed of its own, and each
Apply step also seeds NumPy's generator from the draft and the step's place, then restores it.

**Descriptions.** Each is an Apply step of its own, and the pending marks before, between or after
descriptions make one step per run of marks. VoxTell reads the scan's own voxels reordered and
flipped to RAS, and its mask returns to the native grid with nothing resampled. The mask joins the
working mask (Include) or leaves it (Exclude), and enters nnInteractive as a new initial mask with
no forward pass. The earlier marks are then registered again, as after a refinement.

The typed text can hold patient details. It is kept only in the draft's prompts, the job payload,
the candidate record (`prompts_snapshot` and `provenance.prompts`) and the saved revision's
`operation.prompts` and `operation.runtime.prompts`. It is never in a URL, job stages, 400 or job
error messages, logs, file names or exports.

Prompts autosave and never run inference. **Apply** queues one job for all pending marks and
produces an immutable candidate, `review-<session>-<generation>`. It works on the read-only image,
mask and frame routes and never appears in revision history.

**One open draft per target.** The create route returns an open draft for the same revision,
structure and method rather than start a second. A save replaces the whole prompt list, so a page
with unsaved changes refuses a draft that holds work, and a run that opened a draft stops there,
because its marks have not been seen.

Generation checks never read the account, so a stale page gets 409 across accounts as across tabs.
A draft stays on the card of its first published result unless re-run with `replay: true`, so a
saved correction ran on one card. [API.md](API.md#choosing-a-path) has the rules.

**Relationships** define who owns overlapping voxels. Display groups, names and geometric
intersection never authorize a removal. [API.md](API.md#segment-relationships) has the rules.

**Save** needs a current candidate that changes masks or relationships, with the base revision
still active. It rechecks the hashes of the image and every affected mask, then commits one
`corrected` revision with the session in one transaction. The operation record keeps the ordered
prompts, hashes, model identity and per-mask changes.

## Measurements and surfaces

Each new revision measures its masks, builds missing surfaces and commits. Results are cached, so a
correction rebuilds only what changed.

- **Volume** is the nonzero voxel count times `|det(affine[:3,:3])|`, divided by 1000 for mL.
- **QC** flags disconnected components and masks that touch the scan boundary.
- **Surfaces.** `surfaces.py` contours masks with VTK through the full affine into quantized GLBs
  with gzip siblings.
- **Print files.** `print_meshes.py` runs VTK's surface nets once over a label map painted in rank
  order, so touching segments share one boundary. It smooths in voxel space scaled by each axis's
  length, then maps vertices through the full affine to LPS mm. `print_exports.py` runs it as the
  `print_file_export` job and keeps the file in the case folder ([API.md](API.md#3d-print-file)).

## Coronary analysis

Research use only. A `coronary_analysis` job (`scan3d/coronary.py`) on the CPU lane:

1. Loads the lumen, aorta and myocardium masks of a saved revision on its CT grid, never resampled.
2. Finds one root per patch where the lumen meets the aorta, plus any clicked ostium points. A
   clicked point more than 5 mm from the aorta, partway along lumen an aortic root already reaches,
   fails the job: it would split that vessel. A point where a vessel starts is kept, since lumen
   that only touches an aortic tree is in the same component.
3. Traces centrelines by TEASAR on the lumen's voxel graph in RAS mm (`vessel_geometry.py`). Lumen
   within 1.5 mm of the aorta never starts a trace, and a path's root end is covered like a blunt
   tip, so the rim of the face where the aorta cuts a coronary is not traced as stub branches. The
   trade-off: a side branch about 1 mm across leaving within about 1.5 mm of the aortic face can be
   lost (9 of 288 synthetic cases). An end branch under 8 mm that runs under 2.25 of its widths
   out of its parent is a side branch the mask clipped, and is pruned unless it is a root's or the
   junction's last branch or ends at a gap. Its near-trunk width would take a trunk's share of the
   flow; pruned, the other outlets share that flow, so FFR beyond reads a little low.
4. Measures area every 0.5 mm from the voxels each station owns, averaged over 1 mm. Stations whose
   cells take a pruned stub's lumen are stub zones.
5. With `lumen_width` `ct`, the default, corrects how thick the mask draws the vessels
   (`lumen_ct.py`): the mask keeps each station's width relative to its neighbours, and the CT
   gives the offset. See [Lumen width from the CT](#lumen-width-from-the-ct).
6. Fits a reference diameter, finds lesions and solves steady hyperaemic pressure in a reduced-order
   model (`ffr_physics.py`). Ostium, tip and junction zones are held at the nearest trusted area,
   with spur runs that touch them; an isolated spur run is a throat and is kept. A branch with no
   trusted station takes its reference area. Runs under 0.7 of the reference less than 1 mm apart
   are one lesion. Solves 16 more times, each corner of lumen ± half a voxel, resting flow ±25%,
   TCRI and flow-split exponent, for each FFR's band.
7. Applies the reading rules and writes `result.json`, then `complete.json`. Lesions whose reference
   diameter at the throat is under 1.8 mm are not listed, but their loss stays in the solve.

Pruned stubs in steps 3 to 6:

- A stub's lumen pulls the vessel it leaves into its mouth, so recentring runs again without it.
  Only the stations this moves take the new path, so the rest of the tree keeps its stations.
- A stub zone counts the stub's lumen as well as the vessel's, so its area is capped at the
  reference, not replaced, and a narrowing beside the mouth stays in the solve.
- A lesion needs a station whose area is not a copy. One that runs into a vessel's end, which the
  solve takes as the end's taper, needs a trusted station: a stub zone there reads where the mask
  stops.
- A mask break can leave a vessel's near side as a short end, a stub by shape. So an end is also a
  gap when a rootless piece of 5 mm³ or more lies within 8.5 mm of it, inside 35° of its heading,
  taken before the end's last two radii.

The folder's key covers the code, image, masks and inputs, so a revision with the same masks reuses
it, and each read checks it again. It sits in the case folder, so backups keep it and Clear caches
does not remove it. [API.md](API.md#coronary-analysis) has the routes and the result.

### Lumen width from the CT

Two masks of one scan draw the same vessels a few tenths of a millimetre apart in width, by an
amount that is nearly constant over a scan and differs between models. That moves FFR more than the
physics does. Step 5 keeps the mask's widths and reads that offset from the CT:

- The CT is read through the full affine on 32 rays across each station, from a centre moved onto
  the lumen. Only the part of the volume within 7.5 mm of the stations is loaded.
- A ray's edge is where it falls halfway from the station's centre HU to the ray's own background,
  taken no lower than 0 HU. The wall is soft tissue and thinner than the blur, so against the fat
  or lung beyond it the edge would read wide. No lumen HU is carried between stations. A ray is
  left out when its background is nearly as bright as the centre (a chamber, a vein, another
  branch) or it lies near values 150 HU above the centre (calcium, a stent), which marks the
  station `calcium`.
- The blur comes from the 25-75% edge width of stations 3 mm or wider, or is taken as 1.06 mm
  with fewer than five. A table for a blurred disc turns each half-height radius into the
  lumen's. That edge includes the vessel wall, so the blur is not exactly the scan's point spread.
- A station is read when blur leaves its centre at 0.7 of the lumen's contrast or more (a diameter
  of about 1.5 times the blur's full width at half maximum), three rays in four were kept, none
  met calcium, and it is not a junction, spur, stub or contact station. A vessel traced as two
  branches is contact lumen: read, each branch would be given the whole vessel's width.
- The scan's offset is the median of CT minus mask diameter over the stations read. Each station
  moves by the median over those within 7.5 mm on its branch, pulled towards the scan's where they
  are fewer than 16, and keeps at least half the mask's diameter. A negative scan offset counts
  as 0 for that pull, so a stretch the CT could not read is not thinned.
- With fewer than 20 stations read, or an offset beyond 1 mm, nothing is corrected and a flag says
  so.

Limits:

- A narrowing keeps the mask's shape. Where a model under-draws a narrowing, so does the result.
- The scan's blur along the vessel is as long as a narrowing under about 5 mm, which reads wide.
- The absolute width rests on the half-height edge of vessels of about 1.5 mm and more. It has not
  been checked against a known true width on a real scan.
- That edge is taken against soft tissue, which suits a wall of about 0.5 mm. On phantoms a vessel
  in fat reads 0.3 mm thin with no wall and 0.2 mm wide with a 1 mm wall. One in muscle reads
  about 0.2 mm thin, and 0.3 mm at a 200 HU lumen, whatever the mask. So the offset is not only
  the mask's error, and two masks that agree do not show the width is right.
- Only calcium or metal 150 HU above the lumen is marked. Thinner or fainter calcium along 10 mm
  or more reads about 0.3 mm wide, unmarked.
- A vessel lying in the slice plane on slices of about 0.6 mm or thicker can be traced as two
  branches. The contact flag shows it, and FFR beyond is unreliable with either width.

## Measurement reports

Research use only. A report (`scan3d/reports.py`) is a recipe of TotalSegmentator tasks and a
`report` job on the CPU lane that measures a saved revision's masks with TotalSegmentator's own
report code. A corrected mask therefore gives corrected numbers. Adding a report is one
`Definition` in its own module, registered in `reports._definitions`, and one function in
`report_worker.WORKERS`. The reports are the aorta, the pulmonary arteries, spine fractures and
body stats.

1. A definition names its needs, each a structure `task:label` with whether it is required, and its
   recipe tasks. A need is present, missing (its task never ran on this revision's line of
   `segmentation_runs`, or a same-named segment of a task run after it may have replaced its mask)
   or not found. `any_of` names needs of which one is enough; all of them count as required until
   one is present. With `any_of_title`, the status shows them as one row, as the spine's 24 bodies.
2. `POST .../segment` queues one `segment` job of the missing tasks. When it commits its revision,
   `Service._queue_report` queues the report there; a refusal leaves the segmentation done.
   `reports.spare` first leaves out new structures the report does not read whose name another
   task's segment already has, unless the revision holds their ID, so a recipe keeps other tasks'
   masks, corrected ones included, that it does not measure.
3. The job runs `python -P -m scan3d.report_worker` with `MPLBACKEND=Agg`, so the API process never
   imports upstream's report code or the PyTorch it pulls in. Its scratch is `work-<job>/` beside the
   result folders and goes when the job ends, or at the next start after a hard stop. Cancelling
   stops the child.
4. Each worker crops the CT and masks to the measured vessel (the aorta or the pulmonary artery)
   plus 30 mm on the CT's own voxel lattice and writes them under upstream's file names, with empty
   masks for names the revision lacks. It then calls upstream's functions in upstream's order, so
   the numbers are upstream's for the same masks. A test runs upstream's own generator on the same
   folders and compares, for each report. The spine worker instead crops to the bodies plus 45 mm
   front-back and head-foot and 10 mm left-right, builds upstream's label volume in memory and
   calls `VertebraeProcessor` as its command does; its test compares with upstream's
   `get_verte_height` on the uncropped scan. A body touching the scan's edge still touches the crop's,
   and each crop edge sits an even number of voxels inside the scan's, as upstream rounds a half
   slice to the even one.
5. Differences from upstream's command: no contrast phase model (it needs xgboost); a median
   aorta value under 100 HU counts as native. No 3D previews, HTML page or page frame around the
   curved view, which need a display server and wkhtmltoimage. The pulmonary report likewise
   skips its 3D previews and HTML page. The spine report has no contrast phase model, so the result
   carries all three density thresholds, and no front page; its picture is drawn at 200 dpi, not
   600, with upstream's slice numbers of the whole scan. No usage statistics are sent.
6. Upstream's landmark points are mapped through its grid's affine to RAS mm. Each landmark's outline
   is its cut plane's voxels projected into the plane, filled and cut by 72 rays from the centre.
7. Body stats has no needs or recipe and reads a CT or an MR. Its worker calls upstream's
   `get_body_stats` generator (the CNN) on the CPU, and first refuses when a model fold is missing,
   so a job never downloads. Its key also covers the model's files and the monai and torch versions.
   No hash pins those files, so the worker loads them as data only, where upstream's loader would fall
   back to running code from a file that asks for it, and the job fails on such a file.

Sheared grids are refused, because upstream measures with per-axis voxel spacings. The folder's key
covers the report code (`reports.py`, `report_worker.py` and the report's own module), the image,
its grid, the masks and the versions of TotalSegmentator and the
numeric libraries. It sits in
the case folder, so Trash, Delete forever and backups treat it as they treat coronary results, and
Clear caches does not remove it. [API.md](API.md#measurement-reports) has the routes and the result.

## Lesion search

Research use only. LesionLink (arXiv:2612.26666) finds candidate lesions with tools and matches each
written finding to one. Its code is not released. This is a separate implementation of that idea with
rules in place of the language model, and reproduces none of its results. A `lesion_search` job
(`scan3d/lesion_search.py`):

1. Reads each source's mask: the installed TotalSegmentator lesion tasks through the same cached
   inference as **Segment**, VoxTell in the review worker, and the revision's segments whose names
   say lesion. A source that fails or is not installed is listed as such, and the rest go on.
2. Splits each mask into marks of voxels that share a face, as **Refine** does, so a row is the piece
   its keep and remove component would take. Marks from different sources are one candidate when they
   overlap by more than half of their union, or when half of the smaller lies in the larger. A large
   mark over several of another source's stays apart, so it hides none. The size shown is one
   source's own, the middle one by volume, never a union's.
3. Places each candidate in the revision's organs, then in those segmented for the search. The share
   inside an organ counts, or that of a 3 mm shell, because an organ mask can leave the lesion out.
4. Reads the text for size, place, side, rank ("the larger of two"), density, HU and vertebral level.
   Words it does not understand are listed.
5. Checks every fact against every candidate and sorts them. A match is strong only when a size or
   rank and a place are stated and everything fits. A fact that does not fit makes it weak. Nothing
   is left out for ranking low.

Rules that matter:

- Geometry is in patient RAS millimetres through the full affine. Array axes only pick the acquired
  slices.
- The side comes from a paired organ, or else from the spine's own midline at that level. The
  scanner's x = 0 is not the midline, and its x axis is not the patient's left to right in a rolled body.
  The three pairs of kidneys, hips, femurs, scapulae, clavicles or ribs nearest the lesion's level tell the
  roll. A pair counts when neither side is twice as large as the other, and most of them must agree.
  - One pair can miss the roll by 15°, and two or three that agree by 10°. Where that could change the side,
    it is `midline` or unknown.
  - The exception is a roll of at most 7.5° that two or three pairs agree on. It is taken for a body that lies
    flat, because this doubt would cost such bodies a tenth of their sides. So in a body rolled by up to about
    20° whose organs hide the roll, a lesion near the midline can still get the wrong side.
  - Up to 15° the scanner's axis still gives the distance from the midline, because the organs of a person
    lying flat differ by that much too. If the two axes put the lesion on different sides, it is `midline` or
    unknown.
  - Beyond 15° the pairs' axis is used. The side is also unknown where the next check puts the lesion on
    the other side.
  - The liver, bowel, heart, sternum and other organs in front of the spine must lie in front of it by the
    pairs' left and right. In public CTs turned by 180°, TotalSegmentator itself took left for right, and
    only this shows it. It does not correct the organ's own name, or the side of a lesion inside that organ.
  - Without a spine, such a pair or an organ in front, the side is unknown and is not guessed. A search that
    may segment missing organs then runs TotalSegmentator's `total` task (`total_mr` on MRI).
- "The left lobe of the liver" means segments II to IV, which cross the midline. It is never a test
  on x, and "left" about the liver without a lobe is listed as not understood.
- An organ nobody segmented is `not_checked`, never absent. A search never downloads a model.
- VoxTell gets a fixed phrase from its own bank, never the typed words.
- A candidate opened for correction is an ordinary new-segment draft whose first mask is the
  candidate, so saved revisions never change.
- PANTHER's model score stays with PANTHER's own mark in a row and has no part in the match.
- A copy is told from a second opinion by where a saved segment came from, and equal voxels only confirm
  it. A model's segment names its task. A reader's is followed through its revisions to the search row or
  finding it was opened from, and is a copy of the models in that row. Two models that marked the same
  voxels are two sources. Where nothing was recorded, as for a segment drawn by hand or imported, one
  equal to the mark of a model that the search runs counts as that model's, and one equal to another
  saved segment, PANTHER's included, counts beside it.
- `marks.npz` is the record, and `mask-<rank>.nii.gz` only a copy of one mark. Before the copy is shown
  or opened as a draft it is compared with its mark, and written again if it differs. Each process
  compares a file once, and again when either file changes. Findings by organ use the same code.

The record and its files go with the case in Trash and Delete forever. A database trigger removes the
records even if an older build, which does not know the table, deletes the case.
[API.md](API.md#lesion-search) has the routes and the result.

## Findings by organ

Research use only. A `disease_findings` job (`scan3d/disease_findings.py`) runs Disease Foundation
(arXiv:2612.41372) on one CT:

1. Checks every file of the model against its pinned SHA-256, then the GPU. A CPU is refused.
2. Takes the organ masks from TotalSegmentator's `total` task, through the same cached inference as
   **Segment**.
3. Runs the model in a process of its own (`scan3d/disease_worker.py`), because PyTorch reads the memory
   setting it needs only as it starts. The review worker exits first. A failure ends the job, and no
   other device is tried.
4. Saves every finding with its score, and every mask on the scan's own grid.

Rules that matter:

- **License.** The model's code and weights are CC BY-NC-ND 4.0. They are run as downloaded, and none of
  that code may be added here, also not rewritten. `tests/fake_disease_foundation` only has the same
  function names.
- **Loading.** The model's code asks PyTorch for the loader that can run code from a file. The worker
  makes that `weights_only=True`.
- **Same answer again.** The model places its crops by the case's name, so every scan is given the same
  name.
- **Place.** The model returns masks without their position. The worker sends images of voxel positions
  through the model's own crop step to learn where each crop lies. Then each organ's mask goes there and
  back. If it overlaps itself by less than 0.8, or fits better one step to any side, that organ keeps
  its scores and gets no masks, with the reason.
- **What that check can miss.** An error smaller than the scan's own voxel, or the crop's if that is
  larger. On ten public scans, each organ was put 2 and 4 mm wrong on purpose along each axis. Every
  4 mm error was caught. Of the 2 mm ones 87 of 648 passed, all but one of them along 5 mm slices.
- **Sheared scans.** SimpleITK, which the model reads with, cannot hold a sheared grid. The worker
  resamples such a scan to a right-angled grid for the model, and puts the masks back on the scan's own.
  Both grids share the scan's first and last slice, so a voxel counts as outside only when it is more
  than a millionth of a voxel beyond them. Otherwise rounding alone could drop a whole end slice.

A run is its job's row and a folder, with no table of its own, so an older build opens the library as
before. Both go with the case in Trash and Delete forever.
[API.md](API.md#findings-by-organ) has the routes and the result.

## Geometry rules

- **Coordinates.** Every API point, seed and bound is patient RAS millimetres. Arrays keep
  nibabel's i, j, k order, and transport slabs are little-endian and i-fastest.
- **Affine.** Code uses the complete 4×4 matrix. Oblique and reflected grids are normal inputs.
  Brushes, display margins and surface distances use the affine metric.
- **Native drawings.** Prompts use a native axis, a slice index and continuous u, v voxel
  coordinates, whichever renderer produced them. A drawing gets that authority only when the whole
  viewport lies on one integer source plane. A patient-aligned rectangle on an oblique plane is
  never reinterpreted as a box.
- **Gestures.** A change of source, target, tool, camera or slice cancels an active gesture.
- **Authority.** No display raster, resampled preview or pooled union becomes a source mask or a
  measurement grid.
- **Other frames.** GLB world coordinates are metres, with scene = (−R, S, A) / 1000. Cornerstone
  and Slicer use LPS.
- **DICOM exchange.** SEG import and export prove that every source pixel maps to one integer
  native voxel, within 0.05 voxel per axis and 0.05 mm at every slice corner, and never resample.
- **Shear.** The viewer handles sheared affines, but the DICOM importer refuses a stack whose
  slices step off the slice normal by more than 0.05 mm. Gantry-tilted CT is rejected unless
  reconstructed onto a corrected grid.

## Viewer

Two viewers share one source and linked crosshairs: slice review (`CTReviewRail.vue`,
`CornerstoneCTView.vue`, `CornerstoneMPRView.vue`) and 3D (`ModelViewport.vue`,
`CornerstoneVolumeView.vue`).

### Source transport

The browser never parses DICOM. `LocalCTSession` hands `image-volume` gzip chunks to the CT worker,
which holds one CPU copy. A preview loads first, and the validated full volume replaces it.

Until then the viewer requests an exact frame through `review-frame` after 120 ms of idle. Preview
samples never supply the exact HU readout.

### Slice review and MPR

Cornerstone3D is the only 2D renderer, and it requires WebGL. An orthogonal source loads once into
a shared ImageVolume serving three orthographic viewports. Preview, sheared and over-budget sources
use stack viewports fed by worker-resliced frames.

Cornerstone's `setCamera` does not turn the planes that cut a slice out of the volume along with the
camera. `CornerstoneMPR` sets them on every camera change, so a pane always draws the slice that its
crosshair lines, probe, clicks and marks use.

### Native 3D: Cornerstone3D and vtk.js

Full orthogonal CT defaults to a `VOLUME_3D` viewport in Cornerstone's rendering engine, using
vtk.js ray casting. `acquireCornerstoneSource` gives each CT session one image volume, texture,
context and memory reservation, shared by MPR and 3D, because a separate renderer would hold a
second GPU copy of the CT.

- **Surfaces** load from quantized GLBs into vtk actors. Over a drawn CT, see-through surfaces are
  peeled into four depth-ordered layers, or two while the camera moves or memory is short, plus one
  weighted layer for faces beyond. The CT ray merges them by depth (`vtk-surface-layers.ts`), and
  opaque surfaces and the CT plane end it.
- **Drags.** While a rotate, pan or zoom drag lasts, Cornerstone lowers the sample count and
  render size to hold its target frame rate (its default); the frame after the drag is full
  quality. See-through layers reuse their buffers for the smaller tile.
- **Solid fallback.** Without WebGL 2 float targets, 13 texture units, the memory or a working
  merge, surfaces stay solid and the view says why. A failed merge holds until the viewer is
  rebuilt, and a tile size the memory refuses until the size changes.
- **Limit to segments** (masking) uses one cropped OR union of the chosen structures, built on the
  server, with an optional margin of 0–5 mm. Crops over the limit are pooled, which can grow a
  boundary by a grid cell. An empty, loading or failed mask hides CT rather than showing the wrong
  tissue.
- **Color segments** tints the CT before lighting from a label union, largest structure first.
- **Review** can show the CT volume. Masking there uses the saved revision, not the candidate;
  colouring and Cinematic heart stay off because they would follow it. While the reader
  marks on the CT plane, the crop plane on its axis moves to the slice to cut away the camera's
  side, because vtk.js volume shaders take six clipping planes.
- **All three** planes add a plane layer for each other native axis through the same point, in
  review too. Each is made on first use and keeps its raster and memory charge until the viewer is
  rebuilt, as the main plane does. One refused by memory or its slice limit hides only itself.
  While the reader marks on the CT plane, a clipping plane keeps only their side beyond it, as the
  cut does for the volume, and review clicks treat them as opaque.
- **Volume point** marches the click's ray on the CPU through the shared ImageVolume
  (`volume-ray.ts`), because vtk.js cannot pick a shared GPU volume. It samples trilinearly every
  half smallest spacing and takes the first sample where opacity, accumulated as vtk.js does,
  reaches 0.5, within the clipping, near and far planes and before opaque surfaces and CT planes.
  A mask hides samples by the shader's own nearest-voxel test on a one-bit CPU copy of its crop.
- **Volume point limits.** See-through surfaces neither stop nor dim it, and gradient opacity and
  lighting are not modelled.
- **Surface point** is refused when visible volume or a CT plane lies in front of it by more than
  the coarsest voxel spacing or 1 mm, whichever is larger.

Masking and colouring patch exact shader anchors through a factory local to one actor. That bridge
checks the installed versions (Cornerstone3D 5.29.8, vtk.js 36.4.1) and throws on a mismatch.
[DEVELOPMENT.md](DEVELOPMENT.md) has the rules for shader changes.

### Three.js renderer

Three.js loads lazily, for sheared grids, MRI and
[offline HTML](USER_GUIDE.md#portable-offline-html), which embeds only the chosen layers and makes
no network requests. `AnatomyScene` owns one WebGL context, the surfaces, a native CT plane and the
prompt markers.

Both renderers use the 31 default 3D Slicer presets plus a Cinematic heart preset, and they differ
from each other and from 3D Slicer. vtk.js draws one linear gradient-opacity ramp, so `uCT-Skull`,
whose curve falls and rises again, is not offered, exports refuse it, and Cornerstone refuses a
restored view that names it.

### Memory budget

`volume-memory-budget.ts` keeps one reservation ledger for all viewers and reserves before
allocating. Its figures are estimates, not measurements of driver memory. A request over the limit
fails before allocating, and the viewer explains it and offers Retry.

| Limit                             | Value                                         |
| --------------------------------- | --------------------------------------------- |
| All viewers, on the ledger        | 3 GiB, or 256 MiB with 4 GiB of RAM or less   |
| CT worker's copy                  | 512 MiB, or 128 MiB with 2 GiB of RAM or less |
| Source preview                    | 192 voxels per dimension                      |
| Selected masks in the worker      | 64 MiB for preview, 192 MiB for full          |
| Native CT plane, mask, label crop | 8 MiB each; a mask adds 1 MiB of bits         |
| Three.js CT and mask atlas        | 512 MiB                                       |
| MIP and MinIP slab                | 200 mm                                        |
| Native **Color segments**         | 64 structures                                 |

## Archive connectors

Both are optional. Orthanc is off unless `SCAN3D_ORTHANC_URL` is set and is reached only over its
REST API ([ORTHANC.md](ORTHANC.md)). A DICOMweb archive is off unless `SCAN3D_DICOMWEB_URL` is set
([ARCHIVES.md](ARCHIVES.md)).

- The backend holds the credentials. Identity fields travel in POST bodies, and connector responses
  use `Cache-Control: no-store`.
- An import binds an immutable snapshot of one series. A CPU job downloads it into staging and
  checks its DICOM identities, and Orthanc's file hashes, before publishing the originals.
  Interrupted transfers never resume automatically.
- The launch route finds the library's matching import, whoever made it, but creates nothing.

## DICOM SEG and other exchange

Each DICOM export is a CPU job whose kind names its delivery: through Orthanc (`orthanc_*`), to the
DICOMweb archive by STOW-RS (`archive_*`) or to a DICOM node by C-STORE (`direct_*`). A SEG file is
an `orthanc_export` and a view file a `view_file_export`. A file, an archived and a sent SEG of the
same masks are one instance.

**SEG export** turns chosen structures of a saved revision into one binary SEG instance. It never
changes the revision, and it reads source headers, never source pixels. A manifest pins the hashes
before any upload, and a ranked export resolves overlaps in that SEG only. A segment is automatic
only while its mask is the model's own write-once output file, the evidence the agreement report uses.

Orthanc keeps and sends the same bytes to allowlisted modality IDs, and a DICOMweb archive must
return every stored instance on read-back ([ORTHANC.md](ORTHANC.md#send-a-saved-segmentation-back),
[ARCHIVES.md](ARCHIVES.md#archive-results)).

**View export** turns one capture of the 3D view into a Secondary Capture series in the source
study. `orthanc_view_exports.py` subclasses the SEG manager. The instance is a picture with no frame
of reference, and nothing measures from it.

**Report export** puts a measurement report's page, drawn by `report_page.py`, and its curved view
or spine picture when it has one into one such series, by the view's delivery (`report_exports.py`).

**OsiriX ROI export** is a second format of SEG export, through Orthanc only. `osirix_roi.py` writes
one native brush report per source slice that a selected mask touches, and `osirix_roi_exports.py`
checks that they all land in the source study.

**SEG import** takes a local upload and needs no archive. It accepts only binary, uncompressed
segmentations on the exact native grid, after source-identity checks, and appends them as a new
unreviewed revision. Anything that would need thresholding or resampling is refused.

**Slicer exchange** exports a ZIP with the reference image, `segmentation.seg.nrrd` and a stable ID
mapping, and imports corrected segmentations after geometry and identity checks. A segment with
unchanged voxels keeps its saved mask file.

## Modalities

`SCAN3D_MODALITIES` lists what an installation offers, and the default is CT. `scan3d/modalities.py`
holds the adapters. Other modalities have none.

- **CT** means classic single-frame CT storage with one acquisition, phase and reconstruction per
  series. Enhanced or multi-frame and localizer series are refused.
- **MR** (`SCAN3D_MODALITIES=CT,MR`) is experimental and off by default, for one homogeneous static
  anatomical MR series or one complete static Enhanced MR instance. Values are `signal` units,
  never HU, and its task catalog is separate. Conversion uses `dcm2niix -m n -p n -l o -x i`, so
  sequences are never force-merged.

## Security boundaries

`SCAN3D_ALLOWED_HOSTS` restricts `Host` headers, and mutations from another browser origin are
refused. Files are written with umask 077, and public records omit filesystem paths. An inference
path's proof names an interpreter that the app will run, so protect its folder as the checkout.

**Sign-in.** `off` is allowed only on loopback, and the app refuses to start otherwise
([CONFIGURATION.md](CONFIGURATION.md#sign-in)). `SessionGate` in `scan3d/access.py` finds the route
the router will pick and applies its default-deny rule before the route reads a body, in both
modes. [API.md](API.md#access-rules) lists the rules, and
[DEVELOPMENT.md](DEVELOPMENT.md#project-rules) says how to add one.

- **One shared library.** Any account opens any case that exists and is not in Trash. A case route
  needs the case to exist, so no handler makes a folder for an ID that names none.
- **Admin rights are checked again under the write lock**, by `Store.purge_case` and by each People
  change in `Accounts`. The last active admin cannot be demoted or disabled, and nobody changes
  their own role or disables themselves.
- **Owners.** An owner row records who added a case, shown as "Added by". Work with nobody signed
  in goes to the oldest admin not disabled, as does a case with no owner when an account is added
  or at startup in password mode.

**Sessions and passwords.** Only the SHA-256 of a session token is stored. Passwords use scrypt,
with n=2^17, r=8 and p=1. `last_seen` records each sign-in, set-password and session slide, because
session rows go at sign-out.

**One-time links** ([API.md](API.md#people-routes)). `one_time_codes` keeps only the SHA-256 of each
code, at most one per person. Disabling or demoting the maker deletes their links in the same
transaction. Redeeming uses sign-in's hashing slots under a throttle key of its own, and checks the
link again under the write lock.

The server knows no public address, so the admin's page builds the link from its own, with the code
in the fragment, which no request, log or Referer carries. The page that opens it removes the code
from the address before any request and sends it only in the redeem body.

**Open tabs.** Each session read, every 60 seconds and on focus, also reads the open case. A tab
closes the case only on `Case not found`, never on a lost connection or a server error.

**Audit.** `audit_events` is append-only, enforced by triggers. Rows hold IDs and counts, never a
label, search term or typed username. A row means a request was allowed to start, and a failed write
fails the request. The actions are:

- Sessions: `session.sign_in`, `session.sign_in_failed`, `session.sign_out`,
  `session.sign_out_others`, and `user.link_used` with `session.sign_in` when a link sets a password
- People, each written with the change and the person as target: `user.invite`, `user.invite_link`,
  `user.reset_link`, `user.make_admin`, `user.make_member`, `user.archive_on`, `user.archive_off`,
  `user.disable`, `user.enable`, `user.sign_out_everywhere`
- Administration: `user.add`, `user.password`, `case.adopt`, `license.change`, `cache.clear`
- Cases: `case.import`, `case.open` (once per session and case), `case.rename`,
  `case.purge_password_failed`, and `case.trash`, `case.restore` and `case.purge`, each written with
  the change
- Archive and export: `archive.query`, `archive.launch`, `export.slicer`, `export.html`,
  `export.seg`, `export.seg_file`, `export.view`, `export.view_file`, `export.report`,
  `export.report_file`, `export.print`, `export.print_file`, `export.lesions`
- Lesion search: `lesion.search`, `lesion.verdict`
- Findings by organ: `findings.run`

**Network.** 3DScan runs no DICOM listener and sends no scan to a model or license host. It makes
only these outbound connections:

- Orthanc's REST API, when `SCAN3D_ORTHANC_URL` is set
- the DICOMweb archive by QIDO-RS and WADO-RS, and STOW-RS unless `SCAN3D_DICOMWEB_STORE=false`,
  when `SCAN3D_DICOMWEB_URL` is set
- DICOM nodes by C-STORE, and C-ECHO from `scan3d archive-check`, when
  `SCAN3D_DICOM_DESTINATIONS_FILE` is set
- TotalSegmentator's license check when a key is saved, and its weight download the first time a
  task runs
- the nnInteractive, nnU-Net, VoxTell, text encoder and Disease Foundation model downloads, only when
  `scripts/download_interactive_model.py` or `scripts/download_segmentation_model.py` runs

DICOM sends are unencrypted unless a destination sets `tls`, and Orthanc and DICOMweb traffic is
unencrypted on an http URL. DICOMweb credentials need https unless the archive is on this machine,
and search terms reach the archive's own logs.

## Known limitations

- A case in Trash keeps its disk space until Delete forever, and importing it again from an archive
  makes a second copy.
- Delete forever is an ordinary file delete, not secure erasure. Backups, archives, nodes sent to
  and browser caches keep their copies, and restoring an older backup brings the case back.
- A revision records no reviewer and a review status no author, and the audit log has no viewer.
- The service does not scale out. [INSTALL.md](INSTALL.md#what-is-not-supported) lists unsupported
  platforms and setups, and [Choosing how AI runs](INSTALL.md#choosing-how-ai-runs) the untested
  GPU routes.
- Native 3D surfaces cast no shadows into the volume.
