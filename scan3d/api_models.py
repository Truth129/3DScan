"""Request bodies; unknown fields and non-finite numbers are rejected."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, TypeAdapter, model_validator

from .acquisition import CardiacPhase, StudyProfile
from .inference_paths import ID_PATTERN
from .orthanc_models import DicomUID, Digest, OrthancID


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class SignIn(Input):
    # Bounded by the 4 KiB body limit in `api.same_origin`, so a name of any length just fails.
    username: str
    password: SecretStr
    shared_device: bool = Field(False, strict=True)


class Redeem(Input):
    # Never echoed: `api.safe_validation_error` answers a malformed body without either.
    code: SecretStr
    password: SecretStr
    shared_device: bool = Field(False, strict=True)


class NewPerson(Input):
    # Checked in `Accounts.invite` by the rules `scan3d users add` uses.
    username: str
    display_name: str | None = None
    role: Literal["admin", "member"] = "member"


class PersonRole(Input):
    role: Literal["admin", "member"]


class PersonArchive(Input):
    archive_access: bool = Field(strict=True)


class ImportLocal(Input):
    path: str
    label: str | None = Field(None, max_length=128)


class ImportStart(Input):
    label: str | None = Field(None, max_length=128)
    total_files: int = Field(ge=1, le=100_000)
    total_bytes: int = Field(ge=0)


class ImportPart(Input):
    path: str = Field(min_length=1, max_length=1024)
    offset: int = Field(ge=0)
    size: int = Field(ge=0)


import_manifest = TypeAdapter(list[ImportPart])


class OrthancQuery(Input):
    patient_id: str | None = Field(None, max_length=256)
    patient_name: str | None = Field(None, max_length=256)
    accession_number: str | None = Field(None, max_length=256)
    study_date: str | None = Field(None, max_length=256)
    offset: int = Field(0, ge=0, le=1_000_000)
    limit: int = Field(25, ge=1, le=50)


def study_query(body: OrthancQuery) -> dict:
    """The search terms filled in, as the DICOM attributes an archive matches."""
    names = {"patient_id": "PatientID", "patient_name": "PatientName", "accession_number": "AccessionNumber", "study_date": "StudyDate"}
    return {tag: value.strip() for name, tag in names.items() if (value := getattr(body, name)) and value.strip()}


# DICOMweb archives are addressed by UID, which travels in request bodies, never in paths.
class ArchiveStudy(Input):
    study_uid: DicomUID


class ArchiveSeries(ArchiveStudy):
    series_uid: DicomUID
    snapshot: Digest


class ArchiveImport(ArchiveSeries):
    label: str | None = Field(None, max_length=128)
    # A fresh copy beside a completed import of the same snapshot.
    reimport: bool = Field(False, strict=True)


class ArchiveLaunch(ArchiveStudy):
    series_uid: DicomUID
    source_key: Digest


class OrthancImport(Input):
    series_id: str = Field(pattern=r"^[0-9a-f]{8}(?:-[0-9a-f]{8}){4}$")
    snapshot: str = Field(pattern=r"^[0-9a-f]{64}$")
    label: str | None = Field(None, max_length=128)


class OrthancAddSeries(Input):
    series_id: str = Field(pattern=r"^[0-9a-f]{8}(?:-[0-9a-f]{8}){4}$")
    snapshot: str = Field(pattern=r"^[0-9a-f]{64}$")


class OrthancLaunch(Input):
    series_id: OrthancID
    source_key: Digest


class DicomSegExport(Input):
    structure_ids: list[Annotated[str, Field(strict=True, min_length=1, max_length=200)]] | None = Field(None, min_length=1, max_length=1000)
    destination: str | None = Field(None, strict=True, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    resend: bool = Field(False, strict=True)
    overlap_priority: list[Annotated[str, Field(strict=True, min_length=1, max_length=200)]] | None = Field(None, min_length=2, max_length=1000)
    # "orthanc" archives or sends through the case's archive; "direct" sends with C-STORE from here.
    delivery: Literal["orthanc", "file", "direct"] = "orthanc"
    format: Literal["seg", "osirix_roi"] = "seg"


class PrintSegment(Input):
    id: str = Field(strict=True, min_length=1, max_length=200)
    # A slicer's filament slot, as Bambu Studio numbers them with up to four AMS units.
    filament: int = Field(1, strict=True, ge=1, le=16)


class PrintExport(Input):
    format: Literal["3mf", "stl_zip", "stl"]
    smoothing: Literal["none", "light", "strong"]
    resolve_overlaps: bool = Field(True, strict=True)
    # In overlap rank, highest first.
    structures: list[PrintSegment] = Field(min_length=1, max_length=1000)

    @model_validator(mode="after")
    def distinct(self):
        if len({item.id for item in self.structures}) != len(self.structures):
            raise ValueError("Choose each segment once")
        return self


class Process(Input):
    series_uid: str
    profile: StudyProfile = "chest_abdomen"
    phase: str = Field(min_length=1, max_length=80)
    cardiac_phase: CardiacPhase | None = None
    rr_percent: float | None = Field(default=None, ge=0, le=100, strict=True)
    expected_active_revision_id: str | None = None


class Segment(Input):
    revision_id: str
    task: str | None = Field(default=None, min_length=1, max_length=80)
    robust_crop: bool = False
    body_seg: bool = False
    remove_small_blobs: bool = False
    high_order_resampling: bool = False
    inference_path: str | None = Field(default=None, max_length=32, pattern=ID_PATTERN)


class TotalSegmentatorLicense(Input):
    license_key: SecretStr = Field(max_length=128)


class Operation(Input):
    type: Literal["keep_component", "remove_component", "keep_region", "erase_region"]
    seed_ras: tuple[float, float, float] | None = None
    bounds_ras: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None

    @model_validator(mode="after")
    def valid_operation(self):
        if self.type.endswith("component") and self.seed_ras is None:
            raise ValueError("A patient-space seed is required")
        if self.type.endswith("region"):
            if self.bounds_ras is None or any(a >= b for a, b in zip(*self.bounds_ras)):
                raise ValueError("Bounds must have positive extent on all three axes")
        return self


class Refine(Input):
    revision_id: str
    structure_id: str
    operation: Operation


class GrowBranch(Input):
    revision_id: str
    structure_id: str
    point_ras: tuple[float, float, float]
    threshold: Literal[0.1, 0.05] = 0.1


class Activate(Input):
    revision_id: str
    expected_active_revision_id: str | None = None


class CoronaryInput(Input):
    """Structure IDs from the revision and the patient's numbers. Rules across fields are `coronary._prepare`'s, so they answer 400."""

    lumen: str = Field(min_length=1, max_length=200)
    aorta: str | None = Field(None, min_length=1, max_length=200)
    myocardium: str | None = Field(None, min_length=1, max_length=200)
    lv_mass: float | None = Field(None, ge=20, le=1000)  # g
    sbp: float | None = Field(None, ge=60, le=300)  # mmHg
    dbp: float | None = Field(None, ge=20, le=200)
    heart_rate: float | None = Field(None, ge=20, le=250)  # bpm; recorded only
    share: float | None = Field(None, gt=0, le=1)  # of whole-heart flow, into the trees solved
    ostia: list[tuple[float, float, float]] = Field(default_factory=list, max_length=4)  # RAS mm
    lumen_width: Literal["ct", "mask"] = "ct"  # the lumen mask's widths corrected from the CT values, or as the mask draws them


class ReportStart(Input):
    """Empty: a report reads the revision's masks by their source task, so there is nothing to choose."""


class ReportDicomExport(Input):
    destination: str | None = Field(None, strict=True, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    resend: bool = Field(False, strict=True)
    # "orthanc" archives or sends through the case's archive; "direct" sends with C-STORE from here.
    delivery: Literal["orthanc", "direct"] = "orthanc"


class ReportSegment(Input):
    inference_path: str | None = Field(default=None, max_length=32, pattern=ID_PATTERN)


class CaseRename(Input):
    label: str = Field(max_length=128)


class Purge(Input):
    # Never echoed: `api.safe_validation_error` answers a malformed body without it.
    password: SecretStr | None = None
    confirm: bool = Field(False, strict=True)


class Review(Input):
    review_status: Literal["unreviewed", "reviewed", "corrected"]


class InteractivePrompt(Input):
    id: str = Field(min_length=1, max_length=80)
    kind: Literal["point"] = "point"
    ras: tuple[float, float, float]
    include: bool


class InteractiveDrawing(Input):
    id: str = Field(min_length=1, max_length=80)
    include: bool
    axis: int = Field(ge=0, le=2)
    index: int = Field(ge=0)
    vertices: list[tuple[float, float]] = Field(min_length=2, max_length=2048)


class InteractiveBox(InteractiveDrawing):
    kind: Literal["bbox"]
    vertices: list[tuple[float, float]] = Field(min_length=2, max_length=2)


class InteractiveScribble(InteractiveDrawing):
    kind: Literal["scribble"]
    radius_mm: float = Field(default=3, ge=0.5, le=30)


class InteractiveLasso(InteractiveDrawing):
    kind: Literal["lasso"]
    vertices: list[tuple[float, float]] = Field(min_length=3, max_length=2048)


class InteractiveScissors(Input):
    id: str = Field(min_length=1, max_length=80)
    kind: Literal["scissors"]
    include: Literal[False] = False
    operation: Literal["erase_inside", "erase_outside"]
    shape: Literal["freehand", "rectangle", "circle"]
    vertices: list[tuple[float, float]] = Field(min_length=3, max_length=2048)
    ras_to_clip: tuple[
        tuple[float, float, float, float], tuple[float, float, float, float], tuple[float, float, float, float], tuple[float, float, float, float]
    ]


class InteractiveText(Input):
    """A description of a structure for VoxTell to find in the whole scan.

    Its length and spacing are checked in `interactive_prompts`, as a 400 that says what is wrong
    without repeating the text, which can hold patient details.
    """

    id: str = Field(min_length=1, max_length=80)
    kind: Literal["text"]
    include: bool
    text: str


class InteractiveTextQuery(Input):
    """A typed fragment to suggest phrases for. In a body, as a URL can reach a proxy's access log.

    Its length is checked in the route, as a 400 that does not repeat the text.
    """

    q: str


class InteractiveOptions(Input):
    autozoom: bool = True
    start_empty: bool = False


class InteractiveRelationship(Input):
    kind: Literal["independent", "subregion", "subdivision"] = "independent"
    parent_id: str | None = Field(default=None, max_length=256)
    exclusive_with: list[str] = Field(default_factory=list, max_length=128)


class InteractiveCreate(Input):
    revision_id: str
    structure_id: str
    relationship: InteractiveRelationship | None = None
    method: Literal["direct", "nninteractive"] = "nninteractive"


class InteractiveNewStructure(Input):
    revision_id: str
    name: str = Field(min_length=1, max_length=128)
    group: str = Field(default="Custom", min_length=1, max_length=64)
    color: str = Field(default="#e3a35d", pattern=r"^#[a-fA-F0-9]{6}$")
    relationship: InteractiveRelationship | None = None
    method: Literal["direct", "nninteractive"] = "nninteractive"


class InteractiveUpdate(Input):
    expected_generation: int = Field(ge=0)
    prompts: list[InteractivePrompt | InteractiveBox | InteractiveScribble | InteractiveLasso | InteractiveScissors | InteractiveText] = Field(max_length=128)
    options: InteractiveOptions | None = None
    relationship: InteractiveRelationship | None = None


class InteractiveGeneration(Input):
    generation: int = Field(ge=0)


class InteractivePredict(InteractiveGeneration):
    full_refine: bool = False
    inference_path: str | None = Field(default=None, max_length=32, pattern=ID_PATTERN)
    replay: bool = False
    polarity_guard: bool = False


class InteractiveDiscard(Input):
    expected_generation: int = Field(ge=0)


class LesionSearch(Input):
    revision_id: str
    # The route bounds it, because a schema refusal would repeat the typed text.
    text: str
    sources: list[str] | None = Field(None, max_length=64)
    anatomy: bool = True
    inference_path: str | None = Field(default=None, max_length=32, pattern=ID_PATTERN)


class LesionDraft(Input):
    revision_id: str
    method: Literal["nninteractive", "direct"] = "nninteractive"


class LesionVerdict(Input):
    """Which candidate was right, that none was, or, with a null outcome, that the verdict is withdrawn."""

    outcome: Literal["candidate", "none"] | None
    rank: int | None = Field(None, ge=1)
    point_ras: list[float] | None = Field(None, min_length=3, max_length=3)
