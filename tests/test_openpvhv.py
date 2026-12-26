"""OpenPVHV: its liver crop, its geometry, its failures and its identity; no model runs."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import nibabel as nib
import numpy as np
import pytest

from scan3d import liver_crop, nnunet_models, nnunet_worker, segmentation, structure_groups
from scan3d.segmentation_options import normalize_options, segmentation_catalog, task_ids
from scripts import download_segmentation_model as download

MODEL = nnunet_models.MODELS["openpvhv"]
FINDER = nnunet_models.MODELS[MODEL.crop]
# In HU. The stand-in networks know tissue by these alone.
AIR, LIVER, PORTAL, HEPATIC = -1000, 100, 200, 240

GRIDS = {
    "axial-lps": np.diag([-2.0, -2.0, 3.0]),
    "anisotropic": np.diag([1.4, 1.4, 7.0]),
    # Every axis runs the other way, so the voxel order is a mirror image of the patient.
    "reflected": np.diag([-2.0, 2.0, 3.0]),
    "sagittal": np.array([[0.0, 0.0, 3.0], [-2.0, 0.0, 0.0], [0.0, -2.0, 0.0]]),
    "oblique": nib.eulerangles.euler2mat(0.3, -0.2, 0.25) @ np.diag([-2.0, 2.0, 3.0]),
    "sheared": np.array([[-2.0, 0.0, 0.0], [0.0, 2.0, 1.1], [0.0, 0.0, 3.0]]),
}


def sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def phantom(linear, half=(62.0, 50.0, 48.0), centre=(0.0, 0.0, 0.0), margin=36.0):
    """A box of liver, half its size per patient axis in mm, with a portal vein in its right half and a hepatic vein in
    its left half. Returns the scan, its affine and each voxel's patient position."""
    reach = np.asarray(half) + margin
    corners = np.array(np.meshgrid(*[(-r, r) for r in reach])).reshape(3, -1)
    index = np.linalg.inv(linear) @ corners
    shape = np.ceil(np.ptp(index, axis=1)).astype(int) + 1
    affine = np.eye(4)
    affine[:3, :3] = linear
    affine[:3, 3] = -linear @ ((shape - 1) / 2)
    world = np.moveaxis(affine[:3, :3] @ np.indices(shape).reshape(3, -1) + affine[:3, 3:], 0, -1).reshape(*shape, 3)
    offset = np.abs(world - centre)
    values = np.full(shape, AIR, np.int16)
    values[(offset < half).all(-1)] = LIVER
    for side, hu in ((1, PORTAL), (-1, HEPATIC)):
        values[(np.abs(world - (np.asarray(centre) + (side * 30.0, 0.0, 0.0))) < (9.0, 9.0, 30.0)).all(-1)] = hu
    return values, affine, world


def networks(seen=None, veins=lambda image: (image == PORTAL) + 2 * (image == HEPATIC), liver=lambda image: image > 0):
    """Both networks' stand-in: the finder marks tissue as its label 5, and OpenPVHV marks the veins by their HU."""

    def predict(model, folder, image, spacing, device, step):
        if seen is not None:
            seen.append((model.id, str(folder), image.copy(), spacing))
        found = 5 * liver(image[0]) if model.id == FINDER.id else veins(image[0])
        return np.asarray(found).astype(np.uint8), "test"

    return predict


@pytest.fixture
def work(tmp_path, monkeypatch):
    """Runs the worker on a scan and returns its report and masks; a refusal gives only the report."""
    monkeypatch.setattr(nnunet_worker, "metadata", SimpleNamespace(version=lambda _: "test"))

    def run(values, affine, predict):
        nib.save(nib.Nifti1Image(values, affine), tmp_path / "image.nii.gz")
        out, report = tmp_path / "masks", tmp_path / "report.json"
        out.mkdir(exist_ok=True)
        monkeypatch.setattr(nnunet_worker, "predict", predict)
        arguments = f"-i {tmp_path}/image.nii.gz -o {out} --task openpvhv --model-folder veins --crop-folder liver --device cpu --report {report}"
        monkeypatch.setattr(sys, "argv", ["worker", *arguments.split(), "--progress", str(tmp_path / "progress.txt")])
        try:
            nnunet_worker.main()
        except SystemExit as stopped:
            assert stopped.code == 1 and not list(out.iterdir())
            return json.loads(report.read_text()), None
        return json.loads(report.read_text()), {name: nib.load(out / f"{name}.nii.gz") for name in MODEL.labels}

    return run


def test_it_is_a_ct_task_with_two_named_veins_and_a_hidden_liver_finder():
    assert MODEL.id in task_ids("CT") and MODEL.id not in task_ids("MR")
    assert FINDER.id not in task_ids("CT") + task_ids("MR")
    with pytest.raises(ValueError, match="supported CT segmentation task"):
        normalize_options("other", {"tasks": [FINDER.id]})
    entry = next(item for item in segmentation_catalog("CT")["tasks"] if item["id"] == MODEL.id)
    assert entry["classes"] == ["portal_veins", "hepatic_veins"]
    assert entry["group"] == structure_groups.TASK_GROUPS["liver_vessels"]
    named = [segmentation._structure_name(name, MODEL.id) for name in MODEL.labels]
    assert named == ["Portal veins (OpenPVHV)", "Hepatic veins (OpenPVHV)"]
    looks = [segmentation._appearance(name, MODEL.id) for name in MODEL.labels]
    assert [group for group, _ in looks] == ["Veins", "Veins"]
    # Telling the two apart is the point of the model, so their colours differ in hue, not only in shade.
    portal, hepatic = (np.array([int(color[at : at + 2], 16) for at in (1, 3, 5)]) for _, color in looks)
    assert np.abs(portal - hepatic).max() > 40 and portal.argmax() != hepatic.argmax()


def test_the_text_a_reader_sees_states_the_limits():
    text = MODEL.description
    for words in ("Research use only", "portal venous phase", "inferior vena cava", "healthy liver donors", "tumours and cirrhosis"):
        assert words in text
    assert "Apache-2.0" in MODEL.license and "Apache-2.0" in FINDER.license


@pytest.mark.parametrize("grid", GRIDS)
def test_both_veins_return_to_the_scans_own_grid(work, grid):
    # Off centre, so a box on the wrong side of the scan would cut the liver.
    values, affine, _ = phantom(GRIDS[grid], centre=(14.0, -12.0, 13.0))
    seen = []
    report, masks = work(values, affine, networks(seen))
    assert [(model, folder) for model, folder, *_ in seen] == [(FINDER.id, "liver"), (MODEL.id, "veins")]
    for name, hu in (("portal_veins", PORTAL), ("hepatic_veins", HEPATIC)):
        assert masks[name].shape == values.shape and np.array_equal(np.asarray(masks[name].dataobj) > 0, values == hu)
        np.testing.assert_allclose(masks[name].affine, affine, atol=1e-5)
    # The veins' network saw a part of the scan, in its own voxels, with the whole liver in it.
    cropped = seen[1][2]
    assert cropped.size < values.size and (cropped > 0).sum() == (values > 0).sum()
    assert report["crop"]["model"] == FINDER.id and not report.get("warnings")


@pytest.mark.parametrize("grid", GRIDS)
def test_the_right_of_the_array_is_the_right_of_the_patient(work, grid):
    """The networks never mirror, so an axis fed backwards gives wrong veins with nothing to show for it.

    This stand-in goes by position alone: it calls the end of the array's last axis portal."""
    values, affine, world = phantom(GRIDS[grid])

    def right_half(image):
        columns = np.arange(image.shape[2]) >= image.shape[2] // 2
        return np.where(image > 0, np.where(columns, 1, 2), 0)

    _, masks = work(values, affine, networks(veins=right_half))
    centre = {name: world[np.asarray(mask.dataobj) > 0].mean(0) for name, mask in masks.items()}
    assert centre["portal_veins"][0] - centre["hepatic_veins"][0] > 30


@pytest.mark.parametrize("grid", ["axial-lps", "anisotropic", "reflected", "sagittal"])
def test_the_finder_sees_six_millimetre_voxels_whichever_way_the_scan_is_stored(work, grid):
    values, affine, _ = phantom(GRIDS[grid])
    seen = []
    work(values, affine, networks(seen))
    up, front, right = (np.ptp(found) + 1 for found in np.nonzero(seen[0][2][0] > (AIR + LIVER) / 2))
    # Within a voxel at each end. Axes in the wrong order would make the sagittal scan's 124 mm come out as 83.
    np.testing.assert_allclose(6 * np.array([right, front, up]), [124, 100, 96], atol=13)
    assert seen[0][3] == [6.0, 6.0, 6.0]


@pytest.mark.parametrize("axis", [0, 1, 2], ids=["right", "front", "up"])
@pytest.mark.parametrize("grid", GRIDS)
def test_both_inputs_run_to_the_patients_right_front_and_top(work, grid, axis):
    values, affine, world = phantom(GRIDS[grid])
    # A bright block off-centre along one patient axis.
    values[(np.abs(world - 30.0 * np.eye(3)[axis]) < 12).all(-1)] = 900
    seen = []
    work(values, affine, networks(seen))
    assert len(seen) == 2
    for _, _, image, _ in seen:
        block, tissue = (np.argwhere(image[0] > hu).mean(0)[::-1] for hu in (450, 0))
        assert np.abs(block - tissue).argmax() == axis and (block - tissue)[axis] > 0


def test_portal_and_hepatic_cannot_trade_places():
    right = {"background": 0, "portal_vein": 1, "hepatic_vein": 2}
    nnunet_worker.check_labels(MODEL, right, False, None)
    with pytest.raises(RuntimeError, match="do not match"):
        nnunet_worker.check_labels(MODEL, {"background": 0, "portal_vein": 2, "hepatic_vein": 1}, False, None)
    assert dict(zip(MODEL.dataset_labels, MODEL.labels)) == {"portal_vein": "portal_veins", "hepatic_vein": "hepatic_veins"}
    # The finder has 117 labels, and only the liver's is read.
    nnunet_worker.check_labels(FINDER, {"background": 0, "spleen": 1, "liver": 5}, False, None)
    for labels in ({"spleen": 5, "liver": 1}, {"spleen": 1}):
        with pytest.raises(RuntimeError, match="do not match"):
            nnunet_worker.check_labels(FINDER, labels, False, None)


def test_the_margin_is_whole_voxels_of_the_float32_header_spacing_as_upstream_counts_them():
    from totalsegmentator.cropping import crop_to_mask  # Pure NumPy and nibabel, so CI has it.

    mask = np.zeros((90, 80, 70), np.uint8)
    mask[40:50, 30:45, 5:60] = 1
    affine = np.diag([-0.8, 0.8, 1.25, 1.0])
    image = nib.Nifti1Image(np.zeros(mask.shape), affine)
    box = liver_crop.box_around(mask > 0, affine, 20.0)
    # 20 mm of 0.8 mm voxels is 25, but float32's 0.8 is a hair more, so upstream takes 24. The last axis stops at the scan.
    assert box == ((16, 74), (6, 69), (0, 70))
    _, expected = crop_to_mask(image, nib.Nifti1Image(mask, affine), addon=[20, 20, 20])
    assert [list(limits) for limits in box] == expected


@pytest.mark.parametrize("order", [(0, 1, 2), (1, 2, 0), (2, 1, 0)])
def test_the_finder_sees_the_scan_as_totalsegmentator_resamples_it(order):
    resampling = pytest.importorskip("totalsegmentator.resampling", reason="CI installs TotalSegmentator without its dependencies")
    values = np.random.default_rng(5).integers(-1000, 1500, (37, 41, 29)).astype(np.int16)
    affine = np.eye(4)
    affine[:3, :3] = nib.eulerangles.euler2mat(0.2, 0.1, -0.15) @ np.diag([-1.7, 2.1, 3.3])[:, order]
    scan = nib.Nifti1Image(values, affine)
    low = resampling.change_spacing(nib.as_closest_canonical(nib.Nifti1Image(scan.get_fdata(), affine)), [6.0] * 3, order=1, dtype=np.int32)
    seen = []

    def network(image, spacing):
        seen.append((image, spacing))
        return (image[0] > 300) * 5

    mask = liver_crop.liver_mask(scan, affine, network)
    assert np.array_equal(seen[0][0][0], low.get_fdata().transpose(2, 1, 0)) and seen[0][1] == [6.0, 6.0, 6.0]
    ras = nib.as_closest_canonical(scan)
    back = resampling.change_spacing(
        nib.Nifti1Image((low.get_fdata() > 300) * np.uint8(5), low.affine), [6.0] * 3, ras.shape, order=0, dtype=np.uint8, force_affine=ras.affine
    )
    from totalsegmentator.alignment import undo_canonical

    assert np.array_equal(mask, undo_canonical(back, scan).get_fdata() == 5)


def test_the_veins_network_reads_the_crop_as_nnunets_own_reader_does(work, tmp_path):
    from totalsegmentator.cropping import crop_to_bbox_nifti

    values, affine, _ = phantom(GRIDS["oblique"] * 0.95)
    seen = []
    report, _ = work(values, affine, networks(seen))
    scan, path = nib.load(tmp_path / "image.nii.gz"), tmp_path / "s01_0000.nii.gz"
    cropped = crop_to_bbox_nifti(nib.Nifti1Image(scan.get_fdata(), scan.affine), report["crop"]["box"], np.int32)
    nib.save(nib.as_closest_canonical(cropped), path)
    saved = nib.load(path)
    assert np.array_equal(seen[1][2][0], saved.get_fdata().T) and seen[1][3] == [float(size) for size in saved.header.get_zooms()[::-1]]
    reader = pytest.importorskip("nnunetv2.imageio.nibabel_reader_writer", reason="CI installs no nnU-Net")
    image, properties = reader.NibabelIOWithReorient().read_images([str(path)])
    assert np.array_equal(seen[1][2], image) and seen[1][3] == properties["spacing"]


def test_fractions_of_a_hounsfield_unit_are_cut_off_as_upstream_cuts_them(work):
    values, affine, _ = phantom(GRIDS["axial-lps"])
    seen = []
    work(values.astype(np.float32) + np.float32(0.75), affine, networks(seen, veins=lambda image: image == PORTAL))
    assert set(np.unique(seen[1][2])) == {-999, LIVER, PORTAL, HEPATIC}


def test_no_liver_is_a_failure_that_says_so(work):
    values, affine, _ = phantom(GRIDS["axial-lps"])
    report, masks = work(values, affine, networks(liver=lambda image: image > 5000))
    assert masks is None and set(report) == {"error"}
    assert "No liver was found" in report["error"] and "not mean" in report["error"]


def test_too_little_liver_to_be_one_is_a_failure_with_its_volume(work):
    values, affine, _ = phantom(GRIDS["axial-lps"], half=(20.0, 20.0, 20.0))  # 64 mL.
    report, masks = work(values, affine, networks())
    assert masks is None and "Only" in report["error"] and "mL" in report["error"]


def test_a_small_liver_and_a_cut_liver_run_with_a_warning(work):
    values, affine, world = phantom(GRIDS["oblique"], half=(40.0, 40.0, 40.0))  # 512 mL.
    report, masks = work(values, affine, networks())
    [small] = report["warnings"]
    assert "smaller than" in small and masks is not None
    assert report["crop"]["liver_ml"] == pytest.approx(512, rel=0.15)
    # The same liver as a whole one, with the scan starting inside it.
    values, affine, _ = phantom(GRIDS["reflected"])
    top = values.shape[2] // 2 + 8
    report, masks = work(values[:, :, :top], affine, networks())
    assert any("edge of the scan" in warning for warning in report["warnings"]) and masks is not None


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("end", ["first", "last"])
def test_a_liver_at_any_face_of_the_scan_counts_as_cut(work, axis, end):
    values, affine, _ = phantom(GRIDS["axial-lps"])
    cut = [slice(None)] * 3
    middle = values.shape[axis] // 2
    cut[axis] = slice(middle - 6, None) if end == "first" else slice(None, middle + 6)
    report, _ = work(values[tuple(cut)], affine, networks())
    assert any("edge of the scan" in warning for warning in report["warnings"])


@pytest.mark.parametrize("layer, cut", [(0, True), (1, True), (2, False)])
@pytest.mark.parametrize("slices", [1.0, 3.0, 5.0, 7.0])
def test_a_liver_that_stops_one_finder_voxel_short_of_a_face_counts_as_cut(slices, layer, cut):
    """The real finder stops there where 2 to 9 mm of the liver's tip is cut off."""
    affine = np.diag([2.0, 2.0, slices, 1.0])
    scan = nib.Nifti1Image(np.zeros((90, 90, round(180 / slices)), np.int16), affine)
    for end in ("bottom", "top"):

        def network(image, spacing):
            labels = np.zeros(image.shape[1:], np.uint8)
            size = len(labels)
            labels[slice(layer, size // 2) if end == "bottom" else slice(size // 2, size - layer), 6:-6, 6:-6] = 5
            return labels

        _, _, warnings = liver_crop.crop(scan, affine, 20.0, network)
        assert (liver_crop.CUT in warnings) is cut


def test_an_out_of_memory_error_keeps_its_own_text(work):
    def predict(*_):
        raise RuntimeError("CUDA out of memory")

    values, affine, _ = phantom(GRIDS["axial-lps"])
    with pytest.raises(RuntimeError, match="out of memory"):
        work(values, affine, predict)


def placed(monkeypatch, tmp_path):
    """Both registry entries with small stand-in files in their model folders."""
    monkeypatch.setenv("SCAN3D_SEGMENTATION_MODELS", str(tmp_path / "models"))
    for model in (MODEL, FINDER):
        contents = {name: f"{model.id} {name}".encode() for name in model.files}
        monkeypatch.setitem(nnunet_models.MODELS, model.id, replace(model, files={name: sha256(value) for name, value in contents.items()}))
        for name, value in contents.items():
            path = nnunet_models.model_dir(model) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value)
    return nnunet_models.MODELS[MODEL.id], nnunet_models.MODELS[FINDER.id]


def test_the_liver_finder_is_part_of_the_runs_identity(tmp_path, monkeypatch):
    """The liver comes from the scan and pinned files alone, so these and the scan's hash are all a cached result hangs on."""
    model, finder = placed(monkeypatch, tmp_path)
    options = {"tasks": [model.id]}
    first = segmentation.model_fingerprint("other", options)
    [descriptor] = first["models"]
    assert first["weights_complete"] and {item["name"].split("/")[0] for item in descriptor["files"]} == {
        f"openpvhv-{model.version}",
        f"{finder.id}-{finder.version}",
    }
    assert descriptor["liver_crop_sha256"] == sha256(Path(liver_crop.__file__).read_bytes())
    assert descriptor["crop_padding"] == {"all": 20.0} and "onnxruntime_version" not in descriptor
    # Another margin, other finder weights or other crop code each give another identity.
    with monkeypatch.context() as changed:
        changed.setitem(nnunet_models.MODELS, model.id, replace(model, crop_padding={"all": 10.0}))
        assert segmentation.model_fingerprint("other", options)["digest"] != first["digest"]
    with monkeypatch.context() as changed:
        real = segmentation._digest
        changed.setattr(segmentation, "_digest", lambda path: "changed" if Path(path).name == "liver_crop.py" else real(path))
        assert segmentation.model_fingerprint("other", options)["digest"] != first["digest"]
    assert segmentation.model_fingerprint("other", options)["digest"] == first["digest"]
    (nnunet_models.model_dir(finder) / "fold_0" / "checkpoint_final.pth").write_bytes(b"other weights")
    changed = segmentation.model_fingerprint("other", options)
    assert changed["digest"] != first["digest"] and not changed["weights_complete"]


@pytest.fixture
def segment(tmp_path, monkeypatch):
    """Runs the parent with a stand-in worker that fills the named masks."""
    model, finder = placed(monkeypatch, tmp_path)
    image = tmp_path / "image.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((4, 5, 6), np.int16), np.eye(4)), image)
    monkeypatch.setattr(segmentation, "_resolve_device", lambda *_: {"selected_device": "cpu", "torch": "test"})
    commands = []

    def run(filled, returncode=0, **extra):
        class Worker:
            pid = None  # Completed in-process fixture; no native worker to sample.

            def __init__(self, command, **_):
                self.returncode = returncode
                commands.append(command)
                for name in MODEL.labels:
                    mask = nib.Nifti1Image(np.full((4, 5, 6), name in filled, np.uint8), np.eye(4))
                    nib.save(mask, Path(command[command.index("-o") + 1]) / f"{name}.nii.gz")
                report = extra if returncode else {"device": "cpu", "classes": {"1": "portal_veins", "2": "hepatic_veins"}, **extra}
                Path(command[command.index("--report") + 1]).write_text(json.dumps(report))

            def poll(self):
                return self.returncode

        monkeypatch.setattr(segmentation.subprocess, "Popen", Worker)
        output = tmp_path / f"run-{len(commands)}"
        try:
            structures = segmentation.segment(image, output, "other", lambda _: None, lambda: False, {"tasks": [model.id]})
        except RuntimeError as error:
            structures = error
        assert commands[-1][commands[-1].index("--crop-folder") + 1] == str(nnunet_models.model_dir(finder))
        return structures, json.loads((output / "inference.json").read_text())

    return run


def test_a_run_gives_two_structures_and_records_its_crop_and_warnings(segment):
    crop = {"model": FINDER.id, "liver_ml": 1500.0, "box": [[0, 4], [0, 5], [0, 6]]}
    structures, manifest = segment(MODEL.labels, crop=crop, warnings=["The liver reaches the edge of the scan."])
    assert [item["id"] for item in structures] == ["openpvhv:hepatic_veins", "openpvhv:portal_veins"]
    assert manifest["qc"] == ["The liver reaches the edge of the scan."] and manifest["tasks"][0]["crop"] == crop


def test_an_empty_vein_is_reported_as_a_miss_never_as_an_absent_vein(segment):
    structures, manifest = segment(["portal_veins"])
    assert [item["id"] for item in structures] == ["openpvhv:portal_veins"]
    [warning] = manifest["qc"]
    assert warning.startswith("OpenPVHV marked no hepatic veins.") and "does not show that the veins are absent" in warning
    assert manifest["empty_labels"] == ["openpvhv:hepatic_veins"]


def test_no_veins_at_all_fails_the_run(segment):
    error, manifest = segment([])
    assert isinstance(error, RuntimeError) and "does not show that the veins are absent" in str(error)
    assert manifest["status"] == "failed" and manifest["error"] == str(error)


def test_a_refused_crop_reaches_the_reader_as_its_sentence(segment):
    error, manifest = segment([], returncode=1, error="No liver was found.")
    assert str(error) == "No liver was found." and manifest["status"] == "failed"


def test_the_download_installs_both_models_only_when_every_hash_matches(tmp_path, monkeypatch):
    monkeypatch.setenv("SCAN3D_SEGMENTATION_MODELS", str(tmp_path / "models"))
    served = {}
    for model in (MODEL, FINDER):
        archive = tmp_path / f"{model.id}.zip"
        contents = {name: f"{model.id} {name}".encode() for name in model.files}
        with zipfile.ZipFile(archive, "w") as bundle:
            for name, value in contents.items():
                bundle.writestr(f"{model.archive_folder}/{name}", value)
        served[model.url] = archive.read_bytes()
        files = {name: sha256(value) for name, value in contents.items()}
        monkeypatch.setitem(nnunet_models.MODELS, model.id, replace(model, files=files, archive_sha256=sha256(served[model.url])))

    def fetch(url, destination, resume=False):
        destination.write_bytes(served[url])

    monkeypatch.setattr(download, "fetch", fetch)
    monkeypatch.setattr(sys, "argv", ["download", MODEL.id])
    good = served[MODEL.url]
    served[MODEL.url] = good + b"tampered"
    with pytest.raises(RuntimeError, match="OpenPVHV archive failed its pinned checksum"):
        download.main()
    assert not nnunet_models.model_dir(MODEL).exists() and not nnunet_models.installed(nnunet_models.MODELS[MODEL.id])
    served[MODEL.url] = good
    download.main()
    assert nnunet_models.installed(nnunet_models.MODELS[MODEL.id])


def test_the_pins_are_the_published_ones():
    assert MODEL.archive_sha256 == "c775a4d054c553d0a40d3c3fff05942dc24561ac5698e8263c885cd31a914b1b"
    assert MODEL.files["fold_all/checkpoint_final.pth"] == "ad977a08fde429a337b22cdfd54eb7bce87cf66c4e146688b4909740128f9ef5"
    # Upstream runs one fold, unmirrored, in half-tile steps; its finder in steps of 0.8.
    assert (MODEL.folds, MODEL.mirror, MODEL.tile_step_size, MODEL.axes) == (("all",), False, 0.5, "RAS")
    assert (FINDER.folds, FINDER.mirror, FINDER.tile_step_size, FINDER.label_values) == ((0,), False, 0.8, (5,))
