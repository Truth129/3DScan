import builtins
from contextlib import nullcontext
from importlib import metadata
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
import sys

from scan3d import imaging, interactive, voxtell, voxtell_engine


def save(path, values, affine, units="mm"):
    image = nib.Nifti1Image(np.asarray(values), affine)
    image.header.set_xyzt_units(units)
    image.set_sform(affine, code=2)
    image.set_qform(affine, code=1)
    nib.save(image, path)
    return path


class FakeSession:
    def __init__(self):
        self.images = []
        self.initials = []
        self.points = []
        self.supports_initial_label = True
        self.supported_interactions = {"points": True}
        self.fail = False
        self.after_point = None
        self.executor = SimpleNamespace(shutdown=lambda **kw: None)

    def initialize_from_trained_model_folder(self, folder, use_fold):
        self.folder, self.fold = folder, use_fold

    def set_image(self, image):
        self.images.append(image.copy())

    def set_target_buffer(self, target):
        self.target = target

    def add_initial_seg_interaction(self, baseline, run_prediction):
        assert run_prediction is False
        self.initials.append(baseline.copy())
        self.target[:] = baseline

    def add_point_interaction(self, voxel, include_interaction, run_prediction):
        assert run_prediction is True
        self.points.append((voxel.copy(), include_interaction))
        self.target[tuple(voxel)] = int(include_interaction)
        if self.after_point:
            self.after_point()
        if self.fail:
            raise RuntimeError("GPU prediction failed")
        return [[i, i + 1] for i in voxel]


@pytest.fixture
def runtime_files(tmp_path, monkeypatch):
    # Runtime state tests use a deterministic model double and require no torch.
    monkeypatch.setattr(interactive, "_kernel_settings", nullcontext)
    directory = tmp_path / "model"
    (directory / "fold_0").mkdir(parents=True)
    for name in ("fold_0/checkpoint_final.pth", "plans.json", "dataset.json", "inference_info.json"):
        (directory / name).write_text(name)
    monkeypatch.setenv("SCAN3D_NNINTERACTIVE_MODEL", str(directory))
    monkeypatch.setattr(interactive.metadata, "version", lambda name: interactive.ENGINE_VERSION)
    monkeypatch.setattr(interactive, "CHECKPOINT_SHA256", interactive._sha256(interactive._identity(directory / "fold_0/checkpoint_final.pth")))
    device = {"selected_device": "gpu:0", "gpu_index": 0, "gpu_name": "Test GPU", "torch": "2.8.0+rocm7.2.4", "hip": "7.2.4"}
    monkeypatch.setattr(interactive, "_device_info", lambda request: device)
    sessions = []

    def factory(info):
        session = FakeSession()
        sessions.append(session)
        return session

    monkeypatch.setattr(interactive, "_new_session", factory)
    angle = np.deg2rad(29)
    rotate = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    affine = np.eye(4)
    affine[:3, :3] = rotate @ np.diag([-0.8, 1.4, 2.2])
    affine[:3, 3] = [31, -52, 87]
    values = np.arange(11 * 12 * 13, dtype=np.int16).reshape((11, 12, 13)) - 900
    mask = np.zeros(values.shape, np.uint8)
    mask[2:5, 3:7, 4:8] = 1
    ct = save(tmp_path / "ct.nii.gz", values, affine)
    baseline = save(tmp_path / "mask.nii.gz", mask, affine)
    # Prompts must be transformed with the stored, float32 NIfTI affine.
    affine = imaging._image(ct)[1]

    def point(identifier, voxel, include=True):
        ras = (affine @ np.r_[voxel, 1])[:3].tolist()
        return {"id": identifier, "ras": ras, "include": include}

    return SimpleNamespace(directory=directory, ct=ct, mask=baseline, affine=affine, values=values, baseline=mask, sessions=sessions, point=point)


def predict(runtime, fixture, tmp_path, prompts, name="candidate.nii.gz", **kwargs):
    return runtime.predict(
        fixture.ct,
        fixture.mask,
        prompts,
        tmp_path / name,
        kwargs.get("progress", lambda message: None),
        kwargs.get("cancelled", lambda: False),
        kwargs.get("session_key", "session-1"),
        batches=kwargs.get("batches"),
        options=kwargs.get("options"),
        stored=kwargs.get("stored"),
    )


class BatchRuntimeSession(FakeSession):
    """Deterministic binary model double retaining real batch scheduling calls."""

    MAX_AUTOZOOM_FACTOR = 4

    def __init__(self):
        super().__init__()
        self.supports_zero_shot_label_refinement = True
        self.supported_interactions.update(bbox2d=True, scribble=True, lasso=True)
        self.configuration_manager = SimpleNamespace(patch_size=[16, 16, 16])
        self.new_interaction_centers, self.new_interaction_zoom_out_factors = [], []
        self.do_autozoom = True
        self.evidence, self.calls, self.full_calls, self.initial_modes = [], [], [], []
        self.after_batch = self.after_full = None
        self._store = SimpleNamespace(paste=self._paste)

    def set_image(self, image):
        super().set_image(image)
        self.original_image_shape = image.shape

    def set_target_buffer(self, target):
        super().set_target_buffer(target)
        self.target_buffer = target

    def set_do_autozoom(self, enabled):
        self.do_autozoom = enabled

    def _get_prev_seg_channel(self):
        return 0

    def _paste(self, channel, source, bbox):
        assert channel == 0
        self.prev_seg[tuple(slice(a, b) for a, b in bbox)] = source

    def add_initial_seg_interaction(self, baseline, run_prediction):
        self.initials.append(baseline.copy())
        self.initial_modes.append(run_prediction)
        self.target.fill(0)
        self.target[:] = baseline
        self.prev_seg = baseline.astype(np.float16)
        self.evidence.clear()
        self.new_interaction_centers, self.new_interaction_zoom_out_factors = [], []
        if run_prediction:
            self.full_calls.append({"autozoom": self.do_autozoom})
            self.target[1, 1, 1] = 1  # Distinct deterministic whole-mask refinement.
            if self.after_full:
                self.after_full()
            return [[0, int(size)] for size in self.target.shape]
        return None

    def _register(self, kind, payload, include):
        self.evidence.append({"kind": kind, "payload": payload, "include": include})
        self.new_interaction_centers.append([0, 0, 0])
        self.new_interaction_zoom_out_factors.append(1)

    def add_point_interaction(self, voxel, include_interaction, run_prediction):
        if run_prediction:
            return super().add_point_interaction(voxel, include_interaction, run_prediction)
        self.points.append((voxel.copy(), include_interaction))
        self._register("point", voxel.copy(), include_interaction)

    def add_bbox_interaction(self, bbox, include_interaction, run_prediction):
        assert not run_prediction
        self._register("bbox", bbox, include_interaction)

    def add_scribble_interaction(self, image, include_interaction, run_prediction, interaction_bbox):
        assert not run_prediction
        self._register("scribble", (image.copy(), interaction_bbox), include_interaction)

    def add_lasso_interaction(self, image, include_interaction, run_prediction, interaction_bbox):
        assert not run_prediction
        self._register("lasso", (image.copy(), interaction_bbox), include_interaction)

    def _predict(self):
        assert len(self.new_interaction_centers) == len(self.new_interaction_zoom_out_factors) == 1
        center = np.asarray(self.new_interaction_centers[0])
        size = np.rint(np.asarray(self.configuration_manager.patch_size) * self.new_interaction_zoom_out_factors[0]).astype(int)
        low, high = center - size // 2, center + size // 2 + size % 2
        self.calls.append({"evidence": [dict(item) for item in self.evidence], "autozoom": self.do_autozoom})
        for item in self.evidence:
            if item["kind"] == "point":
                voxel = np.asarray(item["payload"])
                if np.all(voxel >= low) and np.all(voxel < high):
                    self.target[tuple(voxel)] = int(item["include"])
        self.new_interaction_centers, self.new_interaction_zoom_out_factors = [], []
        if self.after_batch:
            self.after_batch()
        self.prev_seg[:] = self.target
        if self.fail:
            raise RuntimeError("GPU prediction failed")
        return np.stack((np.maximum(0, low), np.minimum(self.target.shape, high)), axis=1).tolist()


@pytest.fixture
def batch_runtime_files(runtime_files, monkeypatch):
    def factory(info):
        session = BatchRuntimeSession()
        runtime_files.sessions.append(session)
        return session

    monkeypatch.setattr(interactive, "_new_session", factory)
    return runtime_files


def boundary(end, *, autozoom=True, full=False, guard=False):
    return {"end": end, "autozoom": autozoom, "full_refine": full, **({"polarity_guard": True} if guard else {})}


def test_readiness_does_not_import_gpu_or_expose_model_path(runtime_files, monkeypatch):
    original = builtins.__import__

    def import_guard(name, *args, **kwargs):
        if name.startswith(("torch", "nnInteractive")):
            raise AssertionError("Readiness imported a GPU dependency")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_guard)
    result = interactive.status()
    assert result["available"] and result["installed"] and result["model_available"]
    assert result["license"] == "CC BY-NC-SA 4.0"
    assert str(runtime_files.directory) not in str(result)


def test_initial_mask_unchanged_then_oblique_reflected_point_refines_only_requested_voxel(runtime_files, tmp_path):
    fixture, runtime = runtime_files, interactive.InteractiveRuntime()
    result = predict(runtime, fixture, tmp_path, [])
    np.testing.assert_array_equal(nib.load(tmp_path / "candidate.nii.gz").dataobj, fixture.baseline)
    assert result["changed_voxels"] == result["predictions_this_request"] == 0
    assert fixture.sessions[0].images[0].shape == (1, *fixture.values.shape)
    np.testing.assert_array_equal(fixture.sessions[0].images[0][0], fixture.values)
    prompt = fixture.point("add", [7, 8, 9])
    result = predict(runtime, fixture, tmp_path, [prompt], "second.nii.gz")
    expected = fixture.baseline.copy()
    expected[7, 8, 9] = 1
    np.testing.assert_array_equal(nib.load(tmp_path / "second.nii.gz").dataobj, expected)
    np.testing.assert_array_equal(nib.load(fixture.mask).dataobj, fixture.baseline)
    assert result["prompts"][0]["voxel"] == [7, 8, 9]
    assert result["changed_voxels"] == result["predictions_this_request"] == 1
    assert result["reused_prompt_prefix"]
    assert result["after_volume_ml"] - result["before_volume_ml"] == pytest.approx(0.8 * 1.4 * 2.2 / 1000)
    assert result["checkpoint_sha256"] == interactive.CHECKPOINT_SHA256
    assert result["input_mask_sha256"] != result["output_mask_sha256"]
    assert len(fixture.sessions) == len(fixture.sessions[0].images) == len(fixture.sessions[0].initials) == 1
    original, candidate = nib.load(fixture.ct), nib.load(tmp_path / "second.nii.gz")
    np.testing.assert_array_equal(original.get_qform(), candidate.get_qform())
    np.testing.assert_array_equal(original.get_sform(), candidate.get_sform())
    assert candidate.header.get_xyzt_units()[0] == "mm"
    runtime.release()


def test_upstream_initial_mask_changes_are_rejected_before_prediction(runtime_files, tmp_path, monkeypatch):
    fixture, runtime = runtime_files, interactive.InteractiveRuntime()
    original = FakeSession.add_initial_seg_interaction

    def altered_initialization(session, baseline, run_prediction):
        original(session, baseline, run_prediction)
        session.target[0, 0, 0] ^= 1

    monkeypatch.setattr(FakeSession, "add_initial_seg_interaction", altered_initialization)
    with pytest.raises(RuntimeError, match="changed the saved mask during initialization"):
        predict(runtime, fixture, tmp_path, [fixture.point("one", [7, 8, 9])])
    assert not fixture.sessions[0].points
    assert runtime._session is None
    assert not (tmp_path / "candidate.nii.gz").exists()
    np.testing.assert_array_equal(nib.load(fixture.mask).dataobj, fixture.baseline)


def test_prompt_prefix_is_incremental_and_undo_and_session_switch_replay_saved_baseline(runtime_files, tmp_path):
    fixture, runtime = runtime_files, interactive.InteractiveRuntime()
    first, second = fixture.point("one", [7, 8, 9]), fixture.point("two", [2, 3, 4], False)
    predict(runtime, fixture, tmp_path, [first])
    result = predict(runtime, fixture, tmp_path, [first, second], "two.nii.gz")
    assert result["predictions_this_request"] == 1
    session = fixture.sessions[0]
    assert len(session.points) == 2 and len(session.initials) == 1
    result = predict(runtime, fixture, tmp_path, [first], "undo.nii.gz")
    assert result["predictions_this_request"] == 1 and not result["reused_prompt_prefix"]
    assert len(session.initials) == 2
    assert nib.load(tmp_path / "undo.nii.gz").get_fdata()[2, 3, 4] == 1
    result = predict(runtime, fixture, tmp_path, [], "reset.nii.gz")
    np.testing.assert_array_equal(nib.load(tmp_path / "reset.nii.gz").dataobj, fixture.baseline)
    assert result["changed_voxels"] == 0
    predict(runtime, fixture, tmp_path, [second], "other.nii.gz", session_key="other-session")
    assert len(session.initials) == 4
    assert len(session.images) == 1  # Source CT preparation is reused across objects.
    runtime.release()


def test_edited_prompt_replaced_baseline_or_replaced_ct_replays_from_the_start(runtime_files, tmp_path):
    fixture, runtime = runtime_files, interactive.InteractiveRuntime()
    point = fixture.point("one", [7, 8, 9])
    predict(runtime, fixture, tmp_path, [point])
    altered = fixture.point("one", [8, 8, 9])
    result = predict(runtime, fixture, tmp_path, [altered], "edited.nii.gz")
    edited = nib.load(tmp_path / "edited.nii.gz").get_fdata()
    assert not result["reused_prompt_prefix"] and edited[7, 8, 9] == 0 and edited[8, 8, 9] == 1
    # The same prompt IDs on a replaced saved mask must not reuse the cache.
    modified = fixture.baseline.copy()
    modified[0, 0, 0] = 1
    save(fixture.mask, modified, fixture.affine)
    result = predict(runtime, fixture, tmp_path, [altered], "new-baseline.nii.gz")
    assert not result["reused_prompt_prefix"] and nib.load(tmp_path / "new-baseline.nii.gz").get_fdata()[0, 0, 0] == 1
    save(fixture.ct, fixture.values + 1, fixture.affine)
    result = predict(runtime, fixture, tmp_path, [altered], "changed-ct.nii.gz")
    assert not result["reused_prompt_prefix"]
    assert len(fixture.sessions) == 1 and len(fixture.sessions[0].images) == 2
    np.testing.assert_array_equal(fixture.sessions[0].images[-1][0], fixture.values + 1)
    runtime.release()


def test_metre_native_grid_uses_millimetre_prompts_and_preserves_header(runtime_files, tmp_path):
    fixture, runtime = runtime_files, interactive.InteractiveRuntime()
    affine = fixture.affine.copy()
    affine[:3] /= 1000
    save(fixture.ct, fixture.values, affine, "meter")
    save(fixture.mask, fixture.baseline, affine, "meter")
    prompt = fixture.point("millimetres", [7, 8, 9])
    result = predict(runtime, fixture, tmp_path, [prompt])
    assert result["prompts"][0]["voxel"] == [7, 8, 9]
    candidate = nib.load(tmp_path / "candidate.nii.gz")
    np.testing.assert_allclose(candidate.affine, affine)
    assert candidate.header.get_xyzt_units()[0] == "meter"
    assert result["after_volume_ml"] - result["before_volume_ml"] == pytest.approx(0.8 * 1.4 * 2.2 / 1000)
    runtime.release()


@pytest.mark.parametrize("ras", [[float("nan"), 0, 0], [0, 0], [1e6, 0, 0]])
def test_invalid_patient_points_rejected_before_model_load(runtime_files, tmp_path, ras):
    runtime = interactive.InteractiveRuntime()
    with pytest.raises(ValueError, match="finite|outside"):
        predict(runtime, runtime_files, tmp_path, [{"id": "bad", "ras": ras, "include": True}])
    assert runtime_files.sessions == []
    assert not (tmp_path / "candidate.nii.gz").exists()


def test_cancellation_and_gpu_failure_invalidate_warm_state_without_publishing(runtime_files, tmp_path):
    fixture, runtime = runtime_files, interactive.InteractiveRuntime()
    point = fixture.point("one", [7, 8, 9])
    predict(runtime, fixture, tmp_path, [])
    stopped = [False]
    fixture.sessions[0].after_point = lambda: stopped.__setitem__(0, True)
    with pytest.raises(interactive.SegmentationCancelled):
        predict(runtime, fixture, tmp_path, [point], "cancelled.nii.gz", cancelled=lambda: stopped[0])
    assert runtime._session is None
    assert not (tmp_path / "cancelled.nii.gz").exists()
    predict(runtime, fixture, tmp_path, [])
    fixture.sessions[-1].fail = True
    with pytest.raises(RuntimeError, match="GPU prediction failed"):
        predict(runtime, fixture, tmp_path, [point], "failed.nii.gz")
    assert runtime._session is None
    assert not (tmp_path / "failed.nii.gz").exists()
    result = predict(runtime, fixture, tmp_path, [point], "retry.nii.gz")
    assert len(fixture.sessions) == 3 and result["predictions_this_request"] == 1
    runtime.release()


def test_integrity_failure_never_loads_a_session(runtime_files, tmp_path, monkeypatch):
    runtime = interactive.InteractiveRuntime()
    monkeypatch.setattr(interactive, "CHECKPOINT_SHA256", "bad")
    with pytest.raises(RuntimeError, match="integrity"):
        predict(runtime, runtime_files, tmp_path, [])
    assert not runtime_files.sessions


def test_cpu_device_loads_and_releases_without_gpu_state(runtime_files, tmp_path, monkeypatch):
    requests = []

    def cpu_only(request):
        requests.append(request)
        return {"device": "cpu", "selected_device": "cpu", "torch": "2.14.0+cpu"}

    monkeypatch.setattr(interactive, "_device_info", cpu_only)
    monkeypatch.setenv("SCAN3D_DEVICE", "cpu")
    runtime = interactive.InteractiveRuntime()
    result = predict(runtime, runtime_files, tmp_path, [])
    assert requests == ["cpu"] and result["predictions_this_request"] == 0 and result["miopen_find_mode"] is None
    assert runtime._model_provenance["device"] == "cpu" and runtime._model_provenance["gpu_name"] is None
    runtime.release()


@pytest.mark.parametrize(
    "torch_build, hip, cuda, recorded", [("2.14.0+rocm7.2", "7.2.4", None, "FAST"), ("2.14.0+cu130", None, "13.0", None)], ids=["hip", "cuda"]
)
def test_the_miopen_setting_is_recorded_only_where_a_build_reads_it(runtime_files, tmp_path, monkeypatch, torch_build, hip, cuda, recorded):
    device = {"selected_device": "gpu:0", "gpu_index": 0, "gpu_name": "Test GPU", "torch": torch_build, "hip": hip, "cuda": cuda}
    monkeypatch.setattr(interactive, "_device_info", lambda request: device)
    runtime = interactive.InteractiveRuntime()
    assert predict(runtime, runtime_files, tmp_path, [])["miopen_find_mode"] == recorded
    runtime.release()


def test_mask_geometry_and_original_path_protected(runtime_files, tmp_path):
    fixture, runtime = runtime_files, interactive.InteractiveRuntime()
    with pytest.raises(ValueError, match="new candidate"):
        runtime.predict(fixture.ct, fixture.mask, [], fixture.mask, lambda m: None, lambda: False, "one")
    incorrect = fixture.affine.copy()
    incorrect[0, 3] += 10
    save(fixture.mask, fixture.baseline, incorrect)
    with pytest.raises(ValueError, match="geometry"):
        predict(runtime, fixture, tmp_path, [])
    assert runtime._session is None


def test_readiness_reports_a_missing_or_mismatched_package_and_an_incomplete_model(runtime_files, monkeypatch):
    def missing(name):
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(interactive.metadata, "version", missing)
    assert not interactive.status()["installed"]
    monkeypatch.setattr(interactive.metadata, "version", lambda name: "2.5.0")
    result = interactive.status()
    assert result["installed"] and not result["available"] and interactive.ENGINE_VERSION in result["reason"]
    monkeypatch.setattr(interactive.metadata, "version", lambda name: interactive.ENGINE_VERSION)
    assert interactive.status()["available"]
    # nnInteractive_v1.0's folder names its session class instead: a setting left on it reads as not installed.
    info = runtime_files.directory / "inference_info.json"
    info.rename(info.with_name("inference_session_class.json"))
    result = interactive.status()
    assert not result["available"] and not result["model_available"]
    info.with_name("inference_session_class.json").rename(info)
    (runtime_files.directory / "fold_0/checkpoint_final.pth").unlink()
    result = interactive.status()
    assert not result["available"] and not result["model_available"]


@pytest.mark.parametrize("initial_mode", [None, "NORMAL"])
def test_interactive_kernel_settings_restore_environment_and_torch_globals(monkeypatch, initial_mode):
    threads = [32]
    backend = SimpleNamespace(benchmark=True)
    fake = SimpleNamespace(backends=SimpleNamespace(cudnn=backend), get_num_threads=lambda: threads[0], set_num_threads=lambda n: threads.__setitem__(0, n))
    monkeypatch.setitem(sys.modules, "torch", fake)
    if initial_mode is None:
        monkeypatch.delenv("MIOPEN_FIND_MODE", raising=False)
    else:
        monkeypatch.setenv("MIOPEN_FIND_MODE", initial_mode)
    with pytest.raises(RuntimeError, match="prediction"):
        with interactive._kernel_settings():
            assert interactive.os.environ["MIOPEN_FIND_MODE"] == "FAST"
            assert backend.benchmark is False and threads[0] <= 8
            raise RuntimeError("prediction failed")
    assert interactive.os.environ.get("MIOPEN_FIND_MODE") == initial_mode
    assert backend.benchmark is True and threads[0] == 32


def test_constructor_benchmark_override_is_disabled_before_model_warmup(monkeypatch):
    backend = SimpleNamespace(benchmark=False)
    fake_torch = SimpleNamespace(backends=SimpleNamespace(cudnn=backend), device=lambda name: name)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    def constructor(**kwargs):
        backend.benchmark = True  # Upstream nnInteractive constructor behavior.
        return SimpleNamespace(arguments=kwargs)

    monkeypatch.setitem(sys.modules, "nnInteractive.inference.inference_session", SimpleNamespace(nnInteractiveInferenceSession=constructor))
    session = interactive._new_session({"gpu_index": 0})
    assert backend.benchmark is False
    assert session.arguments["device"] == "cuda:0" and not session.arguments["use_torch_compile"]


def test_explicit_apply_groups_nearby_points_once_then_predicts_only_new_warm_batch(batch_runtime_files, tmp_path):
    fixture, runtime = batch_runtime_files, interactive.InteractiveRuntime()
    prompts = [fixture.point("add", [7, 8, 9]), fixture.point("remove", [3, 4, 5], False)]
    first = predict(runtime, fixture, tmp_path, prompts, batches=[boundary(2)])
    session = fixture.sessions[0]
    assert first["predictions_this_request"] == len(session.calls) == 1
    assert len(session.points) == 2 and len(session.calls[0]["evidence"]) == 2
    assert first["batch_statistics"][0]["prediction_regions"] == 1
    candidate = nib.load(tmp_path / "candidate.nii.gz").get_fdata()
    assert candidate[7, 8, 9] == 1 and candidate[3, 4, 5] == 0
    prompts.append(fixture.point("third", [8, 9, 10]))
    history = [boundary(2), boundary(3, autozoom=False)]
    second = predict(runtime, fixture, tmp_path, prompts, "next.nii.gz", batches=history)
    assert second["reused_prompt_prefix"] and second["predictions_this_request"] == 1
    assert len(session.calls) == 2 and session.calls[-1]["autozoom"] is False
    assert len(session.points) == 3 and session.initial_modes == [False]
    unchanged = predict(runtime, fixture, tmp_path, prompts, "unchanged.nii.gz", batches=history)
    assert unchanged["predictions_this_request"] == 0 and unchanged["reused_prompt_prefix"]
    assert len(session.calls) == 2
    np.testing.assert_array_equal(nib.load(tmp_path / "next.nii.gz").dataobj, nib.load(tmp_path / "unchanged.nii.gz").dataobj)
    runtime.release()


def test_equal_end_whole_refinement_boundary_is_reused_and_next_batch_keeps_earlier_marks(batch_runtime_files, tmp_path):
    fixture, runtime = batch_runtime_files, interactive.InteractiveRuntime()
    prompts = [fixture.point("one", [7, 8, 9]), fixture.point("two", [3, 4, 5], False)]
    predict(runtime, fixture, tmp_path, prompts, "before-full.nii.gz", batches=[boundary(2)])
    history = [boundary(2), boundary(2, autozoom=False, full=True)]
    full = predict(runtime, fixture, tmp_path, prompts, "full.nii.gz", batches=history)
    session = fixture.sessions[0]
    assert full["reused_prompt_prefix"] and full["predictions_this_request"] == 1
    assert session.full_calls == [{"autozoom": False}] and session.initial_modes == [False, True]
    assert nib.load(tmp_path / "full.nii.gz").get_fdata()[1, 1, 1] == 1
    assert full["batch_statistics"][0]["kept_marks"] == 2
    prompts.append(fixture.point("after-full", [8, 9, 10]))
    appended = predict(runtime, fixture, tmp_path, prompts, "appended.nii.gz", batches=[*history, boundary(3)])
    assert appended["reused_prompt_prefix"] and appended["predictions_this_request"] == 1
    assert len(session.full_calls) == 1 and len(session.calls) == 2
    # The official refinement reset every channel; the marks made before it still guide this run, in order.
    evidence = session.calls[-1]["evidence"]
    assert [(list(item["payload"]), item["include"]) for item in evidence] == [([7, 8, 9], True), ([3, 4, 5], False), ([8, 9, 10], True)]
    undone = predict(runtime, fixture, tmp_path, prompts[:2], "undo-full.nii.gz", batches=[boundary(2)])
    assert not undone["reused_prompt_prefix"] and undone["predictions_this_request"] == 1
    np.testing.assert_array_equal(nib.load(tmp_path / "before-full.nii.gz").dataobj, nib.load(tmp_path / "undo-full.nii.gz").dataobj)
    runtime.release()


def test_a_stored_result_rebuilds_a_cold_session_with_every_mark_and_runs_only_later_steps(batch_runtime_files, tmp_path):
    fixture = batch_runtime_files
    prompts = [fixture.point("one", [7, 8, 9]), fixture.point("two", [3, 4, 5], False), fixture.point("three", [8, 9, 10])]
    history = [boundary(1), boundary(2, full=True), boundary(3)]
    warm = interactive.InteractiveRuntime()
    for count in (1, 2, 3):
        result = predict(warm, fixture, tmp_path, prompts[: history[count - 1]["end"]], f"warm-{count}.nii.gz", batches=history[:count])
    warm_session = fixture.sessions[-1]
    after_refine = tmp_path / "warm-2.nii.gz"

    def stored(**change):
        digest = interactive._sha256(interactive._identity(after_refine))
        # A history without a description has no VoxTell keys; the review reads absent keys as None.
        engine = {k: result.get(k) for k in interactive.RESULT_IDENTITY}
        return {"mask_path": str(after_refine), "mask_sha256": digest, "batches": 2, "engine": engine, **change}

    restored = predict(interactive.InteractiveRuntime(), fixture, tmp_path, prompts, "restored.nii.gz", batches=history, stored=stored())
    session = fixture.sessions[-1]
    assert restored["restored"]["batches"] == 2 and not restored["reused_prompt_prefix"] and restored["stored_result_refused"] is None
    # No forward pass before the last step: the session holds the stored mask and every applied mark, as the warm one did.
    assert restored["predictions_this_request"] == len(session.calls) == 1 and not session.full_calls
    np.testing.assert_array_equal(session.initials[0], nib.load(after_refine).dataobj)
    assert session.calls[0]["evidence"] == warm_session.calls[-1]["evidence"]
    np.testing.assert_array_equal(nib.load(tmp_path / "restored.nii.gz").dataobj, nib.load(tmp_path / "warm-3.nii.gz").dataobj)
    # A mask that no longer matches its hash, or one another card made, replays every step instead;
    # only a trusted one is then compared with the replay at its step.
    later = tmp_path / "warm-3.nii.gz"
    other = {**stored()["engine"], "gpu_name": "Other GPU"}
    for change, reason, check in (
        ({"mask_sha256": "0" * 64}, "hash", None),
        ({"engine": other}, "card", {"batches": 2, "changed_voxels": 0}),
        # A draft from before an upgrade: the engine and the checkpoint both differ.
        ({"engine": {**stored()["engine"], "engine_version": "2.7.1", "checkpoint_sha256": "0" * 64}}, "model", {"batches": 2, "changed_voxels": 0}),
        (
            {"engine": other, "mask_path": str(later), "mask_sha256": interactive._sha256(interactive._identity(later))},
            "card",
            {"batches": 2, "changed_voxels": 1},
        ),
    ):
        replayed = predict(interactive.InteractiveRuntime(), fixture, tmp_path, prompts, "replayed.nii.gz", batches=history, stored=stored(**change))
        assert replayed["restored"] is None and reason in replayed["stored_result_refused"] and replayed["predictions_this_request"] == 4
        assert replayed["replay_check"] == check and replayed["started_from_prompts"] == 0


def test_each_step_draws_from_its_own_seed_in_warm_runs_and_replays_and_numpy_is_left_as_it_was(batch_runtime_files, tmp_path, monkeypatch):
    fixture, draws = batch_runtime_files, []
    original = BatchRuntimeSession._predict
    # As upstream's refinement fallback did before 2.8: draws from NumPy's global generator inside a prediction.
    monkeypatch.setattr(BatchRuntimeSession, "_predict", lambda session: (draws.append(np.random.random()), original(session))[1])  # noqa: NPY002
    prompts = [fixture.point("one", [7, 8, 9]), fixture.point("two", [3, 4, 5], False)]
    history = [boundary(1), boundary(2)]
    np.random.seed(5)  # noqa: NPY002
    before = np.random.get_state()  # noqa: NPY002
    warm = interactive.InteractiveRuntime()
    predict(warm, fixture, tmp_path, prompts[:1], batches=history[:1])
    predict(warm, fixture, tmp_path, prompts, "warm.nii.gz", batches=history)
    # A fresh runtime, as another worker process would be, replays both steps in one request.
    predict(interactive.InteractiveRuntime(), fixture, tmp_path, prompts, "replay.nii.gz", batches=history)
    predict(interactive.InteractiveRuntime(), fixture, tmp_path, prompts, "other.nii.gz", batches=history, session_key="session-2")
    assert draws[:2] == draws[2:4] and draws[0] != draws[1] and draws[4:] != draws[:2]
    after = np.random.get_state()  # noqa: NPY002
    assert after[0] == before[0] and np.array_equal(after[1], before[1]) and after[2:] == before[2:]


def test_start_empty_initializes_zero_but_measures_against_saved_source_and_replays_when_changed(batch_runtime_files, tmp_path):
    fixture, runtime = batch_runtime_files, interactive.InteractiveRuntime()
    prompts = [fixture.point("one", [7, 8, 9])]
    result = predict(runtime, fixture, tmp_path, prompts, batches=[boundary(1)], options={"start_empty": True})
    session = fixture.sessions[0]
    assert not session.initials[0].any()
    assert result["before_voxel_count"] == int(fixture.baseline.sum())
    assert result["after_voxel_count"] == 1 and result["changed_voxels"] == int(fixture.baseline.sum()) + 1
    assert nib.load(tmp_path / "candidate.nii.gz").get_fdata().sum() == 1
    changed = predict(runtime, fixture, tmp_path, prompts, "saved-start.nii.gz", batches=[boundary(1)], options={"start_empty": False})
    assert not changed["reused_prompt_prefix"] and changed["predictions_this_request"] == 1
    assert changed["after_voxel_count"] == int(fixture.baseline.sum()) + 1
    assert session.initial_modes == [False, False] and len(session.images) == 1
    np.testing.assert_array_equal(nib.load(fixture.mask).dataobj, fixture.baseline)
    runtime.release()


def test_changed_persisted_autozoom_or_apply_grouping_replays_history(batch_runtime_files, tmp_path):
    fixture, runtime = batch_runtime_files, interactive.InteractiveRuntime()
    prompts = [fixture.point("one", [7, 8, 9]), fixture.point("two", [8, 9, 10])]
    predict(runtime, fixture, tmp_path, prompts, batches=[boundary(1), boundary(2)])
    changed = predict(
        runtime, fixture, tmp_path, prompts, "changed-options.nii.gz", batches=[boundary(1, autozoom=False), boundary(2)], options={"autozoom": False}
    )
    session = fixture.sessions[0]
    assert not changed["reused_prompt_prefix"] and changed["predictions_this_request"] == 2
    assert [item["autozoom"] for item in session.calls[-2:]] == [False, True]
    grouped = predict(runtime, fixture, tmp_path, prompts, "regrouped.nii.gz", batches=[boundary(2)])
    assert not grouped["reused_prompt_prefix"] and grouped["predictions_this_request"] == 1
    assert len(session.calls[-1]["evidence"]) == 2
    assert session.initial_modes == [False, False, False]
    runtime.release()


def test_runtime_materializes_all_drawing_tools_into_one_apply_without_ras_axis_confusion(batch_runtime_files, tmp_path):
    fixture, runtime = batch_runtime_files, interactive.InteractiveRuntime()
    prompts = [
        fixture.point("point", [7, 8, 9]),
        {"id": "box", "kind": "bbox", "include": True, "axis": 0, "index": 6, "vertices": [[3, 4], [6, 7]]},
        {"id": "scribble", "kind": "scribble", "include": False, "axis": 1, "index": 5, "vertices": [[2, 3], [5, 7]], "radius_mm": 1.0},
        {"id": "lasso", "kind": "lasso", "include": True, "axis": 2, "index": 6, "vertices": [[2, 2], [5, 2], [5, 5], [2, 5]]},
    ]
    result = predict(runtime, fixture, tmp_path, prompts, batches=[boundary(4)])
    session = fixture.sessions[0]
    assert result["predictions_this_request"] == 1
    assert [item["kind"] for item in session.calls[0]["evidence"]] == ["point", "bbox", "scribble", "lasso"]
    for item in session.calls[0]["evidence"][2:]:
        array, bounds = item["payload"]
        assert array.shape == tuple(b - a for a, b in bounds)
        assert array.dtype == np.uint8 and array.max() == 1 and array.size < fixture.values.size
    assert result["prompts"][0]["voxel"] == [7, 8, 9]
    # A draft saved before such marks were refused can hold one, and the run names it.
    missed = {"id": "missed", "kind": "lasso", "include": True, "axis": 2, "index": 6, "vertices": [[2.2, 2.2], [2.8, 2.2], [2.5, 2.8]]}
    with pytest.raises(ValueError, match="^Lasso mark 5 covers no voxel centre"):
        predict(runtime, fixture, tmp_path, [*prompts, missed], "missed.nii.gz", batches=[boundary(4), boundary(5)])
    runtime.release()


def test_include_only_adds_guards_single_polarity_steps_the_same_warm_and_replayed(batch_runtime_files, tmp_path, monkeypatch):
    fixture = batch_runtime_files
    factory = interactive._new_session

    def dropping(info):
        session = factory(info)

        def drop():
            # A pasted object that leaves out a saved voxel no mark reaches.
            session.target[2, 3, 4] = 0

        session.after_batch = drop
        return session

    monkeypatch.setattr(interactive, "_new_session", dropping)
    prompts = [fixture.point("add", [7, 8, 9]), fixture.point("more", [8, 9, 10]), fixture.point("remove", [3, 4, 5], False), fixture.point("mixed", [9, 9, 9])]
    plain = predict(interactive.InteractiveRuntime(), fixture, tmp_path, prompts[:2], "plain.nii.gz", batches=[boundary(2)])
    assert nib.load(tmp_path / "plain.nii.gz").dataobj[2, 3, 4] == 0 and "polarity_guard" not in plain["batch_statistics"][0]
    warm = interactive.InteractiveRuntime()
    first = predict(warm, fixture, tmp_path, prompts[:2], "first.nii.gz", batches=[boundary(2, guard=True)])
    candidate = np.asarray(nib.load(tmp_path / "first.nii.gz").dataobj)
    assert candidate[2, 3, 4] == candidate[7, 8, 9] == candidate[8, 9, 10] == 1
    assert first["batch_statistics"][0]["polarity_guard"] == {"include": True, "reverted_voxels": 1, "reverted_bbox_ijk": [[2, 3], [3, 4], [4, 5]]}
    assert first["apply_batches"] == [boundary(2, guard=True) | {"legacy": False}]
    np.testing.assert_array_equal(fixture.sessions[-1].prev_seg, fixture.sessions[-1].target)
    # A step mixing Include and Exclude is unguarded even when its record asks.
    history = [boundary(2, guard=True), boundary(4, guard=True)]
    second = predict(warm, fixture, tmp_path, prompts, "second.nii.gz", batches=history)
    assert second["reused_prompt_prefix"] and "polarity_guard" not in second["batch_statistics"][0]
    assert nib.load(tmp_path / "second.nii.gz").dataobj[2, 3, 4] == 0
    replayed = predict(interactive.InteractiveRuntime(), fixture, tmp_path, prompts, "replayed.nii.gz", batches=history)
    assert not replayed["reused_prompt_prefix"] and replayed["batch_statistics"][0]["polarity_guard"]["reverted_voxels"] == 1
    np.testing.assert_array_equal(nib.load(tmp_path / "replayed.nii.gz").dataobj, nib.load(tmp_path / "second.nii.gz").dataobj)
    for bad in ({"polarity_guard": "yes"}, {"polarity_guard": True, "legacy": True}):
        with pytest.raises(ValueError, match="apply boundary"):
            predict(interactive.InteractiveRuntime(), fixture, tmp_path, prompts[:2], "bad.nii.gz", batches=[boundary(2) | bad])


class FakeVoxTell:
    """VoxTell at its engine boundary: one fixed box for any description, partly inside the saved mask."""

    calls = []

    @staticmethod
    def mask(shape):
        found = np.zeros(shape, dtype=bool)
        found[3:9, 5, 5] = True
        return found

    def find(self, image, affine, text, include, progress, cancelled, device):
        FakeVoxTell.calls.append((text, include, device["selected_device"]))
        progress("Finding the described structure with VoxTell, part 1 of 1")
        found = self.mask(image.shape)
        embedding = "bank" if voxtell.in_bank(text) else "encoder"
        stats = {"kind": "text", "include": include, "embedding": embedding, "found_voxels": int(found.sum()), "patches": 1, "seconds": 0.0, "on_device": True}
        return found, stats


@pytest.fixture
def described(batch_runtime_files, tmp_path, monkeypatch):
    # The bank knows "liver"; any other description would need the encoder.
    monkeypatch.setenv("SCAN3D_SEGMENTATION_MODELS", str(tmp_path / "models"))
    labels = voxtell.voxtell_dir() / voxtell.LABELS
    labels.parent.mkdir(parents=True)
    labels.write_text('["liver"]')
    monkeypatch.setattr(voxtell_engine, "VoxTell", FakeVoxTell)
    monkeypatch.setattr(FakeVoxTell, "calls", [])
    return batch_runtime_files


def text(include=True, words="liver"):
    return {"id": f"text-{words.replace(' ', '-')}", "kind": "text", "include": include, "text": words}


def test_a_description_adds_or_removes_its_mask_and_only_a_history_with_one_names_voxtell(described, tmp_path):
    fixture, messages = described, []
    found = FakeVoxTell.mask(fixture.values.shape)
    runtime = interactive.InteractiveRuntime()
    added = predict(runtime, fixture, tmp_path, [text()], "add.nii.gz", batches=[boundary(1)], progress=messages.append)
    assert isinstance(runtime._voxtell, FakeVoxTell)
    runtime.release()
    assert runtime._voxtell is None
    np.testing.assert_array_equal(nib.load(tmp_path / "add.nii.gz").dataobj, fixture.baseline | found)
    assert added["batch_statistics"] == [
        {"kind": "text", "include": True, "embedding": "bank", "found_voxels": 6, "patches": 1, "seconds": 0.0, "on_device": True, "changed_voxels": 4}
    ]
    assert added["last_changed_bbox_ijk"] == [[5, 9], [5, 6], [5, 6]] and added["predictions_this_request"] == 1
    assert "voxtell_sha256" in added and "text_encoder_sha256" not in added and added["voxtell"]["text_encoder"] is None
    assert FakeVoxTell.calls == [("liver", True, "gpu:0")] and not any("liver" in message for message in messages)
    removed = predict(interactive.InteractiveRuntime(), fixture, tmp_path, [text(False)], "remove.nii.gz", batches=[boundary(1)])
    np.testing.assert_array_equal(nib.load(tmp_path / "remove.nii.gz").dataobj, fixture.baseline & ~found)
    assert removed["batch_statistics"][0]["changed_voxels"] == 2
    # Start from an empty mask, then Include: the description replaces the segment.
    predict(interactive.InteractiveRuntime(), fixture, tmp_path, [text()], "replace.nii.gz", batches=[boundary(1)], options={"start_empty": True})
    np.testing.assert_array_equal(nib.load(tmp_path / "replace.nii.gz").dataobj, found)
    free = predict(interactive.InteractiveRuntime(), fixture, tmp_path, [text(words="the kidney of mr smith")], "free.nii.gz", batches=[boundary(1)])
    assert free["voxtell"]["text_encoder"]["sha256"] == free["text_encoder_sha256"] and free["voxtell_sha256"] == added["voxtell_sha256"]
    plain = predict(interactive.InteractiveRuntime(), fixture, tmp_path, [fixture.point("one", [7, 8, 9])], "plain.nii.gz", batches=[boundary(1)])
    assert not {"voxtell_sha256", "text_encoder_sha256", "voxtell"} & set(plain)


def test_a_search_finds_a_phrase_without_nninteractive_and_leaves_a_warm_correction_alone(described, tmp_path):
    fixture, messages = described, []
    runtime = interactive.InteractiveRuntime()
    found = runtime.find(fixture.ct, "liver", tmp_path / "found.nii.gz", messages.append, lambda: False)
    np.testing.assert_array_equal(nib.load(tmp_path / "found.nii.gz").dataobj, FakeVoxTell.mask(fixture.values.shape))
    np.testing.assert_allclose(nib.load(tmp_path / "found.nii.gz").affine, nib.load(fixture.ct).affine, atol=1e-5)
    assert found["found_voxels"] == 6 and found["device"] == "gpu:0" and "voxtell_sha256" in found and not any("liver" in message for message in messages)
    assert not fixture.sessions  # nnInteractive was never loaded
    point = fixture.point("one", [7, 8, 9])
    predict(runtime, fixture, tmp_path, [point], "first.nii.gz", batches=[boundary(1)])
    runtime.find(fixture.ct, "liver", tmp_path / "again.nii.gz", messages.append, lambda: False)
    after = predict(runtime, fixture, tmp_path, [point, fixture.point("two", [4, 5, 6])], "second.nii.gz", batches=[boundary(1), boundary(2)])
    assert after["reused_prompt_prefix"] and len(fixture.sessions) == 1
    with pytest.raises(interactive.SegmentationCancelled):
        runtime.find(fixture.ct, "liver", tmp_path / "cancelled.nii.gz", messages.append, lambda: True)
    assert not (tmp_path / "cancelled.nii.gz").exists()


def test_marks_after_a_description_refine_it_with_every_earlier_mark_and_a_restore_matches_the_warm_run(described, tmp_path):
    fixture = described
    prompts = [fixture.point("one", [7, 8, 9]), text(), fixture.point("two", [3, 4, 5], False)]
    history = [boundary(1), boundary(2), boundary(3)]
    warm, results = interactive.InteractiveRuntime(), {}
    for count in (1, 2, 3):
        results[count] = predict(warm, fixture, tmp_path, prompts[:count], f"warm-{count}.nii.gz", batches=history[:count])
    session = fixture.sessions[-1]
    # The description became the session's mask with no forward pass, and the mark before it still guides the next step.
    assert session.initial_modes == [False, False] and len(session.calls) == 2 and len(FakeVoxTell.calls) == 1
    assert [(list(item["payload"]), item["include"]) for item in session.calls[-1]["evidence"]] == [([7, 8, 9], True), ([3, 4, 5], False)]
    assert results[3]["reused_prompt_prefix"] and results[3]["batch_statistics"][0]["prediction_regions"] == 1
    after_text = tmp_path / "warm-2.nii.gz"

    def stored(**engine):
        identity = {key: results[2].get(key) for key in interactive.RESULT_IDENTITY}
        digest = interactive._sha256(interactive._identity(after_text))
        return {"mask_path": str(after_text), "mask_sha256": digest, "batches": 2, "engine": {**identity, **engine}}

    restored = predict(interactive.InteractiveRuntime(), fixture, tmp_path, prompts, "restored.nii.gz", batches=history, stored=stored())
    assert restored["restored"]["batches"] == 2 and len(FakeVoxTell.calls) == 1
    assert fixture.sessions[-1].calls[0]["evidence"] == session.calls[-1]["evidence"]
    np.testing.assert_array_equal(nib.load(tmp_path / "restored.nii.gz").dataobj, nib.load(tmp_path / "warm-3.nii.gz").dataobj)
    # Another VoxTell made the stored result: every step replays, the description too.
    replayed = predict(interactive.InteractiveRuntime(), fixture, tmp_path, prompts, "replayed.nii.gz", batches=history, stored=stored(voxtell_sha256="0" * 64))
    assert replayed["restored"] is None and replayed["replay_check"] == {"batches": 2, "changed_voxels": 0} and len(FakeVoxTell.calls) == 2
    np.testing.assert_array_equal(nib.load(tmp_path / "replayed.nii.gz").dataobj, nib.load(tmp_path / "warm-3.nii.gz").dataobj)


@pytest.mark.parametrize("words", ["liver", "the kidney of mr smith"])
def test_a_stored_description_step_restores_with_voxtells_files_moved_aside(described, tmp_path, words):
    fixture = described
    prompts, history = [text(words=words), fixture.point("one", [7, 8, 9])], [boundary(1), boundary(2)]
    first = predict(interactive.InteractiveRuntime(), fixture, tmp_path, prompts[:1], "first.nii.gz", batches=history[:1])
    assert ("text_encoder_sha256" in first) == (words != "liver")
    # A restore needs only the stored mask; whether the encoder was used is what the run recorded.
    (voxtell.voxtell_dir() / voxtell.LABELS).unlink()
    digest = interactive._sha256(interactive._identity(tmp_path / "first.nii.gz"))
    engine = {key: first.get(key) for key in interactive.RESULT_IDENTITY}
    stored = {"mask_path": str(tmp_path / "first.nii.gz"), "mask_sha256": digest, "batches": 1, "engine": engine}
    result = predict(interactive.InteractiveRuntime(), fixture, tmp_path, prompts, "next.nii.gz", batches=history, stored=stored)
    assert result["restored"]["batches"] == 1 and len(FakeVoxTell.calls) == 1
    assert result.get("text_encoder_sha256") == first.get("text_encoder_sha256") and result["voxtell_sha256"] == first["voxtell_sha256"]


def test_a_description_is_an_apply_step_of_its_own(described, tmp_path):
    fixture = described
    point = fixture.point("one", [7, 8, 9])
    for prompts, history in (
        ([point, text()], [boundary(2)]),
        ([text()], [boundary(1, full=True)]),
        ([text()], [boundary(1, guard=True)]),
        ([text()], [boundary(1) | {"legacy": True}]),
    ):
        with pytest.raises(ValueError, match="of its own"):
            predict(interactive.InteractiveRuntime(), fixture, tmp_path, prompts, batches=history)
    assert fixture.sessions == [] and FakeVoxTell.calls == []
