"""VoxTell's metadata, phrase bank and engine boundary, with stand-in files and no PyTorch, VoxTell or transformers."""

import builtins
from dataclasses import replace
from importlib import metadata
import json

import nibabel as nib
import numpy as np
import pytest

from scan3d import nnunet_models, voxtell, voxtell_engine
from scan3d.fileio import hash_file


PHRASES = [
    "renal vein",
    "renal artery",
    "left renal vein",
    "adrenal gland",
    "suprarenal gland",
    "liver",
    "central pulmonary arterial  trunk segment",
    "left kidny",
    "left kidney",
    "kidney",
]


def versions(found):
    def version(name):
        if name not in found:
            raise metadata.PackageNotFoundError(name)
        return found[name]

    return version


@pytest.fixture
def bank(tmp_path, monkeypatch):
    """VoxTell installed with stand-in weights and a small phrase bank, with its real file names."""
    monkeypatch.setenv("SCAN3D_SEGMENTATION_MODELS", str(tmp_path / "models"))
    folder = voxtell.voxtell_dir()
    contents = {voxtell_engine.PLANS: b"{}", voxtell_engine.CHECKPOINT: b"weights", voxtell.LABELS: json.dumps(PHRASES).encode()}
    for name, value in contents.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(value)
    vectors = np.random.default_rng(3).normal(size=(len(PHRASES), voxtell_engine.EMBEDDING_SIZE)).astype(np.float16)
    np.savez(folder / voxtell_engine.BANK, labels=np.array(PHRASES), embeddings=vectors)
    model = nnunet_models.MODELS["voxtell"]
    assert set(model.files) == {*contents, voxtell_engine.BANK}
    monkeypatch.setitem(nnunet_models.MODELS, model.id, replace(model, files={name: hash_file(folder / name) for name in model.files}))
    monkeypatch.setattr(metadata, "version", versions({"voxtell": voxtell.PACKAGE_VERSION, "transformers": "5.24.0"}))
    return vectors


def test_status_reads_only_metadata_and_files_and_says_how_to_install(bank, monkeypatch, tmp_path):
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.partition(".")[0] in ("torch", "transformers", "voxtell"):
            raise AssertionError("Readiness imported " + name)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    state = voxtell.status()
    assert state == {
        "available": True,
        "reason": None,
        "installed": True,
        "model_available": True,
        "free_text": False,
        "phrases": len(PHRASES),
        "license": "CC BY-NC-SA 4.0",
        "model_id": "voxtell",
        "version": "hf-4e3afba",
    }
    monkeypatch.setattr(metadata, "version", versions({}))
    state = voxtell.status()
    assert not state["available"] and not state["installed"] and "install" in state["reason"] and str(tmp_path) not in str(state)
    monkeypatch.setattr(metadata, "version", versions({"voxtell": "0.2.0", "transformers": "5.24.0"}))
    assert voxtell.PACKAGE_VERSION in voxtell.status()["reason"]


def test_suggestions_put_phrases_the_fragment_starts_first_then_words_then_any_match(bank):
    assert voxtell.suggest("ren") == ["renal vein", "renal artery", "left renal vein", "adrenal gland", "suprarenal gland"]
    assert voxtell.suggest("  REN ", limit=2) == ["renal vein", "renal artery"]
    assert voxtell.suggest("renal v") == ["renal vein", "left renal vein"]
    assert voxtell.suggest(" ") == [] and voxtell.suggest("ren", limit=0) == []
    # A phrase with a double space could never be sent as typed.
    assert voxtell.suggest("trunk") == []
    # A misspelling's word is in few phrases, so it follows the phrase it misspells, though shorter.
    assert voxtell.suggest("left kid") == ["left kidney", "left kidny"]


def test_a_refused_description_is_never_repeated(bank, monkeypatch):
    voxtell.check("Liver")
    with pytest.raises(ValueError) as refused:
        voxtell.check("the kidney of mr smith")
    assert str(refused.value) == voxtell.UNKNOWN
    for name in nnunet_models.MODELS["qwen3_embedding_4b"].files:
        (voxtell.encoder_dir() / name).parent.mkdir(parents=True, exist_ok=True)
        (voxtell.encoder_dir() / name).write_bytes(b"stand-in")
    voxtell.check("the kidney of mr smith")
    monkeypatch.setattr(metadata, "version", versions({}))
    with pytest.raises(ValueError, match="not installed") as refused:
        voxtell.check("the kidney of mr smith")
    assert "smith" not in str(refused.value)


def test_free_text_vectors_outlive_a_released_voxtell(bank, monkeypatch):
    encoded = []

    def encode(self, text, progress):
        encoded.append(text)
        return np.ones(voxtell_engine.EMBEDDING_SIZE, dtype=np.float16)

    monkeypatch.setattr(voxtell_engine.VoxTell, "_encode", encode)
    monkeypatch.setattr(voxtell_engine, "_ENCODED", {})
    # A released session drops its VoxTell; the next one is new.
    for _ in range(2):
        assert voxtell_engine.VoxTell()._embedding("Free Text", lambda message: None)[1] == "encoder"
    assert encoded == ["free text"]


def test_a_changed_file_stops_voxtell_naming_the_file_not_the_description(bank):
    (voxtell.voxtell_dir() / voxtell_engine.PLANS).write_bytes(b'{"changed": true}')
    with pytest.raises(ValueError, match="voxtell_v1.1/plans.json does not match") as refused:
        voxtell_engine.VoxTell().find(None, None, "liver", True, lambda message: None, lambda: False, {"selected_device": "cpu"})
    assert "liver" not in str(refused.value)


def test_voxtell_sees_the_scan_in_ras_and_its_mask_returns_to_the_scans_own_reflected_oblique_grid(bank, monkeypatch):
    shape = (6, 7, 8)
    # Columns point posterior, superior and right, each tilted: one reflection, so not a rotation of RAS.
    affine = np.array([[0.1, 0.0, 0.9, 34.0], [-1.2, 0.15, 0.0, -71.0], [0.0, 1.1, 0.2, 14.0], [0.0, 0.0, 0.0, 1.0]])
    assert np.linalg.det(affine[:3, :3]) < 0
    world = (affine[:3, :3] @ np.indices(shape).reshape(3, -1) + affine[:3, 3:]).reshape(3, *shape)
    # Values along R, A and S each grow along VoxTell's last, middle and first axis.
    for coordinate, axis in zip(world, (2, 1, 0)):
        values, back = voxtell_engine.model_values(nib.Nifti1Image(coordinate.astype(np.float32), affine), affine)
        assert values.shape[0] == 1 and np.diff(values[0], axis=axis).min() > 0
        np.testing.assert_array_equal(voxtell_engine.native_mask(values[0] > np.median(values), back), coordinate > np.median(coordinate))
    seen = {}

    class Predictor:
        # Upstream's preprocessing less its crop and z-score, so the stand-in mask thresholds the scan.
        @staticmethod
        def preprocess(values):
            return values, None, values.shape[1:]

    def segment(self, prepared, vector, progress, cancelled, device):
        seen.update(vector=vector, device=device)
        return (prepared[0] > np.median(prepared[0])).astype(np.uint8), 1, False

    monkeypatch.setattr(voxtell_engine.VoxTell, "_load", lambda self, progress: Predictor)
    monkeypatch.setattr(voxtell_engine.VoxTell, "_segment", segment)
    messages = []
    found, stats = voxtell_engine.VoxTell().find(
        nib.Nifti1Image(world[0].astype(np.float32), affine), affine, "Liver", False, messages.append, lambda: False, {"selected_device": "cpu"}
    )
    np.testing.assert_array_equal(found, world[0] > np.median(world[0]))
    np.testing.assert_array_equal(seen["vector"], bank[PHRASES.index("liver")])
    assert {key: stats[key] for key in ("kind", "include", "embedding", "found_voxels", "patches", "on_device")} == {
        "kind": "text",
        "include": False,
        "embedding": "bank",
        "found_voxels": int(found.sum()),
        "patches": 1,
        "on_device": False,
    }
    assert not any("iver" in message for message in messages)
