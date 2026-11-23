"""VoxTell v1.1 in the AI worker: a described structure as a mask on the reference CT's own voxels.

Upstream's predictor constructor downloads by default, unpickles its checkpoint, imports the
classes its plans name and turns on convolution benchmarking. This builds the same predictor
without that constructor: files only from the pinned folders, each checked against its pinned
hash first, and the weights loaded as weights only. The scan goes in with its axes reordered and
flipped to RAS, as VoxTell's own reader gives it, and the mask comes back the same way, so no
voxel is resampled. A description never reaches progress text, errors or logs.

The module itself imports no PyTorch, VoxTell or transformers; only the worker's calls do.
"""

from __future__ import annotations

from functools import lru_cache
import gc
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import time

import numpy as np

from . import voxtell
from .fileio import hash_file
from .nnunet_models import MODELS, model_dir
from .nnunet_worker import model_input, native_labels
from .segmentation import SegmentationCancelled


MODEL_REPOSITORY = "mrokuss/VoxTell"
PLANS = "voxtell_v1.1/plans.json"
CHECKPOINT = "voxtell_v1.1/fold_0/checkpoint_final.pth"
BANK = "embeddings/voxtell_v1.1/text_embeddings.npz"
ENCODER_REPOSITORY = "Qwen/Qwen3-Embedding-4B"
# The network only takes 192-cubed patches: its decoder and position embedding are sized for them.
PATCH = [192, 192, 192]
EMBEDDING_SIZE = 2560


@lru_cache(maxsize=64)
def _digest(path: str, size: int, mtime_ns: int) -> str:
    return hash_file(path)


def _file_sha256(path: Path) -> str | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return _digest(str(path), stat.st_size, stat.st_mtime_ns)


def _verified(model) -> Path:
    """The model's folder once every pinned file matches its hash, checked once per file version per process."""
    folder = model_dir(model)
    for name, expected in model.files.items():
        found = _file_sha256(folder / name)
        if found is None:
            raise ValueError(f"{model.name} file {name} is missing; run scripts/download_segmentation_model.py {model.id} on the workstation")
        if found != expected:
            raise ValueError(f"{model.name} file {name} does not match its pinned checksum; nothing ran. Move {folder.name} aside and download it again")
    return folder


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _canonical_sha256(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def encoder_sha256() -> str:
    """The text encoder by its pinned files' hashes, the only files the engine loads."""
    return _canonical_sha256(MODELS[voxtell.ENCODER_ID].files)


def identity(encoder: bool) -> dict:
    """What made a run's description steps, for a stored result's identity.

    The pinned hashes name the files, because the engine loads only files that match them, so
    nothing here reads the model folders: a stored step restores with them moved aside.
    `encoder` is whether a step needed the text encoder, as its run recorded it, so a draft that
    never needed it keeps restoring where it is not installed.
    """
    model = MODELS[voxtell.MODEL_ID]
    made = {
        "voxtell_version": _version("voxtell"),
        "transformers_version": _version("transformers"),
        "tokenizers_version": _version("tokenizers"),
        "checkpoint_sha256": model.files[CHECKPOINT],
        "bank_sha256": model.files[BANK],
        "plans_sha256": model.files[PLANS],
        "engine_sha256": _file_sha256(Path(__file__)),
        # Its model_input and native_labels put the mask on the scan's own voxels.
        "geometry_sha256": _file_sha256(Path(__file__).with_name("nnunet_worker.py")),
    }
    result = {"voxtell_sha256": _canonical_sha256(made)}
    if encoder:
        result["text_encoder_sha256"] = encoder_sha256()
    return result


def provenance(encoder: bool) -> dict:
    model, encoder_model = MODELS[voxtell.MODEL_ID], MODELS[voxtell.ENCODER_ID]
    return {
        "model_id": model.id,
        "model_version": model.version,
        "model_repository": MODEL_REPOSITORY,
        "license": voxtell.LICENSE,
        "checkpoint_sha256": model.files[CHECKPOINT],
        "voxtell_version": _version("voxtell"),
        "transformers_version": _version("transformers"),
        "axis_order": "RAS",
        "text_encoder": (
            {"id": ENCODER_REPOSITORY, "version": encoder_model.version, "license": encoder_model.license, "sha256": encoder_sha256()} if encoder else None
        ),
    }


def model_values(image, affine):
    """The scan as VoxTell's reader gives it, (1, S, A, R) float32, and the transform that undoes it."""
    values, _, back = model_input(image, affine, "RAS")
    return values, back


def native_mask(mask, back) -> np.ndarray:
    """A (S, A, R) mask back on the scan's own i, j, k voxels."""
    return np.ascontiguousarray(native_labels(np.asarray(mask), back), dtype=bool)


def _offline():
    # Every file is local and pinned; upstream code must never reach the hub from this process.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


def _quiet():
    """No upstream progress bars: the worker's stderr is the service journal, and progress events count the parts.

    tqdm reads TQDM_DISABLE only when first imported, long before this in the worker, so the bars
    are turned off where upstream makes them.
    """
    from functools import partial

    import tqdm
    from transformers.utils import logging
    from voxtell.inference import predictor

    predictor.tqdm = partial(tqdm.tqdm, disable=True)
    logging.disable_progress_bar()


def _out_of_memory(torch, error) -> bool:
    # Upstream's patch thread re-raises a failure as a RuntimeError caused by it.
    while error is not None:
        if isinstance(error, torch.OutOfMemoryError):
            return True
        error = error.__cause__ or error.__context__
    return False


def _free(torch, device):
    gc.collect()
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.empty_cache()


# Encoder vectors of this process, by the encoder's pinned files and lower-case description, rounded
# as the bank's are. Not on VoxTell, so a released session does not load the 8 GB encoder again.
_ENCODED: dict[tuple[str, str], np.ndarray] = {}


class VoxTell:
    """One loaded VoxTell, kept between descriptions in the worker and dropped with its session."""

    def __init__(self):
        self._predictor = None
        self._index = self._vectors = None

    def find(self, image, affine, text, include, progress, cancelled, device):
        """VoxTell's mask for one description on the scan's own grid, and the step's statistics.

        `device` is the worker's device record, so VoxTell runs on nnInteractive's card. An empty
        mask is a valid answer: the structure was not found.
        """
        started = time.monotonic()
        voxtell.check(text)
        if cancelled():
            raise SegmentationCancelled("Finding the described structure was cancelled")
        vector, source = self._embedding(text, progress)
        prepared, back = self._prepare(image, affine, progress)
        masks, patches, on_device = self._segment(prepared, vector, progress, cancelled, device)
        found = native_mask(masks[0], back)
        return found, {
            "kind": "text",
            "include": include,
            "embedding": source,
            "found_voxels": int(np.count_nonzero(found)),
            "patches": patches,
            "seconds": time.monotonic() - started,
            "on_device": on_device,
        }

    def _bank(self, progress):
        if self._index is None:
            progress("Loading VoxTell")
            folder = _verified(MODELS[voxtell.MODEL_ID])
            with np.load(folder / BANK, allow_pickle=False) as data:
                labels, vectors = data["labels"], data["embeddings"]
            if vectors.ndim != 2 or vectors.shape[1] != EMBEDDING_SIZE or len(labels) != len(vectors):
                raise ValueError("The VoxTell phrase bank does not hold one vector per phrase")
            # Upstream lowercases the bank's phrases and every description before looking it up.
            self._index = {str(label).lower(): row for row, label in enumerate(labels)}
            self._vectors = vectors
        return self._index, self._vectors

    def _embedding(self, text, progress):
        """The description's vector, float16 as the bank's, and where it came from."""
        key = text.lower()
        index, vectors = self._bank(progress)
        if key in index:
            return vectors[index[key]], "bank"
        cached = (encoder_sha256(), key)
        if cached not in _ENCODED:
            _ENCODED[cached] = self._encode(key, progress)
        return _ENCODED[cached], "encoder"

    def _encode(self, text, progress):
        """Embed on the CPU as upstream does, then free the 4B encoder at once.

        Never on the GPU, which nnInteractive and VoxTell need. In bfloat16, as the checkpoint is
        stored: on the CPU it peaked at 7.9 GiB and took 0.2 s a phrase, against 23 GiB and 4 s in
        float32, and its vectors for eight bank phrases kept a cosine of at least 0.9998 to the
        bank's. Rounding to float16 as the bank is stored makes a first run and a repeat use the
        same vector.
        """
        progress("Reading the description with the text encoder")
        folder = _verified(MODELS[voxtell.ENCODER_ID])
        _offline()
        import torch
        from transformers import AutoModel, AutoTokenizer
        from voxtell.utils.text_embedding import last_token_pool, wrap_with_instruction

        _quiet()
        tokenizer = AutoTokenizer.from_pretrained(str(folder), padding_side="left", local_files_only=True)
        encoder = AutoModel.from_pretrained(str(folder), dtype=torch.bfloat16, local_files_only=True).eval()
        try:
            with torch.inference_mode():
                tokens = tokenizer(wrap_with_instruction([text]), padding=True, truncation=True, max_length=8192, return_tensors="pt")
                vector = last_token_pool(encoder(**tokens).last_hidden_state, tokens["attention_mask"]).float()[0].numpy()
        finally:
            del encoder, tokenizer
            gc.collect()
        return vector.astype(np.float16)

    def _load(self, progress):
        if self._predictor is not None:
            return self._predictor
        folder = _verified(MODELS[voxtell.MODEL_ID])
        progress("Loading the VoxTell network")
        _offline()
        import torch
        from nnunetv2.preprocessing.normalization.default_normalization_schemes import ZScoreNormalization
        from voxtell.inference.predictor import VoxTellPredictor
        from voxtell.model.voxtell_model import VoxTellModel

        _quiet()
        configuration = json.loads((folder / PLANS).read_text())["configurations"]["3d_fullres"]
        if list(configuration["patch_size"]) != PATCH:
            raise ValueError("The VoxTell plans name a patch size this network cannot take")
        # The four classes the plans name by string, given here instead of importing whatever they name.
        arguments = dict(
            configuration["architecture"]["arch_kwargs"], conv_op=torch.nn.Conv3d, norm_op=torch.nn.InstanceNorm3d, dropout_op=None, nonlin=torch.nn.LeakyReLU
        )
        network = VoxTellModel(
            input_channels=1,
            **arguments,
            decoder_layer=4,
            text_embedding_dim=EMBEDDING_SIZE,
            num_maskformer_stages=5,
            num_heads=32,
            query_dim=2048,
            project_to_decoder_hidden_dim=2048,
            deep_supervision=False,
        )
        weights = torch.load(folder / CHECKPOINT, map_location="cpu", weights_only=True, mmap=True)
        network.load_state_dict(weights["network_weights"])
        del weights
        network.eval()
        # Upstream's attributes, set as its constructor sets them; the network waits on the CPU.
        predictor = VoxTellPredictor.__new__(VoxTellPredictor)
        predictor.device = torch.device("cpu")
        predictor.normalization = ZScoreNormalization(intensityproperties={})
        predictor.tile_step_size = 0.5
        predictor.perform_everything_on_device = True
        predictor._text_encoding_model = None
        predictor.tokenizer = predictor.text_backbone = None
        predictor.max_text_length = 8192
        predictor.embedding_bank = None
        predictor.patch_size = list(PATCH)
        predictor.network = network
        self._predictor = predictor
        return predictor

    def _prepare(self, image, affine, progress):
        """Upstream's preprocessing of the scan in RAS (its crop, box and shape), and the transform back.

        Upstream makes its own float32 copy here. The raw one is freed on return, before the pass,
        rather than kept alive through it, and the retry reuses the preprocessed one.
        """
        predictor = self._load(progress)
        progress("Finding the described structure with VoxTell")
        values, back = model_values(image, affine)
        return predictor.preprocess(values), back

    def _segment(self, prepared, vector, progress, cancelled, device):
        """VoxTell's (1, S, A, R) mask, its patch count, and whether its sums stayed on the card.

        The rest of upstream's predict_single_image, after its preprocessing. The network is on
        the card only for its pass. If the card runs out of memory, the pass runs once more with
        its sums in main memory, as upstream's own server does.
        """
        predictor = self._load(progress)
        import torch
        from acvl_utils.cropping_and_padding.bounding_boxes import insert_crop_into_image
        from voxtell.inference.predictor import InferenceCancelled

        data, box, shape = prepared
        target = torch.device(f"cuda:{device['gpu_index']}") if "gpu_index" in device else torch.device("cpu")
        embeddings = torch.from_numpy(np.asarray(vector, dtype=np.float32).reshape(1, 1, -1))
        patches = [0]

        def report(done, total):
            patches[0] = total
            progress(f"Finding the described structure with VoxTell, {done} of {total} parts done")
            return not cancelled()

        def run():
            try:
                logits = predictor.predict_sliding_window_return_logits(data, embeddings.to(target), progress_callback=report)
            except InferenceCancelled:
                raise SegmentationCancelled("Finding the described structure was cancelled") from None
            # As upstream: logits above 0 (sigmoid above 0.5), thresholded where they are, and the
            # box put back in a scan-sized mask.
            with torch.no_grad():
                found = (logits > 0).cpu().numpy()
            del logits
            return insert_crop_into_image(np.zeros([found.shape[0], *shape], dtype=np.uint8), found, box)

        predictor.device, predictor.perform_everything_on_device = target, True
        try:
            retry = False
            try:
                masks = run()
            except Exception as error:
                if target.type == "cpu" or not _out_of_memory(torch, error):
                    raise
                retry = True
            # Outside the handler, so the failed pass's tensors are already released.
            if retry:
                predictor.network.to("cpu")
                _free(torch, target)
                progress("VoxTell ran out of GPU memory; trying again with less on the GPU")
                predictor.perform_everything_on_device = False
                masks = run()
            return masks, patches[0], target.type != "cpu" and predictor.perform_everything_on_device
        finally:
            predictor.network.to("cpu")
            predictor.device, predictor.perform_everything_on_device = torch.device("cpu"), True
            _free(torch, target)
