"""The pinned nnInteractive session itself, on the CPU, with a stand-in network.

The fakes in the other suites imitate the session internals that `interactive_batch` uses, so they
keep passing when an upgrade moves one. This drives the installed package. CI installs no PyTorch
and skips it.
"""

from importlib import metadata
from types import SimpleNamespace

import numpy as np
import pytest

from scan3d import interactive
from scan3d import interactive_batch as batch

torch = pytest.importorskip("torch")
pytest.importorskip("nnInteractive.inference.inference_session")
if metadata.version("nnInteractive") != batch.SUPPORTED_ENGINE_VERSION:
    pytest.skip("Another nnInteractive version is installed", allow_module_level=True)

SHAPE, PATCH = (72, 72, 72), 32
# The channels nnInteractive_v2.0 declares in its inference_info.json.
CHANNELS = {"prev_seg": 0, "bbox2d": [1, 2], "lasso": [3, 4], "points": [5, 6], "scribble": [5, 6]}


class Network:
    """Calls every bright voxel of its patch foreground, and keeps the inputs it was given."""

    def __init__(self):
        self.inputs = []

    def __call__(self, patch):
        self.inputs.append(patch[0].numpy().copy())
        bright = torch.where(patch[:, :1] > 0, 5.0, -5.0)
        return torch.cat((-bright, bright), dim=1)


def start(initial, network):
    """A session holding a bright rod, longer than a patch, and `initial` as its mask."""
    from nnInteractive.interaction.point import PointInteraction_stub

    session = interactive._new_session({})
    session.network, session.configuration_manager = network, SimpleNamespace(patch_size=[PATCH] * 3)
    session.point_interaction, session.interaction_decay, session.pad_mode_data = PointInteraction_stub(4, True), 0.98, "constant"
    session._apply_capability({"channel_mapping": CHANNELS, "interaction_channels": 6})
    # The real margin is for a 192-voxel patch, and wider than half of this one.
    session.REFINEMENT_PATCH_MARGIN = (4, 4, 4)
    # Upstream's own check that no write escaped the regions the network is fed.
    session.VALIDATE_INTERACTION_REGIONS = True
    image = np.full(SHAPE, -100, dtype=np.int16)
    image[:, 24:48, 24:48] = 100
    session.set_image(image[None])
    target = np.zeros(SHAPE, dtype=np.uint8)
    session.set_target_buffer(target)
    session.add_initial_seg_interaction(initial, run_prediction=False)
    return session, target


@pytest.fixture
def settings():
    with interactive._kernel_settings():
        yield


def marks():
    line = np.ones((6, 1, 1), dtype=np.uint8)
    square = np.ones((8, 8, 1), dtype=np.uint8)
    return [
        {"id": "a", "kind": "point", "voxel": [36, 36, 36], "include": True},
        {"id": "b", "kind": "bbox", "bbox_ijk": [[30, 40], [30, 40], [36, 37]], "include": True},
        {"id": "c", "kind": "scribble", "image": line, "interaction_bbox": [[33, 39], [30, 31], [36, 37]], "include": False},
        {"id": "d", "kind": "lasso", "image": square, "interaction_bbox": [[32, 40], [32, 40], [38, 39]], "include": False},
    ]


@pytest.mark.parametrize("autozoom", [True, False])
@pytest.mark.parametrize("include", [True, False])
def test_the_guard_keeps_polarity_and_the_engine_is_fed_the_mask_the_reader_sees(settings, autozoom, include):
    initial = np.zeros(SHAPE, dtype=bool)
    initial[30:40, 28:44, 28:44] = True  # Inside the rod.
    initial[30:40, 50:51, 30:40] = True  # A dark part near the mark, which the network always drops.
    network = Network()
    session, target = start(initial, network)
    mark = {"id": "a", "kind": "point", "voxel": [36, 36, 36], "include": include}
    snapshot = batch.polarity_snapshot(target)
    stats = batch.register_and_predict(session, [mark], lambda message: None, lambda: False, autozoom=autozoom)
    assert (len(network.inputs) > 1) == autozoom  # The rod leaves the first patch, so AutoZoom refines in several.
    unguarded = target.astype(bool)
    assert (initial & ~unguarded).any() and (unguarded & ~initial).any() and stats["prediction_calls"] == 1
    assert batch.guard_polarity(session, target, snapshot, include)["reverted_voxels"] > 0
    np.testing.assert_array_equal(target.astype(bool), unguarded | initial if include else unguarded & initial)
    # AutoZoom's blended probabilities never leave its own cache: both copies of the mask are binary and agree.
    assert set(np.unique(target)) == {0, 1}
    np.testing.assert_array_equal(session.interactions[0], target)
    network.inputs.clear()
    batch.register_and_predict(session, [{**mark, "id": "b"}], lambda message: None, lambda: False, autozoom=False)
    np.testing.assert_array_equal(network.inputs[0][1], (unguarded | initial if include else unguarded & initial)[20:52, 20:52, 20:52])


def test_marks_reach_their_channels_and_survive_a_refinement_and_a_cold_restore_byte_for_byte(settings):
    initial = np.zeros(SHAPE, dtype=bool)
    initial[30:40, 28:44, 28:44] = True
    network = Network()
    session, target = start(initial, network)
    batch.register_and_predict(session, marks(), lambda message: None, lambda: False, autozoom=False)
    written = session.interactions[:]
    # Include box, Exclude lasso, Include point and Exclude scribble; nothing in the opposite channels.
    assert [bool(written[channel].any()) for channel in range(1, 7)] == [True, False, False, True, True, True]
    assert session.new_interaction_centers == [] == session.new_interaction_zoom_out_factors
    after = target.copy()
    refined = batch.refine_whole_mask(session, lambda message: None, lambda: False, marks=marks())
    assert refined["kept_marks"] == 4
    np.testing.assert_array_equal(session.interactions[1:], written[1:])
    cold, restored = start(after.astype(bool), network)
    batch.keep_marks(cold, marks(), lambda: False)
    np.testing.assert_array_equal(cold.interactions[:], written)
    np.testing.assert_array_equal(restored, after)
    assert cold.current_interaction_intensity == session.current_interaction_intensity
