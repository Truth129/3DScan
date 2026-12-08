"""Suite-wide isolation from this machine's own configuration."""

import os

import pytest

# Each pytest-xdist worker has a core, so it gets one BLAS thread: more oversubscribe the machine
# and slow the suite by half. This runs before any test module imports NumPy.
if "PYTEST_XDIST_WORKER" in os.environ:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")


@pytest.fixture(scope="session", autouse=True)
def no_machine_inference_state(tmp_path_factory):
    """One unproven path, whatever this checkout holds, here and in every child a test spawns.

    A test that wants added paths or a default proof points the variable at its own. The proof
    has its own folder, so a test that writes one can never read as an added path.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SCAN3D_INFERENCE_PATH_DIR", str(tmp_path_factory.mktemp("no-inference-paths")))
        patch.setenv("SCAN3D_GPU_PROOF", str(tmp_path_factory.mktemp("no-gpu-proof") / "gpu-proof.json"))
        patch.delenv("SCAN3D_DEVICE", raising=False)  # With cpu set, the default row reads CPU.
        yield
