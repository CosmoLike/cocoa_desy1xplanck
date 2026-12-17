"""Check the accepted range of integration_accuracy, with no cosmology.

integration_accuracy is an accuracy level, not a node count. Every
quadrature of the shared core reads its magnitude |level| and picks a
fixed number of Gauss-Legendre nodes from a table; level 0 already uses
a nonzero number of nodes. Negative levels are accepted because the
emulated-vector route of the likelihood (use_emulator = 1) asks for
level -1, which therefore behaves as level 1.

Most node tables stop growing at level 7 (8192 nodes). The rule of the
cross-bin galaxy-clustering pairs grows more slowly, 128 + 64 |level|
nodes per panel, and reaches the same 8192-node cap at level 126.
init_accuracy_boost (cosmolike_core, generic_interface.cpp) therefore
accepts [-126, 126] and exits the process outside it.

These checks take seconds. They catch a settings error before the slow
accuracy checks of test_accuracy.py spend minutes on it.
"""
from pathlib import Path
import os
import sys

import cocoa_test_utils as settings
from shared_test_units.worker_process import run_worker


def test_joint_shear_references():
    """Require extended shear references for joint LCDM and w0wa probes."""
    from accuracy_run import CASES

    extended = {name for name, case in CASES.items() if case.extend_shear_quadrature}
    assert extended == {
        "3x2pt",
        "3x2pt_tatt",
        "6x2pt",
        "6x2pt_tatt",
        "w0wa_shear",
        "w0wa_6x2pt",
    }


def test_high_accuracy_uses_supported_ladder():
    """Keep every pushed integration level of test_accuracy.py in [0, 126].

    HIGH_ACCURACY_LIKELIHOOD (the all-knobs checks) and the one-knob
    rows of ACCURACY_KNOBS (cocoa_test_utils.py) are read without the
    compiled library. A failure names the knob row whose level the
    native guard below would refuse.
    """
    assert 0 <= settings.HIGH_ACCURACY_LIKELIHOOD["integration_accuracy"] <= 126
    for (
        name,
        overrides,
        unused,
    ) in settings.ACCURACY_KNOBS:
        if "integration_accuracy" in overrides:
            assert 0 <= overrides["integration_accuracy"] <= 126, name


def test_native_accuracy_guard():
    """Accept levels -1, 10 and 62; refuse +-127 with the range message.

    Each level runs in its own Python process, because a refused level
    exits that process (and would end pytest with it). The process uses
    one OpenMP and one BLAS thread: no cosmology is computed. A failure
    means the guard in init_accuracy_boost changed: an accepted level
    exits, or +-127 is accepted or exits without the message
    "must be in [-126, 126]".
    """
    project = Path(__file__).resolve().parents[2]
    environment = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    for level in (
        -1,
        10,
        62,
        -127,
        127,
    ):
        command = (
            "import sys; sys.path.insert(0, "
            + repr(str(project.parents[1] / "external_modules/code/cosmolike_core"))
            + "); from shared_test_units.worker_process import RANK_CPUS; "
            "sys.path.insert(0, " + repr(str(project / "interface")) + "); "
            "import cosmolike_desy1xplanck_interface as ci; "
            "ci.initial_setup(); "
            "ci.init_accuracy_boost(accuracy_boost=1., integration_accuracy="
            + str(level) + ")"
        )
        result = run_worker(
            [
                sys.executable,
                "-c",
                command,
            ],
            env=environment,
            capture_output=True,
            text=True,
        )
        if 126 >= abs(level):
            assert 0 == result.returncode, result.stdout + result.stderr
        else:
            assert 0 != result.returncode
            assert "must be in [-126, 126]" in result.stdout + result.stderr
