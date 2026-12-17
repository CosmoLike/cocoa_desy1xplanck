"""Check ownership of loaded measurements, baryon PCs and FAST-PT tables.

The 6×2pt data vector carries a mask and covariance for its angular
and bandpower bins. Baryon principal components (PCs) add a correction in that same
layout. The perturbation tables (FAST-PT: the one-loop integrals of the
galaxy-bias and TATT intrinsic-alignment terms) hold either the native
C calculation or a table installed from Python. A notebook can switch
any of these settings in one process, and each switch must either keep
the prediction valid or stop with a message that names the fix.
Ownership means that the library records what each table belongs to
(the binning the measurements were read with, the PCs of the current
model, the producer of a FAST-PT table) and refuses a computation when
that no longer matches.

Each sequence first evaluates the example2 (6×2pt, NLA) frozen
configuration, so it starts from a real likelihood state. The reference
is that same process's own baseline vector, not a frozen file: a
restored setting must reproduce it bit for bit. The tests run each
sequence in a separate interpreter (this file started as a script with
the sequence name) because the native library exits the process when
the requested state is missing or out of date; pytest only reads the
exit code and the printed diagnostic. A failure prints the worker's
output: a refusal that did not happen means a prediction was computed
from mismatched state; a restored state that differs from the baseline
means a switch left state behind.

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python -m pytest -s ./projects/desy1xplanck/tests/data_vector/test_cache_transitions.py
"""

from pathlib import Path
import sys

# The shared cache checks run this file in a separate interpreter for
# native calls that intentionally abort on mismatched state.
sys.path.insert(0, str(Path(__file__).resolve().parents[4] /
                       "external_modules/code/cosmolike_core"))
from shared_test_units.cache_transition_suite import (
    build_cache_transition_test,
    run_sequence,
)


def _load_interface():
    import cosmolike_desy1xplanck_interface as ci
    return ci


test_native_cache_transition = build_cache_transition_test(__file__)


if __name__ == "__main__":
    run_sequence(
        sys.argv[1],
        tests_dir=Path(__file__).resolve().parents[1],
        interface_loader=_load_interface,
        thread_variable="COCOA_TEST_OMP_THREADS",
    )
