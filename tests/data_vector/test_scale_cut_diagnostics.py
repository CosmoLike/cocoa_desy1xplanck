"""Unit test: the scale-cut diagnostic functions (cosmo2D_scuts).

These are the notebook-facing derivative diagnostics of
arXiv:2011.06469, eq. 17: the normalized Fourier derivative
dlnC_ss/dlnk (how much of the shear spectrum comes from the matter
power at wavenumber k), its real-space sibling dlnxi_pm/dlnk, and the
response functions rf_C_ss and rf_xi that accumulate |dln X/dlnk| up
to a cutoff wavenumber. They are computed by the batch engines of
cosmo2D_scuts.c (dC_ss_dlnk_tomo_limber_work and the Gauss-Legendre
node arrays of the RF functions). A response function is the fraction
of a shear spectrum (or correlation function) that comes from
wavenumbers below a cutoff k. Each function has two overloads: a scalar
one (one k, one l or angular bin, one bin pair) and an array one (all
at once).

The multipoles l <= 20 take a separate low-l branch of rf_C_ss: if k
underflowed to 0 inside its normalization integrand there, the k > 0
guard would stop the process with exit(1), which also kills a Jupyter
kernel running the function. The low multipoles in ELL keep that
branch under test.

Checks, all in one process on the frozen TATT cosmic-shear fiducial:
  1. every scalar and array overload returns finite values;
  2. the scalar overloads agree with the matching array-overload
     entries (they run the same batch engines);
  3. the response functions lie in [0, 1] up to quadrature slack and
     grow with the cutoff wavenumber.

Why: the notebooks choose scale cuts from these functions. A failure
names the function whose overloads disagree, or whose values are not
finite or leave [0, 1].

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python -m pytest -s -v \\
        ./projects/desy1xplanck/tests/data_vector/test_scale_cut_diagnostics.py

Started as a script, the file draws the response figure instead:
--plot FIGURE.png evaluates the model and saves the figure with its
arrays in FIGURE.npz (--samples N log-spaced wavenumbers, 497 by
default); --redraw FIGURE.png draws it again from FIGURE.npz, without a
model.
"""
import os
from pathlib import Path
import sys

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load;
# setdefault sets 4 only when the variable is not already set
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pytest

# cocoa_test_utils resolves because tests/conftest.py puts the tests
# folder on the import path before pytest imports this module
if "__main__" == __name__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cocoa_test_utils as u

from shared_test_units.scale_cut_suite import (
    build_rf_xi_test,
    test_dlnC_ss_dlnk,
    test_dlnxi_dlnk,
    test_rf_C_ss,
)

def _shear_model():
    """Initialize the frozen Example1 TATT fiducial shared by the tests and figure.

    Returns:
      the Cobaya model, after one evaluation at the fiducial. The C
      library keeps the tables of that evaluation, which the tests read.
    """
    info = u.load_frozen_info("example1", tatt=True)
    model = u.make_model(info)
    point = u.build_point(
        model,
        "example1",
        tatt=True,
    )
    u.evaluate_chi2(model, point)
    return model


@pytest.fixture(scope="module")
def shear_state():
    """Leave the compiled interface at the common cosmic-shear fiducial.

    A pytest fixture: pytest calls it once for this module
    (scope="module") and passes its return value to every test that has
    an argument named shear_state.

    Returns:
      the compiled interface cosmolike_desy1xplanck_interface.
    """
    _shear_model()
    import cosmolike_desy1xplanck_interface as ci
    return ci


test_rf_xi = build_rf_xi_test(check_xm_bounds=False)


# Started as a script: the --plot / --redraw figure command of the
# module docstring. pytest imports the module instead, so this block
# stays idle under pytest.
if "__main__" == __name__:
    from shared_test_units.figures import shear_response_main
    shear_response_main(u=u)
