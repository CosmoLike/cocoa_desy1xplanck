"""Check the likelihood's data wiring independently of the compiled code.

The frozen-reference tests compare chi2 with values stored at freeze
time. A reader bug that was already present when the references were
frozen passes all of them. These two checks rebuild the same numbers
from the files with numpy instead:

  1. Mask, data and covariance. Read the mask, the data vector and the
     covariance that the ".dataset" file names (the small text file
     listing which data files the likelihood reads), keep the retained
     rows, and compare residual^T C^-1 residual (numpy.linalg.solve on
     the retained block) with -2 ln L from the compiled likelihood. A
     failure means the likelihood reads a file wrongly, or inverts the
     full covariance instead of the retained block (the inverse of a
     block differs from the block of the inverse).
  2. The scored vector. The data vector get_datavector returns at the
     frozen point, scored again with compute_logp, must reproduce the
     log-likelihood of the Cobaya evaluation at the same point.

The model is the frozen 6x2pt configuration (example2, NLA): its
dataset reads tests/frozen/data/, the pinned DES Y3 × Planck PR4 files.
The covariance file gives the row, column and covariance of each entry.
The C reader scales the final CMB-lensing auto block by
the dataset's Hartlap factor before inverting the retained covariance.

To run (from the Cocoa/ folder, cocoa environment active,
start_cocoa.sh sourced):

    python -m pytest -s ./projects/desy1xplanck/tests/data_vector/test_native_likelihood.py
"""

import os

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ.setdefault(
    "OMP_NUM_THREADS", os.environ.get("COCOA_TEST_OMP_THREADS", "4"))

import sys

import numpy as np
import pytest
from getdist import IniFile
from pathlib import Path

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u
from shared_test_units.native_likelihood_suite import (
    check_fiducial_likelihood_matches_its_vector,
    check_mask_data_and_quadratic_form,
)

# The frozen configuration under test: example2 is the 6x2pt
# combination (desy1xplanck.combo_6x2pt) in its NLA variant.
EXAMPLE = "example2"


@pytest.fixture(scope="module")
def likelihood():
    """Build the frozen 6x2pt model once and evaluate its frozen point.

    scope="module" builds the model once and shares it among the tests
    of this file. The code after yield runs when the last test
    finishes and closes the model.

    Returns (through yield):
      (likelihood instance, Cobaya model, sampled point, the Cobaya
      evaluation result at that point, the full input dictionary of
      the point including fixed and derived inputs).
    """
    u.require_cocoa_environment()
    u.verify_frozen()
    info = u.load_frozen_info(EXAMPLE, tatt=False)
    name = u.EXAMPLES[EXAMPLE]["likelihood"]
    model = u.make_model(info)
    try:
        instance = model.likelihood[name]
        point = u.build_point(
            model,
            EXAMPLE,
            tatt=False,
        )
        result = model.logposterior(point, cached=False)
        # check_sampled orders the point as Cobaya does; to_input adds
        # the fixed and derived input parameters, the full set of
        # keyword arguments Cobaya hands the likelihood
        ordered = model.parameterization.check_sampled(point)
        inputs = dict(model.parameterization.to_input(ordered))
        yield (
            instance,
            model,
            point,
            result,
            inputs,
        )
    finally:
        model.close()



def _adjust_cmb_covariance(instance, covariance):
    """Undo the CMB block Hartlap scale applied by the native reader."""
    ini = IniFile(str(Path(instance.path) / instance.data_file))
    nbins_kk = ini.int("nbp_kk")
    nvar_kk = ini.float("hartlap_nvar_kk")
    alpha = (nvar_kk - nbins_kk - 2.0) / (nvar_kk - 1.0)
    covariance[-nbins_kk:, -nbins_kk:] /= alpha


def test_mask_data_and_quadratic_form(likelihood):
    """Rebuild the retained covariance and check native sampler inputs."""
    import cosmolike_desy1xplanck_interface as ci
    check_mask_data_and_quadratic_form(
        likelihood, ci, covariance_adjuster=_adjust_cmb_covariance,
        check_sampler_inputs=True,
    )


def test_fiducial_likelihood_matches_its_vector(likelihood):
    """Rescore the vector returned at the frozen point."""
    check_fiducial_likelihood_matches_its_vector(likelihood, u)
