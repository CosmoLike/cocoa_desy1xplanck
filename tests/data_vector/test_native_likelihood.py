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


def _read_covariance(
    path,  # the covariance file the dataset names
    ndata,  # the full data-vector length (masked entries included)
):
    """Rebuild the full covariance matrix from a CosmoLike covariance file.

    Each line of the file holds one matrix entry. The supported formats
    are the three the C reader accepts:
      - 3 columns: i, j, value;
      - 4 columns: i, j, Gaussian part, non-Gaussian part;
      - 10 columns: i, j, theta_i, theta_j, four bin indices, Gaussian
        part, non-Gaussian part.
    The value of an entry is the sum of its parts. Filling both (i, j)
    and (j, i) rebuilds the symmetric matrix whether the file lists one
    triangle or both.

    Arguments:
      path  = the covariance file the dataset names.
      ndata = the full data-vector length (masked entries included).

    Returns:
      the (ndata, ndata) covariance matrix.

    Raises:
      AssertionError when the file has another number of columns.
    """
    entries = np.loadtxt(path)
    ncolumns = entries.shape[1]
    if 3 == ncolumns:
        values = entries[:, 2]
    elif 4 == ncolumns:
        values = entries[:, 2] + entries[:, 3]
    elif 10 == ncolumns:
        values = entries[:, 8] + entries[:, 9]
    else:
        raise AssertionError(
            f"{path} has {ncolumns} columns; the CosmoLike covariance "
            "format has 3, 4 or 10")
    covariance = np.zeros((ndata, ndata))
    i = entries[:, 0].astype(int)
    j = entries[:, 1].astype(int)
    covariance[i, j] = values
    covariance[j, i] = values
    return covariance


def test_mask_data_and_quadratic_form(likelihood):
    """Check that the C++ likelihood inverts the kept covariance, then applies it.

    The mask and data files list (index, value) per line; the last
    column is the value. The test compares the compiled mask and masked
    data with the files, then scores a known theory vector: the data
    plus a residual on the retained rows. With numpy,
    chi2 = residual^T C_kept^-1 residual, where C_kept is the retained
    block of the covariance rebuilt from the file; the compiled
    compute_logp must give -chi2/2.

    Raises:
      AssertionError when the compiled mask, data or chi2 differ from
      the numpy rebuild.
    """
    import cosmolike_desy1xplanck_interface as ci

    (
        instance,
        _,
        _,
        _,
        _,
    ) = likelihood
    mask = np.loadtxt(instance.mask_file)[:, -1].astype(bool)
    data = np.loadtxt(instance.data_vector_file)[:, -1]
    assert len(mask) == len(data), (
        f"the mask holds {len(mask)} rows, the data vector {len(data)}")
    covariance = _read_covariance(
        path=instance.cov_file,
        ndata=len(mask),
    )
    ini = IniFile(str(Path(instance.path) / instance.data_file))
    nbins_kk = ini.int("nbp_kk")
    nvar_kk = ini.float("hartlap_nvar_kk")
    alpha = (nvar_kk - nbins_kk - 2.0) / (nvar_kk - 1.0)
    covariance[-nbins_kk:, -nbins_kk:] /= alpha
    # rows = the indices of the retained entries; np.ix_ picks the
    # block of those rows and columns
    rows = np.flatnonzero(mask)
    selected = covariance[np.ix_(rows, rows)]

    compiled_mask = np.asarray(ci.get_mask(), dtype=bool)
    compiled_data = np.asarray(ci.get_dv_masked())
    np.testing.assert_array_equal(compiled_mask, mask)
    np.testing.assert_array_equal(compiled_data[rows], data[rows])
    masked_nonzero = np.count_nonzero(compiled_data[~mask])
    assert 0 == masked_nonzero, (
        f"{masked_nonzero} masked rows of the compiled data are nonzero; "
        "the masked data vector must hold zeros outside the mask")

    # The sampler scores a list. Losing its last entry erases a retained
    # Planck lensing bandpower even when the theory exactly matches the data.
    assert mask[-1] and compiled_data[-1] != 0.0
    matched = compiled_data.tolist()
    assert instance.compute_logp(datavector=matched) == 0.0
    matched[-1] = 0.0
    assert instance.compute_logp(datavector=matched) < 0.0

    # A smooth deterministic residual exercises the off-diagonal
    # entries. Each row's residual is scaled by its own standard
    # deviation, so cosmic shear and galaxy clustering enter with
    # comparable weight. np.linalg.solve finds x with C x = residual
    # in Python, independently of the inverse the compiled likelihood
    # keeps.
    sigma = np.sqrt(np.diag(selected))
    residual = sigma*np.sin(np.arange(len(rows)) + 0.4)
    theory = np.zeros(len(mask))
    theory[rows] = data[rows] + residual
    expected = residual @ np.linalg.solve(selected, residual)
    storage = np.full(2 * len(theory), np.nan)
    view = storage[::2]
    view[:] = theory
    view.setflags(write=False)
    for vector in (theory, theory.tolist(), view):
        np.testing.assert_allclose(
            -2.0 * instance.compute_logp(datavector=vector),
            expected,
            rtol=2e-10,
            atol=1e-9,
        )
    np.testing.assert_array_equal(view, theory)


def test_fiducial_likelihood_matches_its_vector(likelihood):
    """Check that the frozen point's data vector reproduces its log-likelihood.

    The data vector that get_datavector returns at the frozen point,
    scored again with compute_logp, must reproduce the log-likelihood
    Cobaya computed for the same point. A failure means the likelihood
    scores a different vector from the one it returns (an out-of-date native
    state, or a mask or calibration step applied on one path only).

    Raises:
      AssertionError when a value is not finite or the two
      log-likelihoods differ.
    """
    (
        instance,
        model,
        _,
        result,
        inputs,
    ) = likelihood
    # loglikes holds one value per likelihood, in the order of
    # model.likelihood; this picks the 6x2pt one
    index = list(model.likelihood).index(u.EXAMPLES[EXAMPLE]["likelihood"])
    loglike = float(result.loglikes[index])
    assert np.isfinite(loglike), (
        f"the frozen point scored log-likelihood {loglike}")
    vector = np.asarray(instance.get_datavector(**inputs))
    assert np.all(np.isfinite(vector)), (
        "the frozen point's data vector has a non-finite entry")
    np.testing.assert_allclose(
        instance.compute_logp(vector),
        loglike,
        rtol=1e-12,
        atol=1e-9,
    )
