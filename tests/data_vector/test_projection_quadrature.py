"""Check that each per-probe radial multiplier acts on its own probe only.

Each probe XY of the 6×2pt data vector has a likelihood key
integration_accuracy_xy. It multiplies the number of radial
integration nodes of that probe only, on top of the global
integration_accuracy level (see the data-vector README, section
"Native integration accuracy"). The probe codes:
  - ss = cosmic shear (xi_+ and xi_-);
  - gs = galaxy-galaxy lensing (gamma_t);
  - gg = galaxy clustering (w(theta));
  - gk = lens galaxy × CMB lensing;
  - ks = source shear × CMB lensing;
  - kk = CMB-lensing auto bandpowers.

The test uses the frozen 6x2pt configuration (example2, NLA) at its
frozen point. The native accuracy setter, ci.init_accuracy_boost,
changes the integration rules after Cobaya has supplied the power
spectra, so every comparison below uses the same spectra, redshift
distributions and parameters; only the quadrature changes.

What must hold:
  - raising one multiplier to 2 changes that probe's block of the data
    vector and leaves every other block bit for bit unchanged;
  - for gg, which this project computes with the non-Limber
    FKEM method (adopt_limber_gg: 0), the
    multiplier also reaches both Limber inputs of the FKEM split;
  - resetting the multiplier to 1 gives back the first vector bit for
    bit;
  - setting integration_accuracy_gk: 2 in the likelihood configuration
    and setting the same multiplier through ci.init_accuracy_boost give
    the same vector bit for bit;
  - the setter refuses a multiplier that is zero, negative or not
    finite.

A failure means a multiplier reaches the wrong integral, or a native
cache does not notice a multiplier change.

To run (from the Cocoa/ folder, cocoa environment active,
start_cocoa.sh sourced):

    python -m pytest -s ./projects/desy1xplanck/tests/data_vector/test_projection_quadrature.py
"""

import os

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ.setdefault(
    "OMP_NUM_THREADS", os.environ.get("COCOA_TEST_OMP_THREADS", "4"))

from pathlib import Path
import sys

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[4] / "external_modules/code/cosmolike_core"),
)
from shared_test_units.worker_process import run_worker

import numpy as np
import pytest

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
# insert(0, ...) puts the folder first in the search order.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u

# The project's interface/ folder, which holds the compiled library
# cosmolike_desy1xplanck_interface.so (tests/data_vector is two levels
# below the project folder).
INTERFACE_DIR = Path(__file__).resolve().parents[2] / "interface"

# The frozen configuration under test: example2 is the 6x2pt
# combination (desy1xplanck.combo_6x2pt) in its NLA variant.
EXAMPLE = "example2"

# The global quadrature level of this test. The EXAMPLE yamls ship 0;
# the frozen configuration runs 0. The round trip does not depend on
# the level, and 0 is the cheapest level the examples use.
INTEGRATION_LEVEL = 0

# Every multiplier of the setter's signature at its default 1.0. The
# Cluster (cg, cc, cs, n) multipliers do not act in this project; they
# are passed so the call states the whole configuration. This
# dictionary is a read-only template: each
# trial below builds its own copy with one entry raised to 2.0.
FACTORS = {
    "integration_accuracy_ss": 1.0,
    "integration_accuracy_gs": 1.0,
    "integration_accuracy_gg": 1.0,
    "integration_accuracy_gk": 1.0,
    "integration_accuracy_ks": 1.0,
    "integration_accuracy_kk": 1.0,
    "integration_accuracy_cg": 1.0,
    "integration_accuracy_cc": 1.0,
    "integration_accuracy_cs": 1.0,
    "integration_accuracy_n": 1.0,
}

# The legacy-named size helper returns the six blocks here: cosmic shear,
# galaxy-galaxy lensing, clustering, galaxy × CMB lensing,
# shear × CMB lensing, and CMB-lensing auto bandpowers.
PROBES = (
    "ss",
    "gs",
    "gg",
    "gk",
    "ks",
    "kk",
)

# The probe whose multiplier the likelihood configuration sets to 2
# before the model is built: the yaml path of the test.
FORWARDED = "gk"

# The probes computed with the non-Limber FKEM method in this project;
# the test checks that the frozen configuration still says so.
FKEM_PROBES = (
    "gg",
)


def _fkem_limber_terms(
    ci,  # the compiled DES Y3 × Planck PR4 interface
    probe,  # spectrum being projected, gs or gg
    n_spectra,  # number of bin pairs (gs) or bins (gg) of that probe
):
    """Read the full and linear Limber terms sent to the FKEM split.

    The non-Limber (FKEM) calculation of a galaxy spectrum takes two
    Limber inputs: the spectrum computed with the full nonlinear power
    and the one computed with the linear power only. This function calls
    the compiled C function that returns both,
    C_<probe>_tomo_limber_nl_lin_nointerp_ells (cosmolike_core,
    cosmo2D.c), directly through ctypes at three multipoles, at the
    cosmology the last evaluation left in the library.

    It also calls the function with one of the two output arrays absent
    (None, a null pointer in C) and checks that each output alone has the
    same values: the C code shares one pass between the two outputs.

    Arguments:
      ci        = the compiled DES Y3 × Planck PR4 interface (its __file__ is the .so).
      probe     = gs or gg, naming the C function.
      n_spectra = number of bin pairs (gs) or bins (gg) of that probe.

    Returns:
      (full, linear), two arrays of shape (n_spectra, 3).

    Raises:
      AssertionError when a term is not finite, or when the one-output
      calls disagree with the two-output call.
    """
    from ctypes import CDLL, POINTER, c_double, c_int

    pair = getattr(
        CDLL(ci.__file__),
        f"C_{probe}_tomo_limber_nl_lin_nointerp_ells",
    )
    # row = a C double* (one spectrum); rows = a double** (one pointer
    # per spectrum). argtypes tells ctypes how to pass each argument.
    row = POINTER(c_double)
    rows = POINTER(row)
    pair.argtypes = [
        row,
        c_int,
        c_int,
        rows,
        rows,
    ]
    pair.restype = None
    # Three multipoles below the lmax_nonlimber cap of the likelihood
    # (150 in this project), so the FKEM split is active at each of them.
    ell = np.array([
        28.,
        55.,
        105.,
    ])
    full = np.empty((n_spectra, len(ell)))
    linear = np.empty_like(full)
    # (row * n_spectra) is a C array type of n_spectra pointers. The
    # explicit loops collect one pointer per row of each numpy array, so
    # the C code writes straight into full and linear.
    full_pointers = []
    linear_pointers = []
    for index in range(n_spectra):
        full_pointers.append(full[index].ctypes.data_as(row))
        linear_pointers.append(linear[index].ctypes.data_as(row))
    # the * spreads the list into separate arguments of the array type
    full_rows = (row * n_spectra)(*full_pointers)
    linear_rows = (row * n_spectra)(*linear_pointers)
    # The C signature: (multipoles, number of multipoles, number of
    # spectra, full output rows, linear output rows).
    ell_pointer = ell.ctypes.data_as(row)
    pair(
        ell_pointer,
        len(ell),
        n_spectra,
        full_rows,
        linear_rows,
    )
    both = (
        full.copy(),
        linear.copy(),
    )
    pair(
        ell_pointer,
        len(ell),
        n_spectra,
        full_rows,
        None,
    )
    pair(
        ell_pointer,
        len(ell),
        n_spectra,
        None,
        linear_rows,
    )
    np.testing.assert_array_equal(full, both[0])
    np.testing.assert_array_equal(linear, both[1])
    assert np.isfinite(full).all() and np.isfinite(linear).all(), (
        f"C_{probe}: a full or linear Limber term is not finite")
    return both


def test_probe_quadrature_round_trip():
    """Check that each multiplier owns only its projection and its cache.

    Steps:
      1. Build the frozen 6x2pt model with integration_accuracy_gk: 2
         and the other multipliers at 1 in the likelihood
         configuration, evaluate the frozen point, and keep the
         vector (the yaml path).
      2. Reset every multiplier to 1 through the setter (the baseline),
         and check that passing the ten defaults explicitly gives the
         same vector.
      3. For each probe with retained rows: raise its multiplier to 2,
         check that only its block moves (and both FKEM Limber inputs
         for gg), compare the gk case with step 1, and reset.

    Raises:
      AssertionError when a multiplier leaves its block unchanged or
      changes another block, when the yaml and setter paths disagree,
      or when resetting the multipliers does not restore the baseline.
    """
    import cosmolike_desy1xplanck_interface as ci

    u.require_cocoa_environment()
    u.verify_frozen()
    name = u.EXAMPLES[EXAMPLE]["likelihood"]
    # The likelihood overrides of step 1: the test level, every
    # multiplier of this project at 1, the forwarded one at 2.
    like_overrides = {"integration_accuracy": INTEGRATION_LEVEL}
    for probe in PROBES:
        like_overrides[f"integration_accuracy_{probe}"] = 1.0
    like_overrides[f"integration_accuracy_{FORWARDED}"] = 2.0
    # overrides = (likelihood overrides, camb extra_args overrides)
    info = u.load_frozen_info(
        EXAMPLE,
        tatt=False,
        overrides=(
            like_overrides,
            {},
        ),
    )

    with u.make_model(info) as model:
        like = model.likelihood[name]
        for probe in FKEM_PROBES:
            adopt = int(getattr(like, f"adopt_limber_{probe}"))
            assert 0 == adopt, (
                f"adopt_limber_{probe} = {adopt} in the frozen {EXAMPLE}; "
                "this test checks the FKEM inputs and needs 0")
        point = u.build_point(
            model,
            EXAMPLE,
            tatt=False,
        )
        result = model.logposterior(point, cached=False)
        # loglikes holds one value per likelihood, in the order of
        # model.likelihood; this picks the 6x2pt one
        index = list(model.likelihood).index(name)
        loglike = float(result.loglikes[index])
        assert np.isfinite(loglike), (
            f"{EXAMPLE}: log-likelihood {loglike} at the frozen point")
        assert INTEGRATION_LEVEL == int(like.integration_accuracy), (
            f"{EXAMPLE}: the likelihood runs integration_accuracy "
            f"{like.integration_accuracy}, the test asked for "
            f"{INTEGRATION_LEVEL}")

        sizes = np.asarray(ci.compute_data_vector_3x2pt_real_sizes())
        mask = np.asarray(ci.get_mask(), dtype=bool)
        assert len(PROBES) == len(sizes), (
            f"{len(sizes)} probe blocks, expected {len(PROBES)}")
        assert int(np.sum(sizes)) == len(mask), (
            f"the probe blocks hold {int(np.sum(sizes))} rows, the mask "
            f"{len(mask)}")
        # np.array(..., copy=True): the next native call must not be able
        # to change the kept vector
        measured = np.array(ci.compute_data_vector_masked(), copy=True)
        # the vector of step 1 is the one the likelihood scored
        np.testing.assert_allclose(
            ci.compute_chi2(datavector=measured),
            -2.0*loglike,
            rtol=1e-12,
            atol=1e-9,
        )

        # Step 2. Calling the setter without multipliers resets every
        # multiplier to its default of 1; passing the defaults explicitly
        # must give the same vector bit for bit. **nominal and **FACTORS
        # spread the two dictionaries into keyword arguments of one call.
        nominal = {
            "accuracy_boost": like.accuracyboost,
            "integration_accuracy": INTEGRATION_LEVEL,
        }
        ci.init_accuracy_boost(**nominal)
        baseline = np.array(ci.compute_data_vector_masked(), copy=True)
        ci.init_accuracy_boost(**nominal, **FACTORS)
        np.testing.assert_array_equal(ci.compute_data_vector_masked(), baseline)

        # Step 3. np.r_[0, cumsum] lists the first row of every probe
        # block plus the vector length, so block k is
        # [boundaries[k], boundaries[k + 1]).
        boundaries = np.r_[0, np.cumsum(sizes)]
        for k in range(len(PROBES)):
            probe = PROBES[k]
            start = int(boundaries[k])
            end = int(boundaries[k + 1])
            if not mask[start:end].any():
                # a probe with no retained rows has nothing to check
                continue
            # active = a copy of FACTORS with this probe's multiplier at 2
            active = dict(FACTORS)
            active[f"integration_accuracy_{probe}"] = 2.0
            fkem = probe in FKEM_PROBES
            # every spectrum of the block holds ntheta angular bins
            n_spectra = (end - start)//int(like.ntheta)
            if fkem:
                terms_before = _fkem_limber_terms(
                    ci,
                    probe=probe,
                    n_spectra=n_spectra,
                )
            ci.init_accuracy_boost(**nominal, **active)
            changed = np.array(ci.compute_data_vector_masked(), copy=True)
            assert np.isfinite(changed).all(), (
                f"{probe} multiplier 2: the prediction is not finite")
            np.testing.assert_array_equal(changed[:start], baseline[:start])
            np.testing.assert_array_equal(changed[end:], baseline[end:])
            assert not np.array_equal(changed[start:end], baseline[start:end]), (
                f"raising integration_accuracy_{probe} to 2 left its own "
                "block unchanged; the multiplier does not reach its integral")
            if FORWARDED == probe:
                # the setter path must reproduce the yaml path of step 1
                np.testing.assert_array_equal(changed, measured)
            if fkem:
                terms_after = _fkem_limber_terms(
                    ci,
                    probe=probe,
                    n_spectra=n_spectra,
                )
                for label, before, after in (
                    ("full", terms_before[0], terms_after[0]),
                    ("linear", terms_before[1], terms_after[1]),
                ):
                    assert not np.array_equal(before, after), (
                        f"raising integration_accuracy_{probe} to 2 left "
                        f"the {label} FKEM Limber input unchanged")
            ci.init_accuracy_boost(**nominal, **FACTORS)
            np.testing.assert_array_equal(
                ci.compute_data_vector_masked(),
                baseline,
            )


@pytest.mark.parametrize(
    ("keyword", "value"),
    [
        ("integration_accuracy_gk", "0"),
        ("integration_accuracy_ks", "-1"),
        ("integration_accuracy_kk", "nan"),
        ("integration_accuracy_gk", "inf"),
    ],
)
def test_invalid_probe_quadrature_factor(
    keyword,  # the multiplier key passed to init_accuracy_boost
    value,  # the invalid value, as text for the child command line
):
    """Check that the native setter refuses an invalid multiplier.

    A multiplier must be finite and positive. The C code
    (init_accuracy_boost in cosmolike_core, generic_interface.cpp)
    prints an error and exits the process for 0, -1, nan and inf, so
    each call runs in a child Python process; the test checks its
    nonzero exit status and that the message names the key and the
    condition.

    Arguments:
      keyword = the multiplier key passed to init_accuracy_boost.
      value   = the invalid value, as text for the child command line.

    Raises:
      AssertionError when the child accepts the value or its message
      does not name the key and the condition.
    """
    # The child program; the variable parts arrive through sys.argv:
    # argv[1] = the interface folder, argv[2] = the key, argv[3] = the
    # value. **{name: value} passes the keyword argument whose name is
    # the text in argv[2].
    code = (
        "import sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, str(Path(sys.argv[1]).resolve().parents[2] "
        "/ 'external_modules/code/cosmolike_core'))\n"
        "from shared_test_units.worker_process import RANK_CPUS\n"
        "import cosmolike_desy1xplanck_interface as ci\n"
        "ci.initial_setup()\n"
        "ci.init_accuracy_boost(**{sys.argv[2]: float(sys.argv[3])})\n"
    )
    # dict(os.environ, KEY=...) is a copy of the environment with one
    # entry replaced; the child needs no threads
    environment = dict(os.environ, OMP_NUM_THREADS="1")
    result = run_worker(
        [
            sys.executable,
            "-c",
            code,
            str(INTERFACE_DIR),
            keyword,
            value,
        ],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    diagnostic = result.stdout + result.stderr
    assert 0 != result.returncode, (
        f"{keyword} = {value} was accepted; a multiplier must be finite "
        "and positive:\n" + diagnostic)
    assert keyword in diagnostic, (
        f"the error for {keyword} = {value} does not name the key:\n"
        + diagnostic)
    assert "must be finite and positive" in diagnostic, (
        f"the error for {keyword} = {value} lacks 'must be finite and "
        "positive':\n" + diagnostic)
