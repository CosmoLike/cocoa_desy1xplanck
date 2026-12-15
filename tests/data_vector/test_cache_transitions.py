"""Check ownership of loaded measurements, baryon PCs and FAST-PT tables.

The 6×2pt data vector carries a mask and covariance for its angular
and bandpower bins. Baryon principal components (PCs) add a correction in that same
layout. The perturbation tables (FAST-PT: the one-loop integrals of the
galaxy-bias and TATT intrinsic-alignment terms) hold either the native
C calculation or a table installed from Python. A notebook can switch
any of these settings in one process, and each switch must either keep
the prediction valid or stop with a message that names the fix.

Each sequence first evaluates the example2 (6×2pt, NLA) frozen
configuration, so it starts from a real likelihood state. The reference
is that same process's own baseline vector, not a frozen file: a
restored setting must reproduce it bit for bit. The tests run each
sequence in a separate interpreter because the native library exits the
process when the requested state is missing or out of date; pytest only
reads the exit code and the printed diagnostic.
"""

from ctypes import CDLL, POINTER, Structure, c_double, c_int, c_void_p, cast
import os
from pathlib import Path
import sys

import pytest


class FastPTTable(Structure):
    """Expose the existing native FPT struct for read-only table checks."""

    _fields_ = [
        ("count", c_int),
        ("internal_count", c_int),
        ("k_range", c_double * 2),
        ("cutoff", c_double),
        ("sigma4", c_double),
        ("table", POINTER(POINTER(c_double))),
        ("internal_table", POINTER(POINTER(c_double))),
    ]


def _table_rows(
    table,  # native FAST-PT table holding the spectrum and wavenumber rows
    count,  # number of native rows to copy
):
    """Copy the read-only native table before a producer replaces its allocation.

    Arguments:
        table = the FAST-PT struct exported by the native library.
        count = number of spectrum and wavenumber rows.
    Returns:
        A float array with shape (count, number of wavenumbers).
    """
    import numpy as np

    rows = []
    for index in range(count):
        row = np.ctypeslib.as_array(table.table[index], shape=(table.count,))
        rows.append(row.copy())
    return np.array(rows)


def _switch_fastpt(
    ci,  # compiled DES Y3 × Planck PR4 interface
    sector,  # FAST-PT table: ia for alignment or bias for galaxy bias
    changed_payload,  # True perturbs one value of the supplied Python spectrum
):
    """Check that native FAST-PT replaces a Python table at the same cosmology.

    Arguments:
        ci              = the populated DES Y3 × Planck PR4 compiled interface.
        sector          = which table to switch, either intrinsic alignment or
                          galaxy bias.
        changed_payload = whether to perturb one Python spectrum value.
    """
    import numpy as np

    library = CDLL(ci.__file__)
    if "ia" == sector:
        symbol = "FPTIA"
        rebuild = library.get_FPT_IA
        read = library.FPT_IA_tables
        install = ci.set_IA_PS
        rows, k_row = 12, 10
    else:
        symbol = "FPTbias"
        rebuild = library.get_FPT_bias
        read = library.FPT_bias_tables
        install = ci.set_bias_PS
        rows, k_row = 8, 6
    rebuild.restype = None
    rebuild.argtypes = []
    read.restype = None
    read.argtypes = []
    rebuild()
    table = FastPTTable.in_dll(library, symbol)
    original = _table_rows(table, rows)
    # The setters take k in h/Mpc and P in (Mpc/h)^3. The C table
    # stores k times c/(100 km/s) and the spectra divided by its cube.
    scale = 2997.92458
    arguments = {
        "kmin": table.k_range[0] / scale,
        "kmax": table.k_range[1] / scale,
        "cutoff": table.cutoff / scale,
        "N": table.count,
    }
    if "bias" == sector:
        arguments["sigma4"] = table.sigma4 * scale**3
    payload = original * scale**3
    payload[k_row] = original[k_row] / scale
    if changed_payload:
        # A changed spectrum makes the producer switch visible in the table.
        column = int(np.argmax(np.abs(payload[0])))
        assert 0.0 != payload[0, column]
        payload[0, column] *= 1.125
    ci.init_IA(
        ia_model=1,
        ia_redshift_evolution=3,
        ia_code=1,
    )
    address = cast(table.table, c_void_p).value
    install(PS=payload.ravel(), **arguments)
    read()
    if changed_payload:
        assert table.table[0][column] != original[0, column]
    else:
        # Identical input takes the setter's no-allocation path. The Python
        # setter still claims the table even though the address is unchanged.
        assert cast(table.table, c_void_p).value == address
        np.testing.assert_array_equal(_table_rows(table, rows), original)
    rebuild()
    np.testing.assert_array_equal(_table_rows(table, rows), original)
    rebuild()
    np.testing.assert_array_equal(_table_rows(table, rows), original)
    if not changed_payload:
        read()


def _run_sequence(check):
    """Evaluate the saved 6×2pt likelihood, then exercise one native transition.

    Arguments:
        check = the geometry, data, PCA or FAST-PT transition to run.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import cocoa_test_utils as u

    threads = os.environ.get("COCOA_TEST_OMP_THREADS", "4")
    # Cap OpenMP-linked BLAS during import. The survey uses its normal
    # OpenMP team once the library has finished loading.
    os.environ["OMP_NUM_THREADS"] = "1"
    import numpy as np
    import cosmolike_desy1xplanck_interface as ci
    from threadpoolctl import threadpool_info

    os.environ["OMP_NUM_THREADS"] = threads
    ci.set_omp_threads(n=int(threads))

    u.verify_frozen()
    info = u.load_frozen_info("example2", tatt=False)
    with u.make_model(info) as model:
        point = u.build_point(
            model,
            "example2",
            tatt=False,
        )
        result = model.logposterior(point, cached=False)
        assert np.isfinite(result.logpost)
        assert CDLL(ci.__file__).omp_get_max_threads() == int(threads)
        blas_threads = {
            pool["num_threads"]
            for pool in threadpool_info()
            if "blas" == pool["user_api"]
        }
        assert blas_threads == {1}, blas_threads
        name = u.EXAMPLES["example2"]["likelihood"]
        like = model.likelihood[name]
        baseline = np.asarray(ci.compute_data_vector_masked())
        mask = np.asarray(ci.get_mask(), dtype=bool)
        assert mask.any() and baseline.shape == mask.shape
        if check.startswith(("ia", "bias")):
            (
                sector,
                _,
                payload,
            ) = check.partition("_")
            _switch_fastpt(
                ci,
                sector=sector,
                changed_payload="changed" == payload,
            )
            return
        if check.startswith("geometry_"):
            # Finer quadrature acts on the same measured rows and must
            # leave the loaded mask and covariance usable.
            accuracy = {
                "accuracy_boost": like.accuracyboost,
                "integration_accuracy": int(like.integration_accuracy),
                "integration_accuracy_ss": like.integration_accuracy_ss,
                "integration_accuracy_gs": like.integration_accuracy_gs,
                "integration_accuracy_gg": like.integration_accuracy_gg,
            }
            finer_accuracy = accuracy.copy()
            finer_accuracy["integration_accuracy_ss"] *= 2.0
            ci.init_accuracy_boost(**finer_accuracy)
            prediction = np.asarray(ci.compute_data_vector_masked())
            assert prediction.shape == baseline.shape and np.isfinite(prediction).all()
            assert np.isfinite(ci.compute_chi2(datavector=prediction))
            ci.init_accuracy_boost(**accuracy)
            reference = {
                "ntheta_bins": int(like.ntheta),
                "theta_min_arcmin": like.theta_min_arcmin,
                "theta_max_arcmin": like.theta_max_arcmin,
            }
            shifted = reference.copy()
            shifted["theta_min_arcmin"] *= 1.05
            shifted["theta_max_arcmin"] *= 1.05
            ci.init_binning(**shifted)
            ci.init_binning(**reference)
            # Restoring the original edges keeps the measured rows aligned.
            np.testing.assert_array_equal(ci.compute_data_vector_masked(), baseline)
            assert np.isfinite(ci.compute_chi2(datavector=baseline))
            ci.init_binning(**shifted)
            if "geometry_vector" == check:
                ci.compute_data_vector_masked()
            else:
                ci.compute_chi2(datavector=baseline)
            return
        if "pca" == check:
            assert not like.use_baryon_pca
            # One PC of ones with amplitude Q = 1 adds exactly 1 to every
            # unmasked row, a known change. The next model (below) must
            # start without these PCs: its prediction equals the baseline
            # and a PC call stops with "baryon PCs not set".
            eigenvectors = np.ones((len(baseline), 1), order="F")
            ci.set_baryon_pcs(eigenvectors=eigenvectors)
            shifted = np.asarray(ci.compute_data_vector_masked_with_baryon_pcs(Q=[1.0]))
            np.testing.assert_array_equal(shifted[mask], baseline[mask] + 1.0)

    if "data" == check:
        ci.initial_setup()
        assert 0 == np.asarray(ci.get_mask()).size
        assert 0 == np.asarray(ci.get_dv_masked()).size
        assert 0 == np.asarray(ci.get_cov_masked()).size
        assert 0 == np.asarray(ci.get_inv_cov_masked()).size
    else:
        with u.make_model(info) as model:
            result = model.logposterior(point, cached=False)
            assert np.isfinite(result.logpost)
            np.testing.assert_array_equal(ci.compute_data_vector_masked(), baseline)
            ci.compute_data_vector_masked_with_baryon_pcs(Q=[1.0])


@pytest.mark.parametrize(
    ("check", "expected"),
    [
        ("data", ""),
        ("geometry_vector", "the measurement binning changed"),
        ("geometry_chi2", "the measurement binning changed"),
        ("pca", "compute_add_baryons_pcs: baryon PCs not set"),
        ("ia", "call set_IA_PS again"),
        ("bias", "set_bias_PS again"),
        ("ia_changed", ""),
        ("bias_changed", ""),
    ],
)
def test_native_cache_transition(
    check,  # cache transition selected in the worker process
    expected,  # required diagnostic, or an empty string for normal exit
):
    """Check one restored or refused state in an independent interpreter.

    The sequences (see _run_sequence and _switch_fastpt):
      data            = initial_setup() empties the loaded mask, data
                        vector and covariances; normal exit.
      geometry_vector, geometry_chi2
                      = a finer quadrature and a round trip of the angular
                        bins keep the measured rows; then a 5% shift of
                        the bin edges must refuse the vector (or chi2)
                        with "the measurement binning changed".
      pca             = PCs set in one model must not reach the next one:
                        refused with "baryon PCs not set".
      ia, bias        = a Python FAST-PT table identical to the native one,
                        then a native rebuild (as a covariance call does):
                        reading the Python table again is refused with
                        "call set_IA_PS again" / "set_bias_PS again".
      ia_changed, bias_changed
                      = a changed Python table is used, and the native
                        rebuild restores the original values; normal exit.

    A failure prints the worker's output. A refusal that no longer
    happens points to the ownership checks in cosmolike_core
    (IP::check_binning in generic_interface.cpp, FPT_IA_tables and
    FPT_bias_tables in pt_cfastpt.c); a refusal in a normal-exit case
    points to the restore path of the same setter.

    Arguments:
        check    = sequence passed to the worker.
        expected = diagnostic after a native refusal, or empty for normal exit.
    """
    from shared_test_units.worker_process import run_worker

    worker = run_worker(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            check,
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    output = worker.stdout + worker.stderr
    if expected:
        assert 1 == worker.returncode and expected in output, output
        print(f"  PASS {check}: expected rejection: {expected}", flush=True)
    else:
        assert 0 == worker.returncode, output
        print(f"  PASS {check}: all reset and restoration assertions passed", flush=True)


if "__main__" == __name__:
    _run_sequence(sys.argv[1])
