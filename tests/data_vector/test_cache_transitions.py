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

from ctypes import CDLL, POINTER, Structure, c_double, c_int, c_void_p, cast
import os
from pathlib import Path
import sys

import pytest


class FastPTTable(Structure):
    """Mirror the C struct FPT (cosmolike/structs.h) for read-only table checks.

    A ctypes Structure lays out its _fields_ in memory the way a C
    compiler lays out a struct: in the listed order, with the platform's
    alignment. The Python names may differ from the C names, but the
    order and the C types must match FPT exactly, or every field after
    the first mismatch reads the wrong bytes. The C fields, in order:
    N, N_int, krange[2], k_cutoff, sigma4, tab, tab_int.

    POINTER(POINTER(c_double)) is the C type double**: an array of row
    pointers, one per table row, each pointing to the doubles of a row.
    """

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
        # table.table[index] is the C pointer of one row (a double*);
        # as_array wraps the C memory without a copy, so .copy() below
        # keeps the values after the C code frees that row
        row = np.ctypeslib.as_array(table.table[index], shape=(table.count,))
        rows.append(row.copy())
    return np.array(rows)


def _switch_fastpt(
    ci,  # compiled DES Y3 × Planck PR4 interface
    sector,  # FAST-PT table: ia for alignment or bias for galaxy bias
    changed_payload,  # True perturbs one value of the supplied Python spectrum
):
    """Check that native FAST-PT replaces a Python table at the same cosmology.

    The sequence: build the table with C-FAST-PT, install the same table
    (or a perturbed one) from Python, rebuild it natively twice, and, for
    the unperturbed table, read it once more. That last read must stop
    the process, because the native rebuild replaced the Python table
    that ia_code = 1 requires.

    Arguments:
        ci              = the populated DES Y3 × Planck PR4 compiled interface.
        sector          = which table to switch, either intrinsic alignment or
                          galaxy bias.
        changed_payload = whether to perturb one Python spectrum value.
    """
    import numpy as np

    # CDLL opens the compiled interface a second time; the dynamic loader
    # returns the copy already in memory, so library reaches the same C
    # globals that ci uses.
    library = CDLL(ci.__file__)
    # rebuild = the native producer (C-FAST-PT); read = the read path of
    # the data vector, which refuses a Python table that a rebuild
    # replaced; install = the Python setter of the same table
    if "ia" == sector:
        symbol = "FPTIA"
        rebuild = library.get_FPT_IA
        read = library.FPT_IA_tables
        install = ci.set_IA_PS
        # 12 rows: ten one-loop spectra, then k (row 10) and P_lin (row 11)
        rows, k_row = 12, 10
    else:
        symbol = "FPTbias"
        rebuild = library.get_FPT_bias
        read = library.FPT_bias_tables
        install = ci.set_bias_PS
        # 8 rows: five spectra and Pd1p3, then k (row 6) and P_lin (row 7)
        rows, k_row = 8, 6
    # both C functions take no argument and return void
    rebuild.restype = None
    rebuild.argtypes = []
    read.restype = None
    read.argtypes = []
    rebuild()
    # in_dll returns a view onto the global C struct FPTIA or FPTbias of
    # the library, not a copy: its fields always show the current values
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
    # TATT (ia_model 1) with redshift evolution (3, IA_REDSHIFT_EVOLUTION).
    # ia_code = 1 selects the Python FAST-PT route: from here on the read
    # path accepts only a table installed by set_IA_PS / set_bias_PS.
    ci.init_IA(
        ia_model=1,
        ia_redshift_evolution=3,
        ia_code=1,
    )
    # The address of the row-pointer array as a Python int: cast
    # reinterprets the double** as a void*, and .value is its address.
    # The same address after the setter means it allocated nothing new.
    address = cast(table.table, c_void_p).value
    # ravel flattens the rows into one 1D array, row after row; the
    # ** prefix passes the dictionary entries as keyword arguments
    install(PS=payload.ravel(), **arguments)
    # the setter marked the table as installed from Python: accepted
    read()
    if changed_payload:
        assert table.table[0][column] != original[0, column]
    else:
        # Identical input takes the setter's no-allocation path. The Python
        # setter still claims the table even though the address is unchanged.
        assert cast(table.table, c_void_p).value == address
        np.testing.assert_array_equal(_table_rows(table, rows), original)
    # The first rebuild finds a Python table and replaces it with the
    # C-FAST-PT table at the same cosmology: the original rows, bit for
    # bit. The second finds nothing changed and must leave the table as
    # it is.
    rebuild()
    np.testing.assert_array_equal(_table_rows(table, rows), original)
    rebuild()
    np.testing.assert_array_equal(_table_rows(table, rows), original)
    if not changed_payload:
        # The expected refusal: the read path now finds the C table where
        # ia_code = 1 requires an installed Python one, and the process
        # stops with "call set_IA_PS again" (or set_bias_PS).
        read()


def _run_sequence(check):
    """Evaluate the saved 6×2pt likelihood, then exercise one native transition.

    Runs in the worker interpreter that test_native_cache_transition
    starts; a refusal in the C code ends this process with exit code 1.

    Arguments:
        check = the transition to run: data, geometry_vector,
                geometry_chi2, pca, ia, bias, ia_changed or bias_changed.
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
        # the OpenMP thread count of the library, read through a second
        # handle to the same loaded copy
        assert CDLL(ci.__file__).omp_get_max_threads() == int(threads)
        # threadpoolctl lists the thread pools of the native libraries
        # loaded in this process; every BLAS pool must run one thread, so
        # BLAS threads do not multiply with the OpenMP threads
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
            # partition splits at the first "_": "ia_changed" gives
            # ("ia", "_", "changed"), "ia" gives ("ia", "", "")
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
            # With the shifted edges left in place, the next prediction or
            # chi2 must stop the process: the loaded measurements belong
            # to the original binning.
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
            # order="F" (Fortran, column-major) is the memory layout of the
            # Armadillo matrix the C++ setter receives; for one column the
            # two layouts coincide
            eigenvectors = np.ones((len(baseline), 1), order="F")
            ci.set_baryon_pcs(eigenvectors=eigenvectors)
            shifted = np.asarray(ci.compute_data_vector_masked_with_baryon_pcs(Q=[1.0]))
            np.testing.assert_array_equal(shifted[mask], baseline[mask] + 1.0)

    # data: initial_setup releases the loaded measurements, so the mask,
    # the data vector and both covariances are empty afterwards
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

    run_worker starts "python test_cache_transitions.py CHECK" (the
    __main__ block below), waits at most 120 s, and returns the exit
    code and the captured output. pytest runs the test once per
    (check, expected) pair of the parametrize list.

    A failure prints the worker's output. A refusal that does not
    happen points to the ownership checks in cosmolike_core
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


# The worker entry point: test_native_cache_transition starts this file
# with the sequence name as its only argument. pytest imports the module
# instead, so this block stays idle under pytest.
if "__main__" == __name__:
    _run_sequence(sys.argv[1])
