"""Check covariance spectra and the radial transforms used in their projection.

The non-Limber covariance projects radial functions f(chi) onto
spherical Bessel functions,

    T_l(k) = integral dln(chi) f(chi) j_l(k chi)         (power 0),
    T_l(k) = integral dln(chi) f(chi) j_l(k chi)/(k chi)^2   (power 2,
             the lensing form, where f carries a factor chi^2),

computed with FFTLog (cosmolike/covariances/fftlog_cov.c): f is Fourier
transformed in ln(chi), and each Fourier mode's Bessel integral is known
analytically. For f(chi) = chi^(l+3+p) exp(-alpha (chi^2 - 1)) the
integral has a closed form, which the first test compares with; the
second checks the lensing kernel near the observer (chi -> 0).

These tests use the project's ordinary compiled C library, called through
ctypes (Python's interface to C functions: argtypes and restype declare
each function's C signature). They do not need survey inputs, CAMB, a
developer's external library, or an FFT reference.
"""

import ctypes
import numpy as np
import pytest
from scipy.special import hyp1f1

import cosmolike_desy1xplanck_interface as ci
from pathlib import Path
import unittest
from abort_check import assert_aborts


@pytest.fixture
def transform_library():
    """Describe the C array boundary and restore the caller's OpenMP team.

    A pytest fixture: a test that names transform_library as an argument
    receives the value at the yield; the lines after the yield run when
    that test ends, restoring the OpenMP thread count.

    Yields:
      the compiled library opened with ctypes, with the signatures of
      fftlog_create_cov, fftlog_execute_cov and fftlog_free_cov declared.
    """
    library = ctypes.CDLL(ci.__file__)
    double_pointer = ctypes.POINTER(ctypes.c_double)
    rows = ctypes.POINTER(double_pointer)
    library.fftlog_create_cov.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        rows,
    ]
    library.fftlog_create_cov.restype = ctypes.c_void_p
    library.fftlog_execute_cov.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        rows,
        ctypes.POINTER(rows),
    ]
    library.fftlog_free_cov.argtypes = [ctypes.c_void_p]
    library.omp_get_max_threads.restype = ctypes.c_int
    original = library.omp_get_max_threads()
    yield library
    ci.set_omp_threads(original)


def row_addresses(values):
    """Expose contiguous NumPy rows only for this test of the public C API.

    Arguments:
      values = 2D float64 C-ordered array (kept alive by the caller).

    Returns:
      ctypes array of pointers, one to the first element of each row
      (the C type double**).
    """
    pointer = ctypes.POINTER(ctypes.c_double)
    result = (pointer*len(values))()
    for index, row in enumerate(values):
        result[index] = row.ctypes.data_as(pointer)
    return result


def project(
    library,  # native transform library initialized for this check
    chi,  # log-spaced radial grid
    radial,  # radial functions [n_field, n_chi]
    powers,  # kernel denominator power per field: 0 or 2
    first,  # first multipole of the block
    count,  # number of consecutive multipoles
    threads,  # OpenMP thread count for the transform
):
    """Execute twice with one workspace; outputs remain owned by NumPy.

    Arguments:
      library = the transform_library fixture.
      chi     = log-spaced radial grid.
      radial  = 2D array [n_field, len(chi)] of radial functions f(chi).
      powers  = per field, 0 (j_l kernel) or 2 (j_l/(k chi)^2 kernel).
      first   = first multipole of the block.
      count   = number of consecutive multipoles, first to first + count - 1.
      threads = OpenMP thread count for the call.

    Returns:
      (wave [count, nk], transfer [count, n_field, nk]): the k grid and
      T_l(k) of every field, one row per multipole.
    """
    ci.set_omp_threads(threads)
    # FFTLog layout: the physical interval is padded by as many empty
    # samples on each side (zeros separating periodic copies), the FFT
    # length is 4x the interval count, and `extra` k samples are read
    # beyond each end of the physical range
    intervals = len(chi)-1
    padding = intervals
    extra = intervals//4
    nfft = 4*intervals
    nk = len(chi)+2*extra
    spacing = np.log(chi[1]/chi[0])
    powers = np.asarray(powers, dtype=np.int32)
    workspace = library.fftlog_create_cov(
        len(chi),
        padding,
        nfft,
        extra,
        chi[0],
        spacing,
        len(radial),
        powers.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        row_addresses(values=radial),
    )
    wave = np.empty((count, nk))
    transfer = np.empty((
        count,
        len(radial),
        nk,
    ))
    rows = ctypes.POINTER(ctypes.POINTER(ctypes.c_double))
    planes = (rows*count)()
    owners = []
    for index in range(count):
        addresses = row_addresses(values=transfer[index])
        owners.append(addresses)
        planes[index] = addresses
    try:
        # A different preceding multipole must not leave stale kernels in
        # the workspace, and inverse FFTs must not overwrite saved forwards.
        library.fftlog_execute_cov(
            workspace,
            first+19,
            count,
            row_addresses(values=wave),
            planes,
        )
        library.fftlog_execute_cov(
            workspace,
            first,
            count,
            row_addresses(values=wave),
            planes,
        )
    finally:
        library.fftlog_free_cov(workspace)
    return wave, transfer


# pytest runs the test once per value of first (three multipole blocks)
@pytest.mark.parametrize("first", [
    2,
    32,
    96,
])
def test_gaussian_bessel_integrals(
    transform_library,  # native transform library initialized for this check
    first,  # first multipole of the block
):
    """Check normalization, both kernels, parity recurrence and team reuse.

    "Parity recurrence": the C code computes the Bessel-integral factors
    of the first even and odd multipoles and steps two multipoles at a
    time, so l = first, first + 1 and first + 15 test both sequences.
    "Team reuse": the result at 8 threads must equal the 1-thread result
    bit for bit. The pass limit 1e-8 of the peak is the accuracy of the
    FFTLog sampling (2049 nodes over eight decades).
    """
    chi = np.geomspace(
        1.e-4,
        1.e4,
        2049,
    )
    count = 16
    multipoles = (
        first,
        first+1,
        first+15,
    )
    radial = []
    powers = []
    for ell in multipoles:
        for power in (0, 2):
            alpha = (ell+3+power)/2
            radial.append(np.exp((ell+3+power)*np.log(chi)-alpha*(chi**2-1)))
            powers.append(power)
    radial = np.asarray(radial)
    reference = None
    for threads in (1, 8):
        wave, transfer = project(
            library=transform_library,
            chi=chi,
            radial=radial,
            powers=powers,
            first=first,
            count=count,
            threads=threads,
        )
        if reference is None:
            reference = transfer.copy()
        else:
            np.testing.assert_array_equal(transfer, reference)
        field = 0
        for ell in multipoles:
            for power in (0, 2):
                k = wave[ell-first]
                alpha = (ell+3+power)/2
                # the closed form of the integral, written as a
                # logarithm to avoid overflow at large l
                logarithm = (
                    alpha+0.5*np.log(np.pi)+(ell-power)*np.log(k)
                    -(ell+2)*np.log(2)-(ell+1.5)*np.log(alpha)
                    -k**2/(4*alpha)
                )
                exact = np.exp(logarithm)
                error = np.max(np.abs(transfer[ell-first, field]-exact))
                print(
                    f"ell={ell}, p={power}: peak-scaled error {error/np.max(exact):.3e}",
                )
                assert 1.e-8 > error/np.max(exact)
                field += 1


def test_lensing_observer_endpoint(transform_library):
    """A chi^2 lensing weight stays regular when the Bessel kernel holds x^-2.

    The radial function chi^2 exp(-chi^2) with the j_l/(k chi)^2 kernel
    at l = 2 integrates to the confluent hypergeometric function
    1F1(1; 7/2; -k^2/4)/30 (scipy's hyp1f1); the grid starts at
    chi = 1e-6, close to the observer, where a chi^-2 factor would blow
    up if the kernel and the weight were not combined.
    """
    chi = np.geomspace(
        1.e-6,
        10.0,
        2049,
    )
    radial = (chi**2*np.exp(-chi**2))[None, :]
    wave, transfer = project(
        library=transform_library,
        chi=chi,
        radial=radial,
        powers=[2],
        first=2,
        count=1,
        threads=8,
    )
    exact = hyp1f1(
        1.0,
        3.5,
        -wave[0]**2/4,
    )/30
    assert 2.e-9 > np.max(np.abs(transfer[0, 0]-exact))/np.max(exact)


# Validate covariance-owned all-pairs Limber spectra on shared survey inputs.
#
# The Gaussian covariance needs the Limber angular spectrum of every pair of
# fields, C_l^AB = integral dchi W_A(chi) W_B(chi) P((l + 1/2)/chi)/chi^2
# (with the radial windows W of galaxy density, magnification, lensing,
# intrinsic alignment and, optionally, redshift-space distortions, RSD).
# covariance_limber_spectra computes all ten pairs of the four fields
# (fields 0-1 lenses, 2-3 sources) on one shared set of radial nodes.
#
# Tests create a two-lens, two-source artificial survey and its CAMB tables
# in a temporary directory (survey_inputs.py). This exposes overlapping
# lens bins independently of the production forecast configuration. The
# independent reference (spectra_reference.py in
# cosmolike_notebook_utils/covariance/reference/) receives the archived CAMB
# tables and the C window samples; quadrature refinement is checked
# separately. A few core C functions are called directly through ctypes
# (argtypes and restype declare their C signatures).

class CovarianceSpectra(unittest.TestCase):
    """Audit shared-node integration, signed weights, units, and determinism."""

    @classmethod
    def setUpClass(cls):
        """Install the archived fiducial through the normal project setters."""
        import tempfile
        import cosmolike_desy1xplanck_interface as ci
        from cosmolike_notebook_utils.covariance.reference import spectra_reference
        import survey_inputs as setup

        # a temporary folder removed by the class cleanup (addClassCleanup
        # runs it after the last test of the class, pass or fail)
        temporary = tempfile.TemporaryDirectory(prefix="cocoa_covariance_")
        cls.addClassCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        setup.create_inputs(directory=directory/"inputs")
        cls.ci = ci
        cls.reference = spectra_reference
        cls.configuration = setup.initialize(ci=ci, directory=directory/"inputs")
        cls.edges = setup.panel_edges(configuration=cls.configuration)
        with np.load(directory/"inputs/camb.npz") as archive:
            cls.tables = {}
            for name in archive.files:
                cls.tables[name] = archive[name].copy()
        # The exact shared input readers are public C APIs, not diagnostic
        # wrappers added to the core. They supply an independent RSD input.
        cls.library = ctypes.CDLL(ci.__file__)
        cls.library.W_RSD.argtypes = [ctypes.c_double]*3+[ctypes.c_int]
        cls.library.W_RSD.restype = ctypes.c_double
        cls.library.a_chi.argtypes = [ctypes.c_double]
        cls.library.a_chi.restype = ctypes.c_double
        cls.library.chi.argtypes = [ctypes.c_double]
        cls.library.chi.restype = ctypes.c_double
        for name in ("nz_lens_photoz", "nz_source_photoz"):
            function = getattr(cls.library, name)
            function.argtypes = [ctypes.c_double, ctypes.c_int]
            function.restype = ctypes.c_double
        cls.library.omp_get_max_threads.restype = ctypes.c_int
        cls.original_threads = cls.library.omp_get_max_threads()
        cls.ell = np.array([
            1.,
            2.,
            3.,
            10.,
            30.,
            100.,
            1000.,
            10000.,
            50000.,
        ])

    @classmethod
    def tearDownClass(cls):
        """Restore the caller's requested OpenMP worker count."""
        cls.ci.set_omp_threads(cls.original_threads)

    def compute(
        self,
        nquad=128,  # Gauss–Legendre nodes per scale-factor panel
        include_rsd=False,  # include redshift-space distortions
        linear=False,  # use the linear matter power spectrum
    ):
        """Return the public covariance spectrum snapshot for this configuration."""
        return self.ci.covariance_limber_spectra(
            ell=self.ell,
            a_edges=self.edges,
            nquad=nquad,
            include_ia=True,
            include_rsd=include_rsd,
            linear=linear,
        )

    def test_independent_contraction_and_units(self):
        """Check all ten pairs, both P choices, RSD, and a length-unit change."""
        for linear in (False, True):
            for include_rsd in (False, True):
                result = self.compute(linear=linear, include_rsd=include_rsd)
                geometry = result["geometry"]
                power = self.reference.power_at_nodes(
                    archive=self.tables,
                    ell=self.ell,
                    geometry=geometry,
                    linear=linear,
                )
                rsd = None
                # the RSD window of each lens at each multipole and node,
                # read from the core: W_RSD(l + 1/2, a, a_shift, lens),
                # with a_shift the scale factor at chi (l + 3/2)/(l + 1/2)
                if include_rsd:
                    rsd = np.empty((
                        len(self.ell),
                        2,
                        geometry.shape[1],
                    ))
                    for index, ell in enumerate(self.ell):
                        for node, a in enumerate(geometry[0]):
                            shifted_chi = geometry[1, node]*(ell+1.5)/(ell+0.5)
                            a_shift = self.library.a_chi(shifted_chi)
                            for lens in range(2):
                                rsd[index, lens, node] = self.library.W_RSD(
                                    ell+0.5,
                                    a,
                                    a_shift,
                                    lens,
                                )
                expected = self.reference.limber_matrix(
                    ell=self.ell,
                    geometry=geometry,
                    windows=result["windows"],
                    nlens=2,
                    power=power,
                    rsd=rsd,
                )
                # scale[l, i, j] = sqrt(C_ii C_jj) at each multipole (the
                # einsum is an outer product per l): the errors are relative
                # to the auto spectra, so near-zero crosses do not inflate them
                scale = np.sqrt(
                    np.einsum(
                        "ei,ej->eij",
                        np.diagonal(
                            expected,
                            axis1=1,
                            axis2=2,
                        ),
                        np.diagonal(
                            expected,
                            axis1=1,
                            axis2=2,
                        ),
                    ),
                )
                np.testing.assert_array_less(
                    np.abs(result["spectra"]-expected),
                    2.e-12*scale+1.e-30,
                )
                # the same reference in Mpc (c/H0 = 2997.92458/0.7 Mpc for
                # h = 0.7): the dimensionless C_l must not change
                converted = self.reference.limber_matrix(
                    ell=self.ell,
                    geometry=geometry,
                    windows=result["windows"],
                    nlens=2,
                    power=power,
                    rsd=rsd,
                    distance_unit=2997.92458/0.7,
                )
                np.testing.assert_array_less(
                    np.abs(converted-expected),
                    1.e-12*scale+1.e-30,
                )

    def test_extended_radial_rules(self):
        """All field pairs accept native GSL rules and match direct contraction."""
        for count in (
            2048,
            4096,
            8192,
        ):
            result = self.compute(nquad=count, linear=True)
            self.assertEqual(result["geometry"].shape[1], count*(len(self.edges)-1))
            power = self.reference.power_at_nodes(
                archive=self.tables,
                ell=self.ell,
                geometry=result["geometry"],
                linear=True,
            )
            expected = self.reference.limber_matrix(
                ell=self.ell,
                geometry=result["geometry"],
                windows=result["windows"],
                nlens=2,
                power=power,
            )
            diagonal = np.diagonal(
                expected,
                axis1=1,
                axis2=2,
            )
            scale = np.sqrt(np.einsum(
                "ei,ej->eij",
                diagonal,
                diagonal,
            ))
            np.testing.assert_array_less(
                np.abs(result["spectra"]-expected),
                2.e-12*scale+1.e-30,
            )

    def test_thread_counts_symmetry_and_psd(self):
        """Require bitwise repetition and PSD before adding positive noise."""
        reference = None
        for threads in (
            1,
            4,
            8,
            4,
        ):
            self.ci.set_omp_threads(threads)
            spectra = self.compute(include_rsd=True)["spectra"]
            np.testing.assert_array_equal(spectra, spectra.swapaxes(1, 2))
            if reference is None:
                reference = spectra.copy()
            else:
                np.testing.assert_array_equal(spectra, reference)
            # ell=1 has identically zero shear; inspect only nonzero fields.
            for matrix in spectra:
                # np.ix_(active, active) keeps the rows and columns of the
                # fields with nonzero auto spectra
                active = 0.0 < np.diag(matrix)
                selected = matrix[np.ix_(active, active)]
                normalization = np.sqrt(np.outer(np.diag(selected), np.diag(selected)))
                self.assertGreaterEqual(
                    np.linalg.eigvalsh(selected/normalization)[0],
                    -1.e-12,
                )

    def test_signed_foreground_and_overlapping_lenses(self):
        """Retain foreground magnification and a nonzero cross-lens spectrum."""
        result = self.compute()
        redshift = 1.0/result["geometry"][0]-1.0
        foreground = 0.2 > redshift
        self.assertTrue(np.any(0.0 > result["windows"][1, 0, foreground]))
        self.assertTrue(np.any(0.0 < result["windows"][1, 1, foreground]))
        self.assertTrue(np.all(0.0 < result["spectra"][:, 0, 1]))
        self.assertEqual(result["spectra"].shape, (
            len(self.ell),
            4,
            4,
        ))

    def test_refinement(self):
        """Measure the radial-rule floor on the archived piecewise input tables."""
        coarse = self.compute(nquad=256, include_rsd=True)["spectra"]
        fine = self.compute(nquad=512, include_rsd=True)["spectra"]
        diagonal = np.diagonal(
            fine,
            axis1=1,
            axis2=2,
        )
        scale = np.sqrt(np.einsum(
            "ei,ej->eij",
            diagonal,
            diagonal,
        ))
        error = np.max(np.abs(coarse-fine)/(scale+1.e-30))
        print(f"  common-node 256 -> 512 normalized spectrum change = {error:.6e}")
        # This checks the spectra alone; it is not the covariance
        # convergence contract or a production node setting.
        self.assertLess(error, 2.e-5)

    def test_lensing_efficiency_and_window_refinement(self):
        """Compare cumulative efficiencies with direct integration, including z<0.003."""
        result = self.compute(nquad=128)
        fine = self.ci.covariance_limber_spectra(
            ell=self.ell,
            a_edges=self.edges,
            nquad=128,
            nwindow=8193,
            include_ia=True,
            include_rsd=False,
        )
        delta = np.max(np.abs(fine["windows"][1]-result["windows"][1]))
        scale = np.max(np.abs(fine["windows"][1]))
        self.assertLess(delta/scale, 2.e-6)

        nodes, weights = np.polynomial.legendre.leggauss(128)
        geometry = fine["geometry"]
        redshift = 1.0/geometry[0]-1.0
        for target_z in (
            0.0001,
            0.002,
            0.1,
            0.5,
        ):
            node = np.argmin(np.abs(redshift-target_z))
            foreground_z = redshift[node]
            distance = geometry[1, node]
            # lensing-window prefactor (3/2) Omega_m chi/a in c/H0 units,
            # Omega_m = 0.3 of survey_inputs.py; a lens window carries its
            # magnification coefficient on top. The expected efficiency
            # integrates n(z) on 24 panels of 128 Gauss-Legendre nodes.
            prefactor = 1.5*0.3*distance/geometry[0, node]
            for field in range(4):
                sample = "source"
                catalog = field-2
                amplitude = 1.0
                reader = self.library.nz_source_photoz
                if 2 > field:
                    sample = "lens"
                    catalog = field
                    amplitude = self.configuration["survey"]["magnification"][field]
                    reader = self.library.nz_lens_photoz
                support = self.configuration["survey"][f"{sample}_support_z"][catalog]
                low = max(foreground_z, support[0]-0.005)
                high = support[1]+0.005
                edges = np.linspace(
                    low,
                    high,
                    25,
                )
                expected = 0.0
                for lower, upper in zip(edges[:-1], edges[1:]):
                    z = (lower+upper)/2+(upper-lower)*nodes/2
                    dz = weights*(upper-lower)/2
                    density = np.array([reader(value, catalog) for value in z])
                    source_chi = np.array([self.library.chi(1/(1+value)) for value in z])
                    expected += self.reference.lensing_efficiency(
                        distance=distance,
                        source_distance=source_chi,
                        source_density=density,
                        redshift_weights=dz,
                    )
                actual = fine["windows"][1, field, node]/(prefactor*amplitude)
                self.assertLess(abs(actual-expected), 3.e-6)

    def test_invalid_arrays_raise(self):
        """Reject malformed Python input before entering the C allocation path."""
        for (
            ell,
            edges,
            nquad,
        ) in (
            (
                np.array([np.nan]),
                self.edges,
                128,
            ),
            (
                self.ell,
                self.edges[::-1].copy(),
                128,
            ),
            (
                self.ell,
                self.edges,
                63,
            ),
        ):
            def attempt():
                self.ci.covariance_limber_spectra(
                    ell=ell,
                    a_edges=edges,
                    nquad=nquad,
                )
            assert_aborts(attempt)

    def test_multipole_batches_preserve_every_spectrum(self):
        """Batch boundaries and worker counts leave all radial sums unchanged."""
        from cosmolike_notebook_utils.covariance.gaussian import limber_spectra

        for linear in (False, True):
            for include_rsd in (False, True):
                self.ci.set_omp_threads(n=1)
                expected = self.ci.covariance_limber_spectra(
                    ell=self.ell,
                    a_edges=self.edges,
                    nquad=64,
                    nwindow=1025,
                    include_ia=True,
                    include_rsd=include_rsd,
                    linear=linear,
                )
                for threads in (1, 8):
                    self.ci.set_omp_threads(n=threads)
                    for batch_size in (
                        1,
                        4,
                        len(self.ell)+1,
                    ):
                        actual = limber_spectra(
                            interface=self.ci,
                            ell=self.ell,
                            a_edges=self.edges,
                            nquad=64,
                            nwindow=1025,
                            include_ia=True,
                            include_rsd=include_rsd,
                            linear=linear,
                            batch_size=batch_size,
                        )
                        # .view(np.uint64) compares the 64-bit patterns:
                        # bit-for-bit equality
                        for name in (
                            "spectra",
                            "windows",
                            "geometry",
                        ):
                            np.testing.assert_array_equal(
                                actual[name].view(np.uint64),
                                expected[name].view(np.uint64),
                            )
                        self.assertEqual(actual["nlens"], expected["nlens"])
                        self.assertEqual(actual["nsource"], expected["nsource"])


if "__main__" == __name__:
    unittest.main()
