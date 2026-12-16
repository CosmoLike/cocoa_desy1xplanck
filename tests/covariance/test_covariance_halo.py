"""Check halo integrals and their contributions to the non-Gaussian covariance.

The halo moments I11(k) and the five pair moments (halo_inputs.py
explains them) are mass integrals of the halo abundance, bias and
profile; halo_moments_cov computes them in C. The physical sigma,
multiplicity, bias, concentration and profile samples are shared inputs
from public core readers. The NumPy reference performs its own
quadrature construction and moment contraction. These tests do not
independently calibrate the halo fits or a massive-neutrino response.
Wavenumbers are in units of H0/c: k [h/Mpc] times c/H0 = 2997.92458
Mpc/h.
"""

import os
from pathlib import Path
import unittest
import numpy as np
import ctypes


# The halo checks are the fleet's opt-in tier (dozens of full mass
# integrations): they run only when COCOA_HALO_SLOW=1 is set, the
# same flag the halo-model suites of every project read.
RUN_SLOW = "1" == os.environ.get("COCOA_HALO_SLOW", "0")


@unittest.skipUnless(
    RUN_SLOW,
    "slow halo covariance checks; set "
    "COCOA_HALO_SLOW=1 to run",
)
class HaloCovariance(unittest.TestCase):
    """Check all five moments, low-mass completion and high-k convergence."""

    @classmethod
    def setUpClass(cls):
        """Initialize the pinned massless input and explicitly selected library."""
        import tempfile
        import cosmolike_desy1xplanck_interface as ci
        from cosmolike_notebook_utils import covariance as cov
        from cosmolike_notebook_utils.covariance.reference import halo_reference
        import survey_inputs as setup

        temporary = tempfile.TemporaryDirectory(prefix="cocoa_covariance_")
        cls.addClassCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        setup.create_inputs(directory=directory/"inputs")
        cls.ci = ci
        cls.reference = halo_reference
        cls.configuration = setup.initialize(ci=ci, directory=directory/"inputs")
        import halo_inputs as adapter
        cls.inputs = adapter.HaloInputs(
            project_library=ci.__file__,
            covariance_library=ci.__file__,
        )
        cls.original_threads = cls.inputs.core.omp_get_max_threads()
        # three scale factors and seven wavenumbers, 0 to 300 h/Mpc,
        # converted to H0/c units; every scale factor uses the same row
        cls.a = np.array([
            0.35,
            0.7,
            0.95,
        ])
        wave = np.array([
            0.,
            0.01,
            0.1,
            1.,
            10.,
            100.,
            300.,
        ])*2997.92458
        cls.k = np.tile(wave, (len(cls.a), 1))
        cls.edges = cov.halo_mass_edges()

    @classmethod
    def tearDownClass(cls):
        """Restore the caller's OpenMP setting after the reproducibility sweep."""
        cls.ci.set_omp_threads(cls.original_threads)

    def test_public_notebook_halo_components(self):
        """Public owned arrays preserve moments and assemble finite responses.

        The C moment sums already have an independent NumPy oracle below.
        This check exercises the C++ shapes and the shared Python batching,
        including finite-difference responses and all angular halo terms.
        """
        from cosmolike_notebook_utils import covariance as cov

        single, moments = self.inputs.compute(
            a=self.a,
            k=self.k,
            edges=self.edges,
            nquad=64,
        )
        public = self.ci.covariance_halo_moments(
            a=self.a,
            k=self.k,
            lnm_edges=self.edges,
            nquad=64,
        )
        np.testing.assert_array_equal(x=public[0], y=single)
        np.testing.assert_array_equal(x=public[1], y=moments)

        response = cov.halo_power_response(
            interface=self.ci,
            a=self.a,
            k=self.k[:, 1:4],
            lnm_edges=self.edges,
            accuracy_boost=1,
            mnu=0.0,
        )
        refined = cov.halo_power_response(
            interface=self.ci,
            a=self.a,
            k=self.k[:, 1:4],
            lnm_edges=self.edges,
            accuracy_boost=2,
            mnu=0.0,
        )
        self.assertEqual(response.shape, (3, 3))
        self.assertTrue(np.all(np.isfinite(response)))
        np.testing.assert_allclose(
            actual=response,
            desired=refined,
            rtol=5.e-4,
        )

        trispectrum = cov.halo_trispectrum(
            interface=self.ci,
            a=0.7,
            k=self.k[1, 1:4],
            lnm_edges=self.edges,
            accuracy_boost=1,
            mnu=0.0,
        )
        self.assertEqual(trispectrum["terms"].shape, (5, 6))
        self.assertTrue(np.all(np.isfinite(trispectrum["terms"])))
        with self.assertRaises(ValueError):
            cov.halo_power_response(
                interface=self.ci,
                a=self.a,
                k=self.k[:, 1:4],
                lnm_edges=self.edges,
                accuracy_boost=1,
                mnu=0.06,
            )

    def test_power_vector_and_matrix_axes(self):
        """A singleton matrix axis stays a matrix; a vector stays 1D."""
        wave = self.k[1, 1:4].copy()
        vector = self.ci.covariance_power(
            a=0.7,
            k=wave,
            linear=True,
        )
        self.assertEqual(vector.shape, (3,))
        for grid in (wave[None, :], wave[:, None]):
            matrix = self.ci.covariance_power(
                a=0.7,
                k=grid,
                linear=True,
            )
            self.assertEqual(matrix.shape, grid.shape)
            np.testing.assert_array_equal(matrix.ravel(), vector)

    def test_i11_only_batches_preserve_mass_sums(self):
        """Omitting pair moments preserves I11, including zero k and SIMD tails.

        Response derivatives need nearby one-profile integrals only. Grouping
        redshifts or wavenumbers must preserve their mass sums and unresolved
        low-mass completion, regardless of which worker computes a row.
        .view(np.uint64) compares the 64-bit patterns: bitwise equality.
        """
        self.ci.set_omp_threads(1)
        expected, unused = self.ci.covariance_halo_moments(
            a=self.a,
            k=self.k,
            lnm_edges=self.edges,
            nquad=64,
        )
        for threads in (
            1,
            2,
            4,
            8,
        ):
            self.ci.set_omp_threads(threads)
            for count in (
                1,
                2,
                3,
                7,
            ):
                actual, omitted = self.ci.covariance_halo_moments(
                    a=self.a,
                    k=self.k[:, :count].copy(),
                    lnm_edges=self.edges,
                    nquad=64,
                    pair_moments=False,
                )
                self.assertIsNone(omitted)
                self.assertFalse(np.shares_memory(actual, self.k))
                np.testing.assert_array_equal(
                    x=actual.view(np.uint64),
                    y=expected[:, :count].view(np.uint64),
                )

    def test_response_endpoint_batching(self):
        """The two derivative endpoints match separate three-point requests.

        The central I11 value is not used by a centered logarithmic slope.
        Compare retained endpoints after grouping them by redshift against
        independent calls with a repeated redshift for each wavenumber.
        """
        shift = np.exp(np.array([
            -0.01,
            0.0,
            0.01,
        ]))
        expected = np.empty((
            len(self.a),
            6,
            2,
        ))
        self.ci.set_omp_threads(1)
        for row, a in enumerate(self.a):
            shifted = self.k[row, 1:, None]*shift
            single, unused = self.ci.covariance_halo_moments(
                a=np.full(6, a),
                k=shifted,
                lnm_edges=self.edges,
                nquad=64,
            )
            expected[row] = single[:, [0, 2]]

        endpoints = self.k[:, 1:, None]*shift[[0, 2]]
        for threads in (
            1,
            2,
            4,
            8,
        ):
            self.ci.set_omp_threads(threads)
            actual, unused = self.ci.covariance_halo_moments(
                a=self.a,
                k=endpoints.reshape(len(self.a), -1),
                lnm_edges=self.edges,
                nquad=64,
                pair_moments=False,
            )
            np.testing.assert_array_equal(
                x=actual.reshape(expected.shape).view(np.uint64),
                y=expected.view(np.uint64),
            )

    def test_power_row_batch(self):
        """Batched reads preserve serial interpolation bits at every thread count."""
        wave = np.geomspace(
            0.001,
            1.e6,
            39,
        ).reshape(3, 13)
        for linear in (True, False):
            expected = self.ci.covariance_power(
                a=0.7,
                k=wave.ravel(),
                linear=linear,
            ).reshape(wave.shape)
            for threads in (
                1,
                2,
                4,
                8,
            ):
                self.ci.set_omp_threads(threads)
                actual = self.ci.covariance_power(
                    a=0.7,
                    k=wave,
                    linear=linear,
                )
                np.testing.assert_array_equal(
                    actual.view(np.uint64),
                    expected.view(np.uint64),
                )

    def test_independent_mass_contraction(self):
        """Use NumPy GL nodes and independent sums of supplied physical samples."""
        # Split the first panel to request ordinary finite integrals.
        # This retains the strict contraction test across the deep domain;
        # Wynn extrapolation has a separate convergence test below.
        midpoint = (self.edges[0]+self.edges[1])/2
        edges = np.sort(np.append(self.edges, midpoint))
        actual = self.inputs.compute(
            a=self.a,
            k=self.k,
            edges=edges,
            nquad=64,
        )
        samples = self.inputs.sample(
            a=self.a,
            k=self.k,
            edges=edges,
            nquad=64,
        )
        expected = self.reference.moments(**samples)
        for measured, reference in zip(actual, expected):
            np.testing.assert_allclose(
                measured,
                reference,
                rtol=2.e-11,
            )

    def test_wynn_tail_against_resolved_integral(self):
        """Check extrapolation against deep finite sums, including zero k.

        The control uses 256 nodes in every panel and the existing additive
        completion. The default has 32-node tail panels and Wynn followed
        by a small residual completion. These are different numerical
        methods, so compare their convergence instead of demanding bits.
        """
        midpoint = (self.edges[0]+self.edges[1])/2
        edges = np.sort(np.append(self.edges, midpoint))
        expected = self.inputs.compute(
            a=self.a,
            k=self.k,
            edges=edges,
            nquad=256,
        )
        for nquad in (
            96,
            128,
            256,
        ):
            actual = self.inputs.compute(
                a=self.a,
                k=self.k,
                edges=self.edges,
                nquad=nquad,
            )
            np.testing.assert_allclose(
                actual[0][:, 0],
                1,
                rtol=0,
                atol=4.e-15,
            )
            # At k <= 10 h/Mpc the normal mass quadrature is converged.
            # The existing high-k test separately refines oscillatory NFW
            # profiles with 512/1024 nodes, leaving its tolerance intact.
            np.testing.assert_allclose(
                actual[0][:, :5],
                expected[0][:, :5],
                rtol=1.e-6,
                atol=0,
            )
            # Hold the upper quadrature fixed when checking the cheap
            # tail's effect on pair moments. Otherwise differences in the
            # resolved halo quadrature would obscure this test's purpose.
            finite = self.inputs.compute(
                a=self.a,
                k=self.k,
                edges=edges,
                nquad=nquad,
            )
            np.testing.assert_allclose(
                actual[1],
                finite[1],
                rtol=2.e-11,
                atol=0,
            )

    def test_unresolved_mass_and_diagonal_identity(self):
        """I11(0)=1 and the two I13 orderings agree for identical wavenumbers."""
        for minimum in (
            1.e6,
            1.e9,
            1.e11,
        ):
            edges = np.linspace(
                np.log(minimum),
                np.log(1.e17),
                9,
            )
            single, moments = self.inputs.compute(
                a=self.a,
                k=self.k,
                edges=edges,
                nquad=128,
            )
            np.testing.assert_allclose(
                single[:, 0],
                1.0,
                rtol=0,
                atol=4.e-15,
            )
            pair = 0
            for first in range(self.k.shape[1]):
                for second in range(first, self.k.shape[1]):
                    if first == second:
                        np.testing.assert_array_equal(
                            moments[2, :, pair],
                            moments[3, :, pair],
                        )
                    pair += 1

    def test_mass_refinement_at_large_wavenumber(self):
        """Resolve profile oscillations through 300 h/Mpc before choosing a rule."""
        coarse = self.inputs.compute(
            a=self.a,
            k=self.k,
            edges=self.edges,
            nquad=512,
        )
        fine = self.inputs.compute(
            a=self.a,
            k=self.k,
            edges=self.edges,
            nquad=1024,
        )
        for first, second in zip(coarse, fine):
            relative = np.max(np.abs(first/second-1))
            print(f"  halo moment mass refinement: {relative:.9e}", flush=True)
            self.assertLess(relative, 1.e-6)

    def test_reference_length_dimensions(self):
        """Shared samples preserve each moment's dimension under length conversion."""
        samples = self.inputs.sample(
            a=self.a,
            k=self.k,
            edges=self.edges,
            nquad=64,
        )
        original = self.reference.moments(**samples)
        # c/H0 in Mpc for h = 0.7 (2997.92458/0.7): a change of length unit
        # divides the densities by scale^3 and multiplies the moments by
        # scale to their length powers 3, 3, 6, 6, 9
        scale = 4282.7494
        converted = dict(samples)
        converted["number_density"] = samples["number_density"]/scale**3
        converted["rho_cb"] = samples["rho_cb"]/scale**3
        result = self.reference.moments(**converted)
        np.testing.assert_allclose(
            original[0],
            result[0],
            rtol=1.e-13,
        )
        for role, exponent in enumerate((
            3,
            3,
            6,
            6,
            9,
        )):
            np.testing.assert_allclose(
                original[1][role],
                result[1][role]/scale**exponent,
                rtol=1.e-13,
            )

    def test_small_batches_match_shared_tables(self):
        """Small k batches retain the corresponding complete-table moments.

        These small calls expose loops with too few outer iterations for
        eight workers. One, two and three k rows exercise different mass
        partitions, including an uneven split among workers. Every mass
        sum and the completion at zero wavenumber must stay bitwise equal.
        """
        self.ci.set_omp_threads(1)
        single, moments = self.inputs.compute(
            a=self.a,
            k=self.k,
            edges=self.edges,
            nquad=128,
        )
        # the pair order of the moments: (first, second) runs over the
        # upper triangle of the k grid, diagonal included
        first, second = np.triu_indices(n=self.k.shape[1])
        for threads in (
            1,
            2,
            4,
            8,
        ):
            self.ci.set_omp_threads(threads)
            for nk in (
                1,
                2,
                3,
            ):
                selected_pairs = np.flatnonzero(a=(first < nk) & (second < nk))
                for row in range(len(self.a)):
                    actual_single, actual_moments = self.inputs.compute(
                        a=self.a[row:row+1],
                        k=self.k[row:row+1, :nk],
                        edges=self.edges,
                        nquad=128,
                    )
                    expected_single = single[row:row+1, :nk]
                    expected_moments = moments[:, row:row+1, selected_pairs]
                    np.testing.assert_array_equal(
                        x=actual_single.view(np.uint64),
                        y=expected_single.view(np.uint64),
                    )
                    np.testing.assert_array_equal(
                        x=actual_moments.view(np.uint64),
                        y=expected_moments.view(np.uint64),
                    )

    def test_repeated_threads_and_state_refresh(self):
        """Repeat complete builds at 1/4/8 threads; no static covariance state."""
        original = None
        for threads in (
            1,
            4,
            8,
            1,
            8,
        ):
            self.ci.set_omp_threads(threads)
            actual = self.inputs.compute(
                a=self.a,
                k=self.k,
                edges=self.edges,
                nquad=128,
            )
            if original is None:
                original = actual
            for measured, reference in zip(actual, original):
                np.testing.assert_array_equal(measured, reference)
        changed = self.inputs.compute(
            a=self.a*0.99,
            k=self.k,
            edges=self.edges,
            nquad=128,
        )
        self.assertFalse(np.array_equal(changed[1], original[1]))
        restored = self.inputs.compute(
            a=self.a,
            k=self.k,
            edges=self.edges,
            nquad=128,
        )
        for measured, reference in zip(restored, original):
            np.testing.assert_array_equal(measured, reference)


# Validate halo response conventions and the five trispectrum partitions.
#
# Two C routines of cosmolike/covariances/non_gaussian_cov.c are checked:
#
#   halo_trispectrum_cov: the connected matter trispectrum T(k, q) (the
#     four-point function the non-Gaussian covariance needs) as five
#     halo-model terms, by how the four density legs (k, -k, q, -q) are
#     shared among halos: one halo (T_1h), two halos as 1+3 (T_13) or 2+2
#     (T_22), three halos (T_3h) and four halos (T_4h, the tree-level
#     perturbation-theory term);
#   halo_response_cov: the response D = dP/d(delta_b) of the power spectrum
#     to a long-wavelength background density mode delta_b, which the
#     super-sample covariance (SSC) needs; growth and dilation are the
#     coefficients of D = (growth - dilation x slope) P_2h + I12.
#
# Independent checks use explicit labelled halo partitions and EdS
# (Einstein-de Sitter perturbation theory) Wick diagrams. The response test
# differentiates a specified halo-power model; it does not certify that
# model's nonlinear calibration. The C routines are called through ctypes
# (argtypes and restype declare their C signatures).

def rows(array):
    """Return C row pointers for live, possibly padded NumPy storage."""
    pointer = ctypes.POINTER(ctypes.c_double)
    output = (pointer*len(array))()
    for row in range(len(array)):
        output[row] = array[row].ctypes.data_as(pointer)
    return output


def power(k):
    """A regular linear test spectrum with a turnover near k=1.

    Arguments:
      k = wavenumber (arbitrary units).

    Returns:
      k/(1 + k^2)^2.
    """
    return k/(1+k*k)**2


class NonGaussianCovariance(unittest.TestCase):
    """Check assembly independently of the mass and angular integrators."""

    @classmethod
    def setUpClass(cls):
        """Load the repository references and project C symbols.

        Declares halo_response_cov(n, growth, dilation, fractional,
        inputs[][], output[][]) and halo_trispectrum_cov(n, pk[][],
        i11[][], moments[][], tree[][], output[][]), and saves the
        caller's OpenMP thread count.
        """
        import cosmolike_desy1xplanck_interface as ci
        from cosmolike_notebook_utils.covariance.reference import cng_reference
        from cosmolike_notebook_utils.covariance.reference import non_gaussian_reference

        cls.modules = {
            "cng_reference": cng_reference,
            "non_gaussian_reference": non_gaussian_reference,
        }
        cls.library = ctypes.CDLL(ci.__file__)
        integer = ctypes.c_int
        real = ctypes.c_double
        pointer = ctypes.POINTER(ctypes.POINTER(real))
        cls.library.halo_response_cov.argtypes = [
            integer,
            real,
            real,
            integer,
            pointer,
            pointer,
        ]
        cls.library.halo_response_cov.restype = None
        cls.library.halo_trispectrum_cov.argtypes = [integer]+[pointer]*5
        cls.library.halo_trispectrum_cov.restype = None
        cls.library.omp_set_num_threads.argtypes = [integer]
        cls.library.omp_get_max_threads.restype = integer
        cls.original_threads = cls.library.omp_get_max_threads()

    @classmethod
    def tearDownClass(cls):
        """Restore the caller's thread setting after repeated evaluations."""
        cls.library.omp_set_num_threads(cls.original_threads)

    def response(
        self,
        inputs,  # rows of linear and target power, I11, I02, I12 and log slope
        growth,  # growth coefficient in the power response
        dilation,  # dilation coefficient in the power response
        fractional,  # True rescales the halo response to the target power
    ):
        """Call the C response builder and check padded output canaries.

        The output gets three extra NaN columns (canaries) the C code
        must not touch.

        Arguments:
          inputs           = six rows [P_lin, P_target, I11, I02, I12, slope], slope =
                             dlnP/dlnk.
          growth, dilation = the response coefficients.
          fractional       = True rescales the halo response to P_target.

        Returns:
          array [2, n]: P_halo and the response D.
        """
        count = inputs.shape[1]
        output = np.full((2, count+3), np.nan)
        self.library.halo_response_cov(
            count,
            growth,
            dilation,
            int(fractional),
            rows(inputs),
            rows(output),
        )
        self.assertTrue(np.all(np.isnan(output[:, count:])))
        return output[:, :count].copy()

    def trispectrum(
        self,
        pk,  # linear powers at K and Q [2, n]
        i11,  # I11 halo moments at K and Q [2, n]
        moments,  # I02, I12, two I13 permutations and I04 [5, n]
        tree,  # angle-averaged tree power, bispectrum and trispectrum [3, n]
    ):
        """Call the C assembler, retaining all five contributions separately.

        Arguments:
          pk      = linear power at K and Q [2, n].
          i11     = the halo moment I11 at K and Q [2, n].
          moments = rows I02, I12, I13(K,Q,Q), I13(K,K,Q), I04 [5, n].
          tree    = angle-averaged tree-level power, bispectrum and trispectrum [3,
                    n].

        Returns:
          array [5, n]: T_1h, T_13, T_22, T_3h, T_4h.
        """
        count = pk.shape[1]
        output = np.full((5, count+3), np.nan)
        self.library.halo_trispectrum_cov(
            count,
            rows(pk),
            rows(i11),
            rows(moments),
            rows(tree),
            rows(output),
        )
        self.assertTrue(np.all(np.isnan(output[:, count:])))
        return output[:, :count].copy()

    def test_labelled_halo_partitions(self):
        """Enumerate the four 1+3 partitions and every other halo grouping."""
        tree_reference = self.modules["cng_reference"]
        reference = self.modules["non_gaussian_reference"]
        # three labelled halo species: number density, volume (mass over
        # mean density), bias and radius of a Gaussian profile
        # u(k) = exp(-k^2 r^2/2); the moments below are the halo-model
        # mass integrals written as sums over the species
        count = np.array([
            0.2,
            0.3,
            0.1,
        ])
        volume = np.array([
            0.7,
            1.1,
            1.8,
        ])
        bias = np.array([
            0.8,
            1.3,
            1.9,
        ])
        radii = np.array([
            0.1,
            0.3,
            0.5,
        ])
        for first, second in (
            (0.3, 0.7),
            (1., 1.),
            (0.7, 0.3),
        ):
            uk = np.exp(-first**2*radii**2/2)
            uq = np.exp(-second**2*radii**2/2)
            product = uk*uq
            moments = np.array(
                [
                    np.sum(count*volume**2*product),
                    np.sum(count*bias*volume**2*product),
                    np.sum(count*bias*volume**3*product*uq),
                    np.sum(count*bias*volume**3*product*uk),
                    np.sum(count*volume**4*product**2),
                ],
            )[:, None]
            i11 = np.array([np.sum(count*bias*volume*uk),
                            np.sum(count*bias*volume*uq)])[:, None]
            pk = np.array([power(first), power(second)])[:, None]
            tree = tree_reference.reduced_averages(
                first_k=first,
                second_k=second,
                power=power,
            )[:, None]
            actual = self.trispectrum(
                pk=pk,
                i11=i11,
                moments=moments,
                tree=tree,
            )
            expected = reference.partition_terms(
                first_k=first,
                second_k=second,
                power=power,
                count=count,
                volume=volume,
                bias=bias,
                profile_k=uk,
                profile_q=uq,
                tree_reference=tree_reference,
                nquad=256,
            )
            np.testing.assert_allclose(
                actual[:, 0],
                expected,
                rtol=2.e-12,
            )

    def test_response_by_power_differentiation(self):
        """Use the published two-halo slope, including the I11 scale dependence.

        growth = 47/21 and dilation = 1/3 are the isotropic halo response
        of Takada & Hu (2013). The expected derivative is a centered finite
        difference (step 1e-5) of the power after a background mode
        delta: amplitude exp(47 delta/21), wavenumbers dilated by
        exp(-delta/3), one-halo term shifted by delta I12.
        """
        k = np.geomspace(
            0.1,
            2.,
            13,
        )
        exponent = -1.3
        halo_exponent = -0.15
        linear = k**exponent
        i11 = k**halo_exponent
        one_halo = np.full(len(k), 0.07)
        biased_one_halo = np.full(len(k), 0.11)
        target = linear+0.8
        slope = np.full(len(k), exponent+2*halo_exponent)
        inputs = np.array([
            linear,
            target,
            i11,
            one_halo,
            biased_one_halo,
            slope,
        ])
        actual = self.response(
            inputs=inputs,
            growth=47/21,
            dilation=1/3,
            fractional=False,
        )
        step = 1.e-5
        values = []
        for sign in (-1, 1):
            delta = sign*step
            shifted_k = k*np.exp(-delta/3)
            values.append(
                np.exp(47*delta/21)*shifted_k**(exponent+2*halo_exponent)
                          +one_halo+delta*biased_one_halo,
            )
        derivative = (values[1]-values[0])/(2*step)
        np.testing.assert_allclose(
            actual[1],
            derivative,
            rtol=3.e-9,
        )
        np.testing.assert_allclose(
            actual[0],
            i11**2*linear+one_halo,
            rtol=2.e-15,
        )
        fractional = self.response(
            inputs=inputs,
            growth=47/21,
            dilation=1/3,
            fractional=True,
        )
        np.testing.assert_allclose(
            fractional[1],
            actual[1]/actual[0]*target,
            rtol=3.e-15,
        )

    def test_projected_tree_limit(self):
        """R1+RK/6 equals 17/7-n/2 in the linear regime, independently of code.

        R1 = 1 + 26/21 - n/3 (isotropic) and RK = 8/7 - n (tidal) are the
        tree-level responses for a spectrum of slope n; with growth 17/7
        and dilation 1/2 the C response must reproduce R1 + RK/6.
        """
        slopes = np.array([
            -2.5,
            -2.,
            -1.5,
            -1.,
            0.,
            1.,
            2.,
        ])
        pk = np.linspace(
            0.1,
            1.,
            len(slopes),
        )
        inputs = np.array(
            [
                pk,
                pk,
                np.ones_like(pk),
                np.zeros_like(pk),
                np.zeros_like(pk),
                slopes,
            ],
        )
        actual = self.response(
            inputs=inputs,
            growth=17/7,
            dilation=1/2,
            fractional=False,
        )
        isotropic = 1+26/21-slopes/3
        tidal = 8/7-slopes
        np.testing.assert_allclose(
            actual[1]/pk,
            isotropic+tidal/6,
            rtol=3.e-15,
        )

    def test_length_dimensions_and_negative_terms(self):
        """All halo terms have length^9, and a negative tree term is retained.

        scale = 4282.7494 is c/H0 in Mpc for h = 0.7 (2997.92458/0.7): a
        change of length unit multiplies each input by scale to its length
        power (P: 3; moments: 3, 3, 6, 6, 9; tree: 3, 6, 9), and every
        trispectrum term must then change by scale^9. The seeds of this
        test and the next only fix the random draws.
        """
        generator = np.random.default_rng(seed=1302699425)
        pk = generator.uniform(
            0.1,
            0.9,
            size=(2, 17),
        )
        i11 = generator.uniform(
            0.5,
            1.1,
            size=(2, 17),
        )
        moments = generator.uniform(
            0.01,
            0.1,
            size=(5, 17),
        )
        tree = generator.normal(size=(3, 17))
        actual = self.trispectrum(
            pk=pk,
            i11=i11,
            moments=moments,
            tree=tree,
        )
        self.assertTrue(np.any(0.0 > actual[4]))
        scale = 4282.7494
        converted_moments = moments.copy()
        for role, exponent in enumerate((
            3,
            3,
            6,
            6,
            9,
        )):
            converted_moments[role] *= scale**exponent
        converted_tree = tree.copy()
        for role, exponent in enumerate((
            3,
            6,
            9,
        )):
            converted_tree[role] *= scale**exponent
        converted = self.trispectrum(
            pk=pk*scale**3,
            i11=i11,
            moments=converted_moments,
            tree=converted_tree,
        )
        np.testing.assert_allclose(
            converted/scale**9,
            actual,
            rtol=1.e-12,
        )

    def test_repeated_threads(self):
        """Odd SIMD groups and all five terms are bitwise stable across threads."""
        generator = np.random.default_rng(seed=2026100325)
        pk = generator.uniform(
            0.1,
            1.,
            size=(2, 65),
        )
        i11 = generator.uniform(
            0.5,
            1.,
            size=(2, 65),
        )
        moments = generator.uniform(
            0.01,
            1.,
            size=(5, 65),
        )
        tree = generator.normal(size=(3, 65))
        inputs = generator.uniform(
            0.2,
            1.,
            size=(6, 65),
        )
        original = None
        for threads in (
            1,
            4,
            8,
            1,
            8,
        ):
            self.library.omp_set_num_threads(threads)
            response = self.response(
                inputs=inputs,
                growth=17/7,
                dilation=1/2,
                fractional=True,
            )
            terms = self.trispectrum(
                pk=pk,
                i11=i11,
                moments=moments,
                tree=tree,
            )
            if original is None:
                original = (response, terms)
            for actual, expected in zip((response, terms), original):
                np.testing.assert_array_equal(actual, expected)


if "__main__" == __name__:
    unittest.main()
