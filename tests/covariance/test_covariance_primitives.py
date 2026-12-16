"""Check Gaussian covariance primitives and connected covariance projection.

The Gaussian covariance of two angular power spectra at one multipole is
the Wick (Gaussian-field) pairing

    Cov[C_AB, C_CD](l) = [S_AC S_BD + S_AD S_BC]/((2l + 1) f_sky),
    S_XY = C_XY + N_X delta_XY  (signal plus shot or shape noise),

computed by gaussian_wick_cov; include_nn chooses whether the pure noise
product N N stays in (the real-space covariance takes it instead from
pair counts, gaussian_noise_pair_cov and annulus_pair_area_cov).
gaussian_project_cov projects a harmonic covariance onto bins,
Cov_ij = sum_l K_i(l) Cov(l) K_j(l). The functions live in
cosmolike/covariances/gaussian_cov.c and are called through ctypes
(argtypes and restype declare their C signatures).

The repository supplies independent NumPy and mpmath (arbitrary
precision) oracles. Tests call symbols from the normally built project
interface, including padded output checks at the C boundary. No separate
development library is required.
"""

import ctypes
import unittest
import numpy as np
from abort_check import assert_aborts
import pytest


def row_pointers(array):
    """Return C double row pointers for a live float64 2D NumPy array.

    Arguments:
        array = float64 [nrow, ncolumn], with contiguous individual rows. Distinct rows
                may be separated by padding.
    Returns:
        ctypes array of nrow double pointers; the caller retains array.
    """
    double_pointer = ctypes.POINTER(ctypes.c_double)
    pointer_array = (double_pointer*array.shape[0])()
    for row in range(array.shape[0]):
        pointer_array[row] = array[row].ctypes.data_as(double_pointer)
    return pointer_array


class CovariancePrimitives(unittest.TestCase):
    """Compare the C primitives with closed forms and independent NumPy algebra."""

    @classmethod
    def setUpClass(cls):
        """Load the repository oracle and normally built project interface.

        Declares the C signatures of gaussian_wick_cov,
        gaussian_project_cov, annulus_pair_area_cov and
        gaussian_noise_pair_cov, and saves the caller's OpenMP thread
        count.
        """
        import cosmolike_desy1xplanck_interface as ci
        from cosmolike_notebook_utils.covariance.reference import gaussian_reference

        cls.reference = gaussian_reference
        cls.library = ctypes.CDLL(ci.__file__)
        double_pointer = ctypes.POINTER(ctypes.c_double)
        row_pointer = ctypes.POINTER(double_pointer)
        cls.library.gaussian_wick_cov.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            row_pointer,
            double_pointer,
            ctypes.c_int,
            double_pointer,
        ]
        cls.library.gaussian_wick_cov.restype = None
        cls.library.gaussian_project_cov.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            row_pointer,
            row_pointer,
            double_pointer,
            row_pointer,
            row_pointer,
        ]
        cls.library.gaussian_project_cov.restype = None
        cls.library.annulus_pair_area_cov.argtypes = [ctypes.c_double]*3
        cls.library.annulus_pair_area_cov.restype = ctypes.c_double
        cls.library.gaussian_noise_pair_cov.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            double_pointer,
            ctypes.c_double,
        ]
        cls.library.gaussian_noise_pair_cov.restype = ctypes.c_double
        cls.library.omp_set_num_threads.argtypes = [ctypes.c_int]
        cls.library.omp_set_num_threads.restype = None
        cls.library.omp_get_max_threads.argtypes = []
        cls.library.omp_get_max_threads.restype = ctypes.c_int
        cls.original_threads = cls.library.omp_get_max_threads()

    @classmethod
    def tearDownClass(cls):
        """Restore the caller's OpenMP setting after the thread-count sweep."""
        cls.library.omp_set_num_threads(cls.original_threads)

    def wick(
        self,
        signal,  # signal spectra [n_field, n_field, n_ell]
        noise,  # diagonal noise power per field
        left,  # first pair of catalog field indices
        right,  # second pair of catalog field indices
        ell_min=0,  # first multipole in the signal tables
        include_nn=False,  # include the product of the two noise powers
    ):
        """Call the C Wick primitive for two catalog pairs at fsky=0.2.

        Arguments: signal [nfield,nfield,nell], diagonal noise [nfield],
            left/right catalog pairs, first multipole, and noise-product switch.
        Returns: float64 [nell], with the supplied signal arrays unchanged.
        """
        field_a, field_b = left
        field_c, field_d = right
        cross_signal = np.ascontiguousarray(
            [
                signal[field_a, field_c],
                signal[field_b, field_d],
                signal[field_a, field_d],
                signal[field_b, field_c],
            ],
        )
        noise_matrix = np.diag(noise)
        cross_noise = np.array(
            [
                noise_matrix[field_a, field_c],
                noise_matrix[field_b, field_d],
                noise_matrix[field_a, field_d],
                noise_matrix[field_b, field_c],
            ],
        )
        output = np.empty(signal.shape[-1])
        pointer = ctypes.POINTER(ctypes.c_double)
        # ctypes follows the C signature positionally: grid, sky fraction,
        # four signal rows, four noise powers, NN switch, output buffer.
        self.library.gaussian_wick_cov(
            ell_min,
            len(output),
            0.2,
            row_pointers(cross_signal),
            cross_noise.ctypes.data_as(pointer),
            int(include_nn),
            output.ctypes.data_as(pointer),
        )
        return output

    def project(
        self,
        left,  # left projection rows [n_left, n_ell]
        right,  # right projection rows [n_right, n_ell]
        harmonic,  # harmonic covariance weight for each multipole
    ):
        """Return the C projection using padded scratch and output rows.

        Arguments: left [nleft,nell], right [nright,nell], harmonic [nell].
        Returns: float64 [nleft,nright]. Padding canaries (three NaN
            columns after each row) are checked to detect writes beyond
            the physical columns.
        """
        nleft, nell = left.shape
        nright = len(right)
        scratch = np.full((nleft, nell+3), np.nan)
        output = np.full((nleft, nright+3), np.nan)
        pointer = ctypes.POINTER(ctypes.c_double)
        self.library.gaussian_project_cov(
            nleft,
            nright,
            nell,
            row_pointers(left),
            row_pointers(right),
            harmonic.ctypes.data_as(pointer),
            row_pointers(scratch),
            row_pointers(output),
        )
        self.assertTrue(np.all(np.isnan(scratch[:, nell:])))
        self.assertTrue(np.all(np.isnan(output[:, nright:])))
        return output[:, :nright].copy()

    def test_all_pairs_wick_and_psd(self):
        """Keep every field pair, signed correlations, both NN choices, and PSD."""
        # the seeds of this file only fix the random draws. signal[i, j, l]
        # = sum_k F[i, k, l] F[j, k, l] (np.einsum spells out the index
        # sum) is a positive-semidefinite 4 x 4 field matrix at every l
        generator = np.random.default_rng(seed=60105779)
        factors = generator.normal(size=(
            4,
            4,
            37,
        ))
        signal = np.einsum(
            "ikl,jkl->ijl",
            factors,
            factors,
        )*1.e-8
        noise = np.array([
            2.e-8,
            3.e-8,
            4.e-9,
            7.e-9,
        ])
        pairs = []
        for first in range(4):
            for second in range(first, 4):
                pairs.append((first, second))
        for include_nn in (False, True):
            expected = self.reference.harmonic_covariance(
                signal=signal,
                noise=noise,
                pairs=pairs,
                ell_min=2,
                fsky=0.2,
                include_nn=include_nn,
            )
            actual = np.empty_like(expected)
            for left, pair_left in enumerate(pairs):
                for right, pair_right in enumerate(pairs):
                    actual[left, right] = self.wick(
                        signal=signal,
                        noise=noise,
                        left=pair_left,
                        right=pair_right,
                        ell_min=2,
                        include_nn=include_nn,
                    )
            np.testing.assert_allclose(
                actual,
                expected,
                rtol=3.e-14,
                atol=1.e-29,
            )
            np.testing.assert_allclose(
                actual,
                actual.swapaxes(0, 1),
                rtol=3.e-14,
                atol=1.e-29,
            )
            # positive semidefinite at every multipole: the smallest
            # eigenvalue of the unit-diagonal (correlation) matrix is not
            # negative beyond rounding
            for node in range(signal.shape[-1]):
                matrix = actual[:, :, node]
                scale = np.sqrt(np.outer(np.diag(matrix), np.diag(matrix)))
                minimum = np.linalg.eigvalsh(matrix/scale)[0]
                self.assertGreaterEqual(minimum, -1.e-12)

    def test_integer_band_mode_count(self):
        """Disjoint bands recover the Gaussian variance from their exact mode counts."""
        signal = np.full((
            1,
            1,
            30,
        ), 2.e-7)
        noise = np.array([3.e-8])
        harmonic = self.wick(
            signal=signal,
            noise=noise,
            left=(0, 0),
            right=(0, 0),
            ell_min=2,
            include_nn=True,
        )
        # two disjoint bands with (2l+1) weights: each band's variance is
        # 2 (S + N)^2/(f_sky x number of modes), and the bands are
        # uncorrelated
        ell = np.arange(2, 32)
        operators = np.zeros((2, len(ell)))
        expected_diagonal = []
        for row, (low, high) in enumerate(((2, 9), (10, 31))):
            selected = (ell >= low) & (ell <= high)
            mode_weights = 2*ell[selected]+1
            mode_count = np.sum(mode_weights)
            operators[row, selected] = mode_weights/mode_count
            expected_diagonal.append(2*(2.e-7+3.e-8)**2/(0.2*mode_count))
        actual = self.project(
            left=operators,
            right=operators,
            harmonic=harmonic,
        )
        np.testing.assert_allclose(
            actual,
            np.diag(expected_diagonal),
            rtol=3.e-15,
        )

    def test_projection_shapes_and_threads(self):
        """Exercise signed operators, SIMD edge groups, padding, and 1/4/8 workers."""
        generator = np.random.default_rng(seed=201208568)
        for (
            nleft,
            nright,
            nell,
        ) in (
            (
                1,
                1,
                1,
            ),
            (
                3,
                5,
                7,
            ),
            (
                9,
                7,
                103,
            ),
            (
                20,
                20,
                50001,
            ),
        ):
            left = generator.normal(size=(nleft, nell))
            right = generator.normal(size=(nright, nell))
            harmonic = generator.normal(size=nell)*1.e-12
            expected = self.reference.project_block(
                kernel_left=left,
                kernel_right=right,
                harmonic=harmonic,
            )
            first = None
            for threads in (
                1,
                4,
                8,
            ):
                self.library.omp_set_num_threads(threads)
                actual = self.project(
                    left=left,
                    right=right,
                    harmonic=harmonic,
                )
                # Cancellation can make one element nearly zero. Bound the
                # error by the absolute sum of its products, not by that zero.
                absolute_sum = self.reference.project_block(
                    kernel_left=np.abs(left),
                    kernel_right=np.abs(right),
                    harmonic=np.abs(harmonic),
                )
                self.assertTrue(np.all(np.abs(actual-expected) <= 3.e-13*absolute_sum))
                if first is None:
                    first = actual
                else:
                    np.testing.assert_array_equal(actual, first)
                repeated = self.project(
                    left=left,
                    right=right,
                    harmonic=harmonic,
                )
                np.testing.assert_array_equal(actual, repeated)

    def test_pure_noise_catalogs_and_components(self):
        """Audit ordered pairs, shear components, reversed pairs and zero cross blocks."""
        pointer = ctypes.POINTER(ctypes.c_double)
        # noise N = sigma^2/n for two catalogs, pair area [sr^2], and the
        # catalog IDs A, B, C, D of the two observables (2 and 3 are two
        # different catalogs; the probe indices 0-3 are xi+, xi-,
        # gamma_t, w)
        noise = np.array([0.09/2.e7, 0.04/3.e7])
        area = 2.e-6
        direct_ids = np.array([
            2,
            3,
            2,
            3,
        ], dtype=np.int32)
        reversed_ids = np.array([
            2,
            3,
            3,
            2,
        ], dtype=np.int32)
        auto_ids = np.array([
            2,
            2,
            2,
            2,
        ], dtype=np.int32)
        # The coefficients count independent shear components and catalog
        # pairings: xi± has two components, gamma_t one, and w no shear.
        direct_coefficients = (
            2,
            2,
            1,
            1,
        )
        reversed_coefficients = (
            2,
            2,
            0,
            1,
        )
        auto_coefficients = (
            4,
            4,
            1,
            2,
        )
        for ids, coefficients in (
            (direct_ids, direct_coefficients),
            (reversed_ids, reversed_coefficients),
            (auto_ids, auto_coefficients),
        ):
            pair_noise = noise.copy()
            if ids[0] == ids[1]:
                pair_noise[1] = pair_noise[0]
            for left in range(4):
                for right in range(4):
                    # An auto pair cannot have both a lens and a source ID.
                    # gamma_t is only defined with lens-first/source-second IDs.
                    if np.array_equal(ids, auto_ids) and (2 == left or 2 == right):
                        continue
                    actual = self.library.gaussian_noise_pair_cov(
                        left,
                        right,
                        ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                        pair_noise.ctypes.data_as(pointer),
                        area,
                    )
                    expected = 0.0
                    if left == right:
                        expected = coefficients[left]*np.prod(pair_noise)/area
                    coefficient = actual/np.prod(pair_noise)*area
                    expected_coefficient = expected/np.prod(pair_noise)*area
                    self.assertAlmostEqual(coefficient, expected_coefficient)

    def test_noise_dominated_signal_survives(self):
        """Compare with arbitrary precision when subtracting NN would erase signal."""
        import mpmath as mp

        for signal_value in (
            0.0,
            1.e-30,
            1.e-15,
            1.e-7,
        ):
            signal = np.full((
                1,
                1,
                5,
            ), signal_value)
            noise = np.array([1.e-4])
            actual = self.wick(
                signal=signal,
                noise=noise,
                left=(0, 0),
                right=(0, 0),
                ell_min=0,
                include_nn=False,
            )
            with mp.workdps(70):
                total = mp.mpf(signal_value) + mp.mpf(noise[0])
                moment = 2*(total**2 - mp.mpf(noise[0])**2)
                expected = []
                for ell in range(5):
                    expected.append(float(moment/((2*ell+1)*mp.mpf(0.2))))
            np.testing.assert_allclose(
                actual,
                expected,
                rtol=5.e-15,
                atol=0.0,
            )

    def test_spherical_white_noise_completeness(self):
        """A resolved integer-ell sum approaches the analytic clustering noise."""
        # Broad rings converge quickly enough to test the all-ell identity.
        # Small production bins require many more ell modes: their noise
        # should therefore use the analytic term, not this truncated sum.
        edges = np.array([
            0.2,
            0.35,
            0.6,
        ])
        kernels = self.reference.spherical_annulus_kernel(edges_rad=edges, ell_max=40000)
        ell = np.arange(kernels.shape[1])
        harmonic = 2.0/((2.0*ell+1)*0.2)
        projected = self.project(
            left=kernels,
            right=kernels,
            harmonic=harmonic,
        )
        expected_diagonal = []
        for lower, upper in zip(edges[:-1], edges[1:]):
            area = self.library.annulus_pair_area_cov(
                4*np.pi*0.2,
                lower,
                upper,
            )
            expected_diagonal.append(2.0/area)
        # A finite cutoff misses positive tail power. This check is a
        # completeness/convention test at 0.03%, not an ell-default choice.
        np.testing.assert_allclose(
            np.diag(projected),
            expected_diagonal,
            rtol=3.e-4,
        )
        scale = np.sqrt(np.outer(expected_diagonal, expected_diagonal))
        self.assertLess(abs(projected[0, 1])/scale[0, 1], 3.e-4)

    def test_annulus_area_units_and_narrow_bins(self):
        """Check solid-angle geometry against high precision, including tiny annuli."""
        import mpmath as mp

        with mp.workdps(60):
            for lower, upper in (
                (0.0, np.pi),
                (1.e-8, 1.000001e-8),
                (0.01, 0.02),
            ):
                actual = self.library.annulus_pair_area_cov(
                    0.7,
                    lower,
                    upper,
                )
                expected = 0.7*2*mp.pi*(mp.cos(lower)-mp.cos(upper))
                self.assertLess(abs(actual/float(expected)-1), 1.e-14)
        degree_to_rad = np.pi/180
        area_sr = 1200*degree_to_rad**2
        lower_rad = 2.5*degree_to_rad/60
        upper_rad = 3.0*degree_to_rad/60
        pair_area = self.library.annulus_pair_area_cov(
            area_sr,
            lower_rad,
            upper_rad,
        )
        density_per_arcmin2 = 3.7
        density_per_sr = density_per_arcmin2/(degree_to_rad/60)**2
        ordered_pairs_sr = density_per_sr**2*pair_area
        annulus_arcmin2 = pair_area/area_sr/(degree_to_rad/60)**2
        ordered_pairs_arcmin = density_per_arcmin2**2*(1200*60**2)*annulus_arcmin2
        self.assertLess(abs(ordered_pairs_sr/ordered_pairs_arcmin-1), 1.e-12)


# Check complete connected projections with supplied signed radial tables.
#
# The connected (non-Gaussian) covariance between two observable rows is a
# sum over radial integration nodes,
#
#     C[left, right] = sum_n window[o_left, n] window[o_right, n]
#                      projected[p_left*nbin + b_left, p_right*nbin + b_right, n]
#                      measure[n],
#
# where o is the observable a row belongs to, p its probe, b its bin,
# window the row's radial weight, projected the projected trispectrum of
# the two (probe, bin) pairs, and measure the quadrature weight. The block
# reference calls the weighted-sum primitive covariance_project once per
# angular block. A separate NumPy contraction checks the equation itself.
# No cosmology initialization is needed: random but fixed inputs isolate
# catalog/bin mapping, sum order, symmetry and thread scheduling from halo
# modeling.

def connected_inputs(
    nbin,  # number of bins per probe
    nnode,  # number of radial integration nodes
    one_probe=False,  # True selects only the first observable
):
    """Return mixed probe groups and signed windows/trispectrum samples.

    The three nontrivial group lengths are 1, 3 and 5, exercising incomplete
    four-row SIMD tiles (SIMD = vector instructions that process four
    rows at once). Probe order is intentionally different from matrix
    row order. With one_probe, three groups are empty. All dimensions are
    small so the independent per-entry check is inexpensive.

    Arguments:
      nbin      = bins per probe.
      nnode     = radial nodes.
      one_probe = True keeps only the first observable.

    Returns:
      (probes [n_obs] int32, window [n_obs, nnode], projected
      [4 nbin, 4 nbin, nnode], symmetric in its first two axes,
      measure [nnode]).
    """
    # probes[o] = the probe (0-3) of observable row o; the seed 721 only
    # fixes the random draws
    probes = np.array([
        3,
        0,
        2,
        1,
        0,
        0,
        2,
        2,
        2,
        2,
    ], dtype=np.int32)
    if one_probe:
        probes = probes[:1].copy()
    rng = np.random.default_rng(seed=721)
    window = rng.normal(size=(len(probes), nnode))
    projected = rng.normal(size=(
        4*nbin,
        4*nbin,
        nnode,
    ))
    # adding the transpose of the first two axes makes the table
    # symmetric, like a covariance
    projected = projected+projected.transpose(
        1,
        0,
        2,
    )
    measure = np.linspace(
        0.3,
        1.1,
        nnode,
    )
    return (
        probes,
        window,
        projected,
        measure,
    )


def connected_block_reference(
    interface,  # compiled DES Y3 × Planck interface
    probes,  # probe index for each observable row
    window,  # radial window for each observable row
    projected,  # trispectrum samples indexed by two probe-bin pairs and node
    measure,  # integration weight at each radial node
):
    """Assemble the matrix block by block with the covariance_project primitive.

    One call per (probe, bin) block pair, with the primitive's upper
    triangle convention for diagonal blocks. This keeps the C primitive's
    tested fused sums, allowing a bitwise scheduling comparison. It does
    not use the complete-matrix function covariance_project_connected.

    Arguments:
      interface = the compiled module cosmolike_desy1xplanck_interface.
      probes, window, projected, measure = as connected_inputs returns.

    Returns:
      the symmetric matrix [n_obs nbin, n_obs nbin].
    """
    nbin = projected.shape[0]//4
    result = np.empty((len(probes)*nbin, len(probes)*nbin))
    # groups[p] = the observable rows of probe p (np.flatnonzero lists
    # the positions where the condition is true)
    groups = []
    for probe in range(4):
        groups.append(np.flatnonzero(probes == probe))
    for left_probe in range(4):
        left_rows = groups[left_probe]
        if 0 == len(left_rows):
            continue
        for right_probe in range(left_probe, 4):
            right_rows = groups[right_probe]
            if 0 == len(right_rows):
                continue
            for first in range(nbin):
                start = first if left_probe == right_probe else 0
                for second in range(start, nbin):
                    weight = measure*projected[
                        left_probe*nbin+first, right_probe*nbin+second
                    ]
                    block = interface.covariance_project(
                        left=window[left_rows].copy(),
                        right=window[right_rows].copy(),
                        weight=weight,
                    )
                    # a diagonal block is symmetric: rebuild it from its
                    # upper triangle (np.triu with k=1 excludes the
                    # diagonal, so it is not counted twice)
                    if left_probe == right_probe and first == second:
                        block = np.triu(block)+np.triu(block, k=1).T
                    i = left_rows*nbin+first
                    j = right_rows*nbin+second
                    # np.ix_(i, j) selects the submatrix with rows i and
                    # columns j; the transposed block fills the mirror
                    result[np.ix_(i, j)] = block
                    result[np.ix_(j, i)] = block.T
    return result


# pytest runs the test once for every combination of these values
# (2 x 2 x 3 = 12 runs); 1, 7 and 8 nodes cover the scalar path, an
# incomplete SIMD tile and a complete one
@pytest.mark.parametrize("one_probe", [False, True])
@pytest.mark.parametrize("nbin", [1, 3])
@pytest.mark.parametrize("nnode", [
    1,
    7,
    8,
])
def test_connected_blocks_and_threads(
    one_probe,  # True selects only the first observable
    nbin,  # number of bins per probe
    nnode,  # number of radial integration nodes
):
    """Whole matrices equal the block-by-block sums bit for bit, at any thread count."""
    import cosmolike_desy1xplanck_interface as ci
    from cosmolike_notebook_utils.covariance.survey import project_connected

    (
        probes,
        window,
        projected,
        measure,
    ) = connected_inputs(
        nbin=nbin,
        nnode=nnode,
        one_probe=one_probe,
    )
    ci.set_omp_threads(n=1)
    expected = connected_block_reference(
        interface=ci,
        probes=probes,
        window=window,
        projected=projected,
        measure=measure,
    )

    # Evaluate the covariance equation independently with NumPy sums.
    # Their rounding need not equal the C fused sums, so use a tight
    # absolute scale based on this entire supplied matrix.
    direct = np.empty_like(expected)
    for left in range(len(probes)*nbin):
        # divmod returns (quotient, remainder): row = observable*nbin + bin
        observable_left, bin_left = divmod(left, nbin)
        first = probes[observable_left]*nbin+bin_left
        for right in range(len(probes)*nbin):
            observable_right, bin_right = divmod(right, nbin)
            second = probes[observable_right]*nbin+bin_right
            integrand = window[observable_left]*window[observable_right]
            integrand *= projected[first, second]*measure
            direct[left, right] = np.sum(integrand)
    np.testing.assert_allclose(
        actual=expected,
        desired=direct,
        rtol=1.e-14,
        atol=1.e-14*np.max(np.abs(direct)),
    )

    # the rows table of project_connected: column 0 = probe (the bin
    # columns stay 0 here)
    rows = np.zeros((len(probes), 3), dtype=np.int32)
    rows[:, 0] = probes
    # .view(np.uint64) reinterprets each double's 64 bits as an
    # integer, so the comparison below demands identical bit patterns
    for threads in (
        1,
        2,
        4,
        8,
    ):
        ci.set_omp_threads(n=threads)
        actual = project_connected(
            interface=ci,
            rows=rows,
            pair_window=window,
            projected=projected,
            measure=measure,
        )
        np.testing.assert_array_equal(
            x=actual.view(np.uint64),
            y=expected.view(np.uint64),
        )
        np.testing.assert_array_equal(x=actual, y=actual.T)
        # CARMA (the library converting the C++ Armadillo matrices to
        # numpy) hands back an array whose memory is held by a Python
        # capsule object. NumPy's OWNDATA flag need not be set;
        # independence from the inputs is the contract.
        assert not np.shares_memory(actual, window)
        assert not np.shares_memory(actual, projected)

    # Later calls cannot change an already returned owned matrix.
    changed = ci.covariance_project_connected(
        probes=probes,
        pair_window=window,
        projected=projected*2,
        measure=measure,
    )
    assert not np.array_equal(changed, actual)
    np.testing.assert_array_equal(x=actual, y=expected)


def test_connected_rejects_invalid_inputs():
    """Array shapes and invalid values fail before parallel pointer access."""
    import cosmolike_desy1xplanck_interface as ci
    from cosmolike_notebook_utils.covariance.survey import project_connected

    (
        probes,
        window,
        projected,
        measure,
    ) = connected_inputs(nbin=3, nnode=7)
    valid = {
        "probes": probes,
        "pair_window": window,
        "projected": projected,
        "measure": measure,
    }
    invalid = [
        ("probes", np.full(
            len(probes),
            4,
            dtype=np.int32,
        )),
        ("pair_window", window[:, :-1].copy()),
        ("projected", projected[:-1].copy()),
        ("measure", np.full(7, np.nan)),
    ]
    for name, value in invalid:
        arguments = dict(valid)
        arguments[name] = value
        def attempt():
            ci.covariance_project_connected(**arguments)
        assert_aborts(attempt)

    # The high-level helper must not truncate fractional or overflowing
    # probe IDs while converting an integer array to the C int32 type.
    for dtype, value in ((float, 0.5), (np.int64, 2**32)):
        rows = np.zeros((len(probes), 3), dtype=dtype)
        rows[:, 0] = value
        def attempt():
            project_connected(
                interface=ci,
                rows=rows,
                pair_window=window,
                projected=projected,
                measure=measure,
            )
        assert_aborts(attempt)


if "__main__" == __name__:
    unittest.main()
