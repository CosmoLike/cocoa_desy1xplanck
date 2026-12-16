"""Check real-space and Fourier covariance assembly and comparison to likelihood data.

The survey assembly (cosmolike_notebook_utils/covariance/survey.py) lays
out the observable rows (probe, A, B) of the data vector, compresses the
angular operators onto a coarse multipole grid for the connected term,
and projects the connected covariance onto every pair of rows. These
checks test interpolation, angular/radial contraction and row coverage.
They do not establish numerical convergence of a physical survey forecast.
"""

import numpy as np
from cosmolike_notebook_utils.covariance.survey import (
    compress_operators,
    observable_rows,
    project_connected,
)
from cosmolike_notebook_utils import covariance as cov
import pytest
from cosmolike_notebook_utils.covariance.likelihood import (
    read_likelihood_covariance,
    select_likelihood_entries,
)


def test_observable_layout():
    """Retain the actual survey dimensions and only measured pair exclusions."""
    # DES Y3 (6 lens, 4 source bins): 10 xi+ + 10 xi- + 24 gamma_t + 6 w
    # = 50 rows; an 8 + 8 bin layout with three gamma_t pairs excluded:
    # 36 + 36 + (64 - 3) + 8 = 141 rows, 61 of them gamma_t (probe 2)
    des = observable_rows(nlens=6, nsource=4)
    roman = observable_rows(
        nlens=8,
        nsource=8,
        excluded_gammat=(
            (6, 0),
            (7, 0),
            (7, 1),
        ),
    )
    assert des.shape == (50, 3)
    assert roman.shape == (141, 3)
    assert 61 == np.sum(2 == roman[:, 0])


def test_compressed_transform():
    """Compare B T B^T with a dense explicitly interpolated signed spectrum.

    The connected trispectrum T is tabulated on a coarse multipole grid
    and interpolated linearly in ln(l + 1/2) to every integer l.
    compress_operators folds that interpolation, and the spin factor
    (l-1)(l+2)/(l+1/2)^2 (twice for xi+ and xi-, once for gamma_t, never
    for w), into the angular operators B, so that B T B^T equals the
    projection of the densely interpolated trispectrum.
    """
    # the seeds of this file only fix the random draws; 7 coarse nodes
    # log-spaced in l + 1/2, with the end nodes on the first and last l
    rng = np.random.default_rng(seed=729)
    ell = np.arange(2., 60.)
    coarse = np.exp(np.linspace(
        np.log(2.5),
        np.log(59.5),
        7,
    ))-0.5
    coarse[[0, -1]] = ell[[0, -1]]
    kernels = rng.normal(size=(
        4,
        3,
        len(ell),
    ))
    raw = rng.normal(size=(7, 7))
    trispectrum = raw+raw.T
    # hats[:, node] = the linear-interpolation "hat" function of one
    # coarse node evaluated at every l (1 at the node, 0 at the others)
    hats = np.empty((len(ell), len(coarse)))
    for node in range(len(coarse)):
        basis = np.zeros(len(coarse))
        basis[node] = 1.0
        hats[:, node] = np.interp(
            np.log(ell+0.5),
            np.log(coarse+0.5),
            basis,
        )
    dense = hats @ trispectrum @ hats.T
    spin = (ell-1)*(ell+2)/(ell+0.5)**2
    physical = kernels.copy()
    for probe, count in enumerate((
        2,
        2,
        1,
        0,
    )):
        physical[probe] *= spin**count
    physical = physical.reshape(12, -1)
    expected = physical @ dense @ physical.T
    compressed = compress_operators(
        operators=kernels,
        ell=ell,
        coarse_ell=coarse,
    ).reshape(12, -1)
    actual = compressed @ trispectrum @ compressed.T
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=3.e-12,
        atol=2.e-12,
    )


def test_complete_connected_projection():
    """All cross-lens and angular blocks agree with one NumPy tensor sum."""
    import cosmolike_desy1xplanck_interface as ci

    rng = np.random.default_rng(seed=829)
    rows = observable_rows(nlens=2, nsource=2)
    ntheta = 3
    nradial = 9
    pair = rng.uniform(size=(len(rows), nradial))
    raw = rng.normal(size=(
        4*ntheta,
        4*ntheta,
        nradial,
    ))
    projected = raw+raw.transpose(
        1,
        0,
        2,
    )
    measure = rng.uniform(size=nradial)
    expected = np.empty((len(rows)*ntheta, len(rows)*ntheta))
    # Expand one observable at a time, independently of the grouped C calls.
    for first, left in enumerate(rows):
        for second, right in enumerate(rows):
            for i in range(ntheta):
                for j in range(ntheta):
                    integrand = projected[left[0]*ntheta+i, right[0]*ntheta+j]
                    value = np.sum(pair[first]*pair[second]*measure*integrand)
                    expected[first*ntheta+i, second*ntheta+j] = value
    baseline = None
    for threads in (
        1,
        2,
        4,
        8,
    ):
        ci.set_omp_threads(threads)
        actual = project_connected(
            interface=ci,
            rows=rows,
            pair_window=pair,
            projected=projected,
            measure=measure,
        )
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1.e-12,
            atol=1.e-14,
        )
        np.testing.assert_array_equal(actual, actual.T)
        if baseline is None:
            baseline = actual
        # .view(np.uint64) compares the 64-bit patterns: every thread
        # count must give the same bits
        np.testing.assert_array_equal(actual.view(np.uint64), baseline.view(np.uint64))


# Check complete bandpower forecasts and the linearity of band averaging.
#
# The synthetic survey has overlapping lens bins and distinct source windows.
# Combining two adjacent measured bands is an independent check of the whole
# G/SSC/cNG projection: covariance must transform on both matrix axes.
# These small grids test assembly, not numerical accuracy for a survey.
# G = Gaussian, SSC = super-sample covariance, cNG = connected
# non-Gaussian; a bandpower is the (2l+1)-weighted average of C_l over an
# integer multipole band [band_first, band_last].

def test_band_rebinning_and_thread_determinism(tmp_path):
    """Every component obeys band rebinning and repeats at one/eight threads."""
    import cosmolike_desy1xplanck_interface as ci
    import survey_inputs as setup

    # tmp_path = a fresh temporary folder pytest creates for this test
    setup.create_inputs(directory=tmp_path)
    configuration = setup.initialize(ci=ci, directory=tmp_path)
    # the survey's magnification coefficients are set to zero here
    ci.set_nuisance_bias(
        B1=configuration["survey"]["bias"],
        B2=[0., 0.],
        B_MAG=[0., 0.],
        B3nl=[0., 0.],
        BK=[0., 0.],
    )
    # deliberately small numerical settings (few nodes, two bands
    # [10, 39] and [40, 120]): the test checks assembly, not convergence
    settings = {
        "mnu": 0.0,
        "ell_max": 120,
        "ng_ell": np.geomspace(
            2.5,
            120.5,
            16,
        )-0.5,
        "mask_ell_max": 128,
        "radial_nquad": 64,
        "angle_nquad": 64,
        "nwindow": 1025,
        "halo_mass_nquad": 64,
        "tree_nquad": 64,
        "tree_npanel": 16,
        "response_step": 0.005,
        "area_sr": 1.0,
        "a_edges": np.linspace(
            0.25,
            1.-1.e-6,
            3,
        ),
        "lnm_edges": np.linspace(
            np.log(1.e6),
            np.log(1.e17),
            5,
        ),
        "band_first": np.array([10, 40], dtype=np.int32),
        "band_last": np.array([39, 120], dtype=np.int32),
    }
    # observable rows (probe, A, B) with probe 0 xi+, 1 xi-, 2 gamma_t,
    # 3 w; Fourier space has one shear spectrum per pair, so the xi-
    # rows (probe 1) are dropped
    rows = cov.observable_rows(nlens=2, nsource=2)
    rows = np.ascontiguousarray(rows[1 != rows[:, 0]])
    noise = cov.noise_powers(
        lens_density=[3., 4.],
        source_density=[5., 6.],
        sigma_component=[0.26, 0.29],
    )
    baseline = None
    for threads in (1, 8):
        ci.set_omp_threads(threads)
        result = cov.fourier_covariance(
            interface=ci,
            settings=settings,
            rows=rows,
            noise=noise,
        )
        for name in (
            "gaussian",
            "ssc",
            "cng",
            "total",
        ):
            assert np.all(np.isfinite(result[name]))
            np.testing.assert_array_equal(result[name], result[name].T)
            # .view(np.uint64) compares the 64-bit patterns: the 8-thread
            # matrices must equal the 1-thread ones bit for bit
            if baseline is not None:
                np.testing.assert_array_equal(
                    result[name].view(np.uint64),
                    baseline[name].view(np.uint64),
                )
        baseline = result
    # Fourier means must average the C spectra directly with (2l+1)
    # weights; the conversion of the source leg that the real-space
    # kernels apply is not part of the Fourier mean.
    ell = np.arange(2., 121.)
    snapshot = ci.covariance_limber_spectra(
        ell=ell,
        a_edges=settings["a_edges"],
        nquad=settings["radial_nquad"],
        nwindow=settings["nwindow"],
        include_ia=False,
        include_rsd=False,
        linear=False,
    )
    for band, (first, last) in enumerate(
        zip(
            settings["band_first"],
            settings["band_last"],
        ),
    ):
        selected = (ell >= first) & (ell <= last)
        weights = 2*ell[selected]+1
        weights /= np.sum(weights)
        for row, (
            probe,
            a,
            b,
        ) in enumerate(rows):
            expected = np.sum(snapshot["spectra"][selected, a, b]*weights)
            np.testing.assert_allclose(
                result["signal"][row, band],
                expected,
                rtol=3.e-14,
                atol=0.,
            )
    assert 0 == result["pair_area_sr2"].size
    assert cov.covariance_modes(matrix=result["total"])["positive_definite"]

    # A band's normalization is its number of harmonic modes. Averaging
    # adjacent band estimates therefore uses these mode-count fractions,
    # not the geometric centers or equal weights for the two bands.
    # sum of (2l+1) from l = first to last = (last+1)^2 - first^2.
    # np.kron(identity, weights row) builds the matrix that averages the
    # two bands of every row: shape [n_rows, 2 n_rows]
    modes = (settings["band_last"]+1)**2-settings["band_first"]**2
    weights = modes/np.sum(modes)
    transform = np.kron(np.eye(len(rows)), weights[None, :])
    merged = dict(settings)
    merged["band_first"] = np.array([10], dtype=np.int32)
    merged["band_last"] = np.array([120], dtype=np.int32)
    combined = cov.fourier_covariance(
        interface=ci,
        settings=merged,
        rows=rows,
        noise=noise,
    )
    for name in (
        "gaussian",
        "ssc",
        "cng",
        "total",
    ):
        expected = transform @ result[name] @ transform.T
        np.testing.assert_allclose(
            combined[name],
            expected,
            rtol=3.e-12,
            atol=0.,
        )
    expected_signal = result["signal"] @ weights
    np.testing.assert_allclose(
        combined["signal"][:, 0],
        expected_signal,
        rtol=3.e-13,
        atol=0.,
    )


# Check file conventions and identical scale selection in notebook comparisons.
#
# The notebooks compare a computed covariance with the one a likelihood
# reads (the cov_file of its ".dataset" file). read_likelihood_covariance
# reads the supported file formats; select_likelihood_entries keeps the
# same unmasked rows (the mask_file) in every covariance component, so the
# comparison is made on identical entries.

# the four file formats: text rows (i, j, value); text rows (i, j,
# Gaussian part, non-Gaussian part), summed on reading; ten-column text
# rows with the two parts in columns 8 and 9; a packed .npy upper
# triangle. pytest runs the test once per format; tmp_path is a fresh
# temporary folder per run.
@pytest.mark.parametrize("format", [
    "three",
    "four",
    "ten",
    "packed",
])
def test_supplied_formats_and_cuts(
    tmp_path,  # temporary directory supplied by pytest
    format,  # covariance representation: packed, three, four or ten columns
):
    """All supported files preserve a negative cross and the same row cuts."""
    expected = np.array([
        [
            4.,
            -1.,
            0.5,
        ],
        [
            -1.,
            9.,
            0.2,
        ],
        [
            0.5,
            0.2,
            16.,
        ],
    ])
    # np.triu_indices(n=3) lists the (row, column) indices of the upper
    # triangle, diagonal included, row by row
    first, second = np.triu_indices(n=3)
    values = expected[first, second]
    filename = "cov.txt"
    if "packed" == format:
        filename = "cov.npy"
        np.save(file=tmp_path/filename, arr=values)
    else:
        if "three" == format:
            table = np.column_stack(tup=(
                first,
                second,
                values,
            ))
        elif "four" == format:
            table = np.column_stack(tup=(
                first,
                second,
                values*0.25,
                values*0.75,
            ))
        else:
            table = np.zeros(shape=(len(values), 10))
            table[:, 0] = first
            table[:, 1] = second
            table[:, 8] = values*0.25
            table[:, 9] = values*0.75
        np.savetxt(fname=tmp_path/filename, X=table)
    # selected.dataset takes its keys from base.dataset through getdist's
    # DEFAULT(...) include; the mask (index, 0/1) cuts row 2
    (tmp_path/"base.dataset").write_text(f"cov_file = {filename}\nmask_file = cut.mask\n")
    (tmp_path/"selected.dataset").write_text("DEFAULT(base.dataset)\n")
    np.savetxt(fname=tmp_path/"cut.mask", X=[
        [0, 1],
        [1, 1],
        [2, 0],
    ])

    supplied = read_likelihood_covariance(dataset=tmp_path/"selected.dataset")
    np.testing.assert_array_equal(supplied["total"], expected)
    forecast = {
        "total": expected*2,
        "gaussian": expected,
        "ssc": expected*0.75,
        "cng": expected*0.25,
    }
    selected = select_likelihood_entries(
        forecast=forecast,
        supplied=supplied,
        block_sizes=[2, 1],
        block_labels=["shear", "clustering"],
    )
    np.testing.assert_array_equal(selected["supplied"], expected[:2, :2])
    np.testing.assert_array_equal(selected["total"], expected[:2, :2]*2)
    np.testing.assert_array_equal(selected["indices"], [0, 1])
    assert selected["block_sizes"] == [2]
    assert selected["block_labels"] == ["shear"]
    assert forecast["total"].shape == (3, 3)
    np.testing.assert_array_equal(supplied["total"], expected)

    # A leading submatrix supports the galaxy/shear block in a joint CMB
    # file. It must preserve the original file size in the saved metadata.
    prefix = read_likelihood_covariance(dataset=tmp_path/"selected.dataset", size=2)
    assert 3 == prefix["file_size"]
    np.testing.assert_array_equal(prefix["total"], expected[:2, :2])


def test_defined_null_rows_require_a_physical_mask():
    """A selected Y null row is an error, never a diagonal regularization.

    A forecast can mark rows it cannot define (here row 2 is missing
    from valid_indices: a null row of the cluster-lensing Y statistic,
    which has no covariance). If the likelihood's mask keeps such a row,
    the selection must stop instead of inventing a variance for it.
    """
    forecast = {
        "total": np.eye(3),
        "gaussian": np.eye(3),
        "ssc": np.zeros(shape=(3, 3)),
        "cng": np.zeros(shape=(3, 3)),
        "valid_indices": np.array([0, 1]),
    }
    supplied = {"total": np.eye(3), "mask": np.array([
        True,
        False,
        True,
    ])}
    with pytest.raises(ValueError, match="Y null row"):
        select_likelihood_entries(
            forecast=forecast,
            supplied=supplied,
            block_sizes=[3],
            block_labels=["cluster lensing"],
        )


def test_bad_file_indices_fail_before_selection(tmp_path):
    """Fractional file indices cannot silently become integer row labels."""
    (tmp_path/"example.dataset").write_text("cov_file = cov.txt\nmask_file = cut.mask\n")
    np.savetxt(fname=tmp_path/"cut.mask", X=[[0, 1], [1, 1]])
    np.savetxt(fname=tmp_path/"cov.txt", X=[
        [
            0,
            0,
            1,
        ],
        [
            0.5,
            1,
            0.2,
        ],
        [
            1,
            1,
            2,
        ],
    ])
    with pytest.raises(ValueError, match="covariance indices"):
        read_likelihood_covariance(dataset=tmp_path/"example.dataset")
