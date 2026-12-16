"""Check the independent Gaussian and halo quadrature controls on a small survey."""

import ctypes
import numpy as np
import pytest

from cosmolike_notebook_utils import covariance as cov
from cosmolike_notebook_utils.covariance.forecast_cluster import compute_forecast


def _settings(**levels):
    settings = cov.covariance_accuracy(
        ell_max=24,
        mask_ell_max=32,
        ng_ell_intervals=8,
        integration_accuracy=0,
        **levels,
    )
    settings.update({
        "mnu": 0.0,
        "a_edges": np.array([0.3, 0.65, 1.0-1.e-6]),
        "nwindow": 257,
        "lnm_edges": np.linspace(np.log(1.e6), np.log(1.e17), 5),
        "response_step": 0.005,
        "area_sr": 1.0,
        "mask_cl": cov.cap_mask(area_sr=1.0, ell_max=32),
        "band_first": np.array([2, 9], dtype=np.int32),
        "band_last": np.array([8, 24], dtype=np.int32),
        "gaussian": {"nonlimber": True, "ia": "none", "rsd": False},
    })
    settings["mask_cl"][2:] *= 0.7
    return settings


def test_resolved_levels_are_independent():
    baseline = cov.covariance_accuracy(integration_accuracy=1)
    assert "limber_nquad" not in baseline
    assert "integration_accuracy_limber" not in baseline["accuracy_parameters"]
    assert "integration_accuracy_halo" not in baseline["accuracy_parameters"]
    limber = cov.covariance_accuracy(
        integration_accuracy=1,
        integration_accuracy_limber=3,
    )
    assert 512 == limber["limber_nquad"]
    assert 128 == limber["radial_nquad"]
    assert 128 == limber["angle_nquad"]
    assert 128 == limber["halo_mass_nquad"]
    assert 512 != limber["radial_nquad"]
    assert 3 == limber["accuracy_parameters"]["integration_accuracy_limber"]
    halo = cov.covariance_accuracy(
        integration_accuracy=1,
        integration_accuracy_halo=2,
    )
    assert 128 == halo["limber_nquad"]
    assert 128 == halo["angle_nquad"]
    assert 256 == halo["radial_nquad"]
    assert 256 == halo["halo_mass_nquad"]
    assert 256 == halo["tree_nquad"]
    assert 22 == halo["tree_npanel"]
    assert 2 == halo["accuracy_parameters"]["integration_accuracy_halo"]
    both = cov.covariance_accuracy(
        integration_accuracy=0,
        integration_accuracy_limber=1,
        integration_accuracy_halo=2,
    )
    assert 128 == both["limber_nquad"]
    assert 256 == both["radial_nquad"]
    assert 96 == both["angle_nquad"]
    for key in ("integration_accuracy_limber", "integration_accuracy_halo"):
        for value in (-1, 8, 1.0, True, None):
            with pytest.raises(ValueError, match=key):
                cov.covariance_accuracy(**{key: value})


def test_cluster_rejects_explicit_levels_before_using_interface():
    for key in ("integration_accuracy_limber", "integration_accuracy_halo"):
        settings = {key: 0}
        with pytest.raises(ValueError, match=key):
            compute_forecast(interface=None, settings=settings)


@pytest.fixture
def native_threads():
    """Restore the caller's OpenMP team after the one- and two-thread checks."""
    import cosmolike_desy1xplanck_interface as ci

    runtime = ctypes.CDLL(ci.__file__)
    original = runtime.omp_get_max_threads()
    try:
        yield ci
    finally:
        ci.set_omp_threads(original)


def test_gaussian_and_halo_changes_stay_in_their_components(tmp_path, native_threads):
    """Refine each sector alone and together, including the non-Limber splice."""
    import survey_inputs as setup

    ci = native_threads
    setup.create_inputs(directory=tmp_path)
    setup.initialize(ci=ci, directory=tmp_path)
    ci.set_omp_threads(2)
    ci.set_nuisance_bias(
        B1=[1.4, 1.8],
        B2=[0.0, 0.0],
        B_MAG=[0.0, 0.0],
        B3nl=[0.0, 0.0],
        BK=[0.0, 0.0],
    )
    rows = np.array([[0, 2, 2], [2, 0, 2], [3, 0, 0]], dtype=np.int32)
    noise = cov.noise_powers(
        lens_density=[3.0, 4.0],
        source_density=[5.0, 6.0],
        sigma_component=[0.26, 0.29],
    )
    baseline = cov.fourier_covariance(
        interface=ci,
        settings=_settings(),
        rows=rows,
        noise=noise,
    )
    limber = cov.fourier_covariance(
        interface=ci,
        settings=_settings(integration_accuracy_limber=1),
        rows=rows,
        noise=noise,
    )
    halo = cov.fourier_covariance(
        interface=ci,
        settings=_settings(integration_accuracy_halo=1),
        rows=rows,
        noise=noise,
    )
    combined = cov.fourier_covariance(
        interface=ci,
        settings=_settings(
            integration_accuracy_limber=1,
            integration_accuracy_halo=1,
        ),
        rows=rows,
        noise=noise,
    )
    for key in ("ssc", "cng", "ssc_normalization_signal", "geometry"):
        np.testing.assert_array_equal(limber[key], baseline[key])
    for key in ("gaussian", "signal"):
        np.testing.assert_array_equal(halo[key], baseline[key])
        np.testing.assert_array_equal(combined[key], limber[key])
    for key in ("ssc", "cng", "ssc_normalization_signal", "geometry"):
        np.testing.assert_array_equal(combined[key], halo[key])
    for result in (baseline, limber, halo, combined):
        np.linalg.cholesky(result["total"])
    assert np.any(limber["signal"] != baseline["signal"])
    assert np.any(halo["ssc"] != baseline["ssc"])
    assert np.any(halo["cng"] != baseline["cng"])

    # Exercise the survey's halo ladder at the fixed Postprocessing Limber order.
    for level in (0, 1, 2):
        trial = cov.fourier_covariance(
            interface=ci,
            settings=_settings(
                integration_accuracy_limber=3,
                integration_accuracy_halo=level,
            ),
            rows=rows,
            noise=noise,
        )
        np.linalg.cholesky(trial["total"])
        if level == 0:
            gaussian = trial["gaussian"].copy()
        np.testing.assert_array_equal(trial["gaussian"], gaussian)
        for key in ("ssc", "cng"):
            if level == 0:
                np.testing.assert_array_equal(trial[key], baseline[key])
            elif level == 1:
                np.testing.assert_array_equal(trial[key], halo[key])
            else:
                assert np.any(trial[key] != halo[key])

    ci.set_omp_threads(1)
    single_thread = cov.fourier_covariance(
        interface=ci,
        settings=_settings(integration_accuracy_limber=1),
        rows=rows,
        noise=noise,
    )
    for key in ("gaussian", "ssc", "cng", "signal"):
        np.testing.assert_array_equal(single_thread[key], limber[key])

    # The first band contains only low multipoles, including the matched
    # exact-minus-Limber correction for every field pair.
    settings = _settings(integration_accuracy_limber=1)
    low = ci.covariance_spectra(
        ell=np.arange(2., 9.),
        a_edges=np.ascontiguousarray(settings["a_edges"]),
        nquad=settings["limber_nquad"],
        nwindow=settings["nwindow"],
        include_ia=False,
        include_rsd=False,
        linear=False,
        nonlimber_lmax=8,
        nonlimber_nchi=settings["nonlimber_nchi"],
    )
    multipoles = np.arange(2., 9.)
    weights = 2*multipoles+1
    weights /= np.sum(weights)
    expected = np.sum(low["spectra"][:, 0, 0]*weights)
    np.testing.assert_allclose(limber["signal"][2, 0], expected, rtol=2.e-13)


def test_limber_spectra_against_data_vector(tmp_path, native_threads):
    """Compare all three projection types with the data-vector integrals.

    Both integrators use the same input power, zero IA and linear galaxy
    bias. The data vector includes redshift-space distortions only in gg.
    Compare that pair with a separate complete RSD calculation. Never
    combine entries of the two matrices to construct a covariance.
    """
    import survey_inputs as setup

    ci = native_threads
    setup.create_inputs(directory=tmp_path)
    survey = setup.initialize(ci=ci, directory=tmp_path)
    edges = setup.panel_edges(configuration=survey)
    ci.init_accuracy_boost(accuracy_boost=2, integration_accuracy=2)
    zero = [0.0, 0.0]
    ci.set_nuisance_ia(A1=zero, A2=zero, B_TA=zero)
    ci.set_nuisance_bias(
        B1=[1.4, 1.8],
        B2=zero,
        B_MAG=zero,
        B3nl=zero,
        BK=zero,
    )
    ell = np.array([10., 50., 200., 1000., 5000.])
    snapshots = {}
    for rsd in (False, True):
        snapshot = ci.covariance_spectra(
            ell=ell,
            a_edges=edges,
            nquad=256,
            nwindow=16385,
            include_ia=False,
            include_rsd=rsd,
            linear=False,
        )
        snapshots[rsd] = snapshot["spectra"]
    library = ctypes.CDLL(ci.__file__)
    # Covariance fields 0,1 are lenses and 2,3 are sources. Native source
    # indices start at zero. The last shear argument selects the E mode.
    cases = (
        ("gg", True, (0, 0), 0, 0),
        ("gs", False, (0, 1), 0, 3),
        ("ss", False, (0, 1, 1), 2, 3),
    )
    for probe, rsd, bins, first, second in cases:
        spectrum = getattr(library, f"C_{probe}_tomo_limber_nointerp")
        spectrum.argtypes = [ctypes.c_double] + [ctypes.c_int] * len(bins)
        spectrum.restype = ctypes.c_double
        reference = np.array([spectrum(value, *bins) for value in ell])
        signal = snapshots[rsd]
        # A signed cross-spectrum can vanish. Use the same per-pair
        # scale and projection tolerance as the independent TATT check.
        scale = np.max(np.abs(reference))
        assert 0 < scale
        error = np.max(np.abs(signal[:, first, second] - reference)) / scale
        assert error < 5.e-4, (probe, error)
