"""DES x Planck inputs for the shared survey test drivers."""

# The six raw native slots include three Planck lensing combinations.
SIX_BLOCKS = ("ss", "gs", "gg", "gk", "ks", "kk")

SETTINGS = {
    "covariance": {
        "adapter": "desy1xplanck_covariance",
        "source": "EXAMPLE_EVALUATE_COVARIANCE.yaml",
        "joint": False,
        "matched_derivatives": False,
        "cluster_precision": False,
        "highest": (3, 2, 32, 3, 75),
    },
    "derivative_case": (4, "combo_3x2pt"),
    "bounded_proposal": True,
    "redshift_physical_covariance": True,
    "block_probe_overrides": {},
    "projection_gg_cap": "strict",
    "two_by_two_parent_sampler": None,
    "two_by_two_parent_examples": {},
    "fisher_reference_suffix": None,
    "baryon_prefix": "DES_BARYON_Q",
    "fisher_amplitude_benchmark": "6x2pt/benchmark.yaml",
    "fisher_keep_dark_energy": False,
    "fisher_remove_amplitude_cut": False,
    "bias_production": None,
    "bias_fourier_layout": False,
    "benchmarks": (
        ("benchmark.yaml", "w0wa_shear", "cosmic_shear"),
        ("6x2pt/benchmark.yaml", "w0wa_6x2pt", "combo_6x2pt"),
    ),
    "live_e5": (),
    "block_cases": {
        "cosmic_shear": (SIX_BLOCKS, ("ss",)),
        "combo_2x2pt": (SIX_BLOCKS, ("gs", "gg")),
        "combo_2x2pt_ss_sg": (SIX_BLOCKS, ("ss", "gs")),
        "combo_2x2pt_ss_sk": (SIX_BLOCKS, ("ss", "ks")),
        "combo_3x2pt": (SIX_BLOCKS, ("ss", "gs", "gg")),
        "combo_3x2pt_ks_gk_kk": (SIX_BLOCKS, ("gk", "ks", "kk")),
        "combo_3x2pt_ss_sk_sk": (SIX_BLOCKS, ("ss", "ks", "kk")),
        "combo_6x2pt": (SIX_BLOCKS, SIX_BLOCKS),
    },
}
