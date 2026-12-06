"""DES Y3 × Planck binding for the matched-cap clustering-engine study."""

from shared_test_units.nonlimber_bias import BiasStudy


study = BiasStudy(
    likelihood="desy1xplanck.combo_6x2pt",
    survey_name="DES Y3 × Planck PR4",
    linear_names=tuple(f"DES_B1_{i}" for i in range(1, 5)),
    bias_names=tuple(f"DES_B2_{i}" for i in range(1, 5)),
    dimension=35,
    amplitude=2.1,
    cap=150,
    radial=1,
    fisher_integration=4,
    fisher_camb={"AccuracyBoost": 2.0, "k_per_logint": 50},
    sizes_getter="compute_data_vector_3x2pt_real_sizes",
    benchmark_subdir="6x2pt",
    bias_model=(0, 0, 0, 1, 0),
)


def main(u, ci, argv):
    """Run the shared free-quadratic-bias projection comparison."""
    study.main(u=u, ci=ci, argv=argv)
