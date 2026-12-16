"""Numerical and matrix checks shared by the survey covariance runners."""

from pathlib import Path
import sys

CORE = Path(__file__).resolve().parents[4] / "external_modules/code/cosmolike_core"
sys.path.insert(0, str(CORE))

from shared_test_units.covariance_checks import (
    test_combined_change_cannot_hide_behind_small_steps,
    test_corrupt_covariance,
    test_default_meets_full_screen,
    test_indefinite_even_with_positive_diagonal,
    test_mask_before_solve_and_marginalize,
    test_no_qualifying_setting,
    test_one_flat_direction_does_not_certify_the_other,
)


def test_camb_source_matches_covariance_yaml():
    """Load CAMB as the covariance fixtures do, before Cobaya sets the path."""
    import camb
    from cobaya.yaml import yaml_load_file

    project = Path(__file__).resolve().parents[2]
    info = yaml_load_file(str(project / "EXAMPLE_EVALUATE_COVARIANCE.yaml"))
    source = project.parents[1] / info["theory"]["camb"]["path"]
    assert Path(camb.__file__).resolve().parent == (source / "camb").resolve()


def test_survey_profiles_match_the_covariance_run(tmp_path):
    """Resolve all five optical profiles with production settings, without CAMB."""
    from accuracy_profiles import profiles
    from test_command_line import input_info, load_run_configuration, survey, write_input
    from shared_test_units.covariance_profiles import controls, resolve

    settings, _ = load_run_configuration(
        filename=write_input(tmp_path=tmp_path, info=input_info()),
        survey=survey,
    )
    cases = profiles()
    assert tuple(cases) == ("mcmc", "midpoint", "postprocessing", "halo_128", "halo_256")
    for label, nodes in (("mcmc", 128), ("midpoint", 256),
                         ("postprocessing", 512)):
        trial = resolve(original=settings, profile=cases[label])
        actual = (
            trial["limber_nquad"],
            trial["ell_max"],
            trial["nonlimber_lmax"],
            trial["nonlimber_nchi"],
            trial["cosmology"]["kmax"],
        )
        assert (nodes, 75000, 149, 4097, 10) == actual
        assert 96 == trial["halo_mass_nquad"] == trial["angle_nquad"]
        assert trial["cosmology"]["mnu"] == 0

    post = cases["postprocessing"]
    reference = controls(settings=resolve(original=settings, profile=post))
    assert reference["integration_accuracy_halo"] == 0
    for level, nodes in ((1, 128), (2, 256)):
        case = cases[f"halo_{nodes}"]
        assert case == dict(post, integration_accuracy_halo=level)
        trial = resolve(original=settings, profile=case)
        assert trial["limber_nquad"] == 512
        assert trial["angle_nquad"] == 96
        assert trial["tree_npanel"] == 20 + level
        assert trial["radial_nquad"] == trial["tree_nquad"] == nodes
        assert trial["halo_mass_nquad"] == nodes
        actual = controls(settings=trial)
        assert actual["accuracy_parameters"].pop("integration_accuracy_halo") == level
        for field in ("integration_accuracy_halo", "tree_npanel", "radial_nquad",
                      "tree_nquad", "halo_mass_nquad"):
            actual[field] = reference[field]
        assert actual == reference
