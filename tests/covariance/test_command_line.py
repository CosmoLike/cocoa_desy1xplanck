"""Check the production covariance driver and its command-line inputs.

These are reader/configuration checks: CAMB and covariance kernels do not
run. Tests keep malformed input from silently selecting a different model
or a random prior point on an HPC job. The reader is
load_run_configuration (cosmolike_notebook_utils/covariance/command_line.py),
the function compute_covariance.py calls first; each test edits the
shipped EXAMPLE_EVALUATE_COVARIANCE.yaml in memory, writes it into
tmp_path (a fresh temporary folder pytest creates for every test that
names it as an argument) and reads it back.

Run from Cocoa/:

  python -m pytest projects/desy1xplanck/tests/covariance/test_command_line.py
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]/"external_modules/code/cosmolike_core"))
from shared_test_units.covariance_suites.survey_and_cli import make_command_line_tests


from cobaya.yaml import yaml_dump, yaml_load_file

# projects/desy1xplanck/covariance/desy1xplanck_covariance.py supplies this survey
# configuration; the compiled interface is imported after shared_test_units.
project = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project/"covariance"))
import desy1xplanck_covariance as survey
from cosmolike_notebook_utils.covariance.command_line import load_run_configuration
import cosmolike_desy1xplanck_interface as ci


def input_info():
    """Read the actual project example without depending on the process cwd."""
    info = yaml_load_file(file_name=str(project/"EXAMPLE_EVALUATE_COVARIANCE.yaml"))
    info["theory"]["camb"]["path"] = str(project.parents[1]/"external_modules/code/CAMB")
    return info


def write_input(
    tmp_path,  # temporary directory supplied by pytest
    info,  # Cobaya configuration to write to evaluate.yaml
):
    """Write a test input using Cobaya's matching YAML serializer."""
    filename = tmp_path/"evaluate.yaml"
    filename.write_text(yaml_dump(info=info))
    return filename


def check_gaussian(gaussian):
    """Check the survey's Gaussian physics and source-bin expansion."""
    assert gaussian["A1"] == [0.6]*4


# Pytest discovers the returned tests at module scope.
(
    test_fixed_cosmology_and_independent_boosts,
    test_separate_covariance_integration_levels,
    test_evaluate_override_is_explicit,
    test_unsupported_physics_or_misspelled_options_fail,
    test_gaussian_choices_and_environment_threads,
    test_production_array_ownership_and_layout,
) = make_command_line_tests(
    input_info=input_info,
    write_input=write_input,
    load_run_configuration=load_run_configuration,
    survey=survey,
    interface=ci,
    expected_nonlimber_nchi=4097,
    gaussian_choice={"nonlimber": True, "ia": "TATT", "A1": 0.6, "A2": 0.2, "B_TA": 0.5},
    check_gaussian=check_gaussian,
    expected_space="real",
    expected_nonlimber_lmax=2000,
    joint=False,
)
