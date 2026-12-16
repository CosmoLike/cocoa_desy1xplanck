"""Exercise the DES × Planck batch layout with a local command recorder."""

import json
import os
from pathlib import Path
import shutil
import sys

from shared_test_units.worker_process import run_worker


def test_survey_layout_on_resume(tmp_path):
    """Replay a five-thread interruption and verify both launch layouts."""
    root = tmp_path
    scripts = root / "projects/desy1xplanck/tests/data_vector"
    scripts.mkdir(parents=True)
    source = Path(__file__).resolve().parent
    for path in source.glob("run_*.sh"):
        shutil.copyfile(path, scripts / path.name)
    shutil.copyfile(source / "run_uofa.sbatch", scripts / "run_uofa.sbatch")
    flags = root / "installation_scripts"
    flags.mkdir()
    (flags / "flags_check.sh").touch()
    (flags / "flags_derived.sh").touch()
    (scripts.parent / "run_output.py").write_text("import sys\nsys.stdin.read()\n")
    (scripts / "apply_selected_settings.py").touch()
    binary = root / "bin"
    binary.mkdir()
    python = root / ".local/bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    for name, text in {
        "git": "echo revision",
        "uname": "echo Linux",
        "mpirun": 'echo "$OMP_NUM_THREADS $OMP_THREAD_LIMIT $COCOA_TEST_OMP_THREADS"',
    }.items():
        path = binary / name
        path.write_text("#!/bin/bash\n" + text + "\n")
        path.chmod(0o755)
    run = root / "resume"
    logs = run / "logs"
    logs.mkdir(parents=True)
    (run / "yamls").mkdir()
    records = run / "tests/data_vector/survey_accuracy"
    probes = (
        "shear",
        "2x2pt",
        "3x2pt",
        "6x2pt",
    )
    for probe in probes:
        for suffix in ("", "_tatt"):
            folder = records / (probe + suffix)
            folder.mkdir(parents=True)
            receipt = folder / "thread_checks.json"
            receipt.write_text(json.dumps([{"threads": 5}]))
    completed = (
        "fisher_summary_lcdm_6x2pt",
        "survey_draws",
        "projections_shear",
        "thread_checks_ordinary",
        "block_checks_ordinary",
        "paired_times_ordinary",
        "accuracy_shear",
    )
    progress = run / "progress.txt"
    with progress.open("w") as stream:
        for name in completed:
            stream.write(f"{name} 1\n")
        stream.write("accuracy_3x2pt 0\n")
    environment = dict(
        os.environ,
        PATH=str(binary) + os.pathsep + os.environ["PATH"],
        ROOTDIR=str(root),
        CONDA_PREFIX=str(root),
        SLURM_JOB_ID="test",
        SLURM_NTASKS="18",
        SLURM_CPUS_PER_TASK="5",
        SLURM_JOB_NUM_NODES="1",
        SLURM_SUBMIT_DIR=str(root),
        LAST_STAGE="9",
    )
    command = [
        "bash",
        str(scripts / "run_uofa.sbatch"),
        "--with-fisher",
        "--resume",
        str(run),
    ]
    run_worker(
        command,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    for name in completed[:3]:
        assert not (logs / f"{name}.log").exists()
    for name in (
        "worker_preflight",
        "projections_3x2pt",
        "fiducial_pytest",
        "fom_shear",
    ):
        text = (logs / f"{name}.log").read_text()
        assert "-n 18 " in text and "numa:pe=5" in text and "5 5 5" in text
    for name in (
        "survey_preflight",
        "thread_checks_ordinary",
        "block_checks_ordinary",
        "paired_times_ordinary",
        "accuracy_shear",
        "accuracy_3x2pt",
        "accuracy_6x2pt_tatt",
        "accuracy_w0wa_6x2pt",
        "nmodels",
        "w0wa_native_post",
        "paired_summary",
        "survey_costs",
    ):
        text = (logs / f"{name}.log").read_text()
        assert "-n 10 " in text and "ppr:5:package:pe=9" in text, name
        assert "9 9 9" in text, name
    for receipt in records.glob("*/thread_checks.json"):
        receipt.write_text(json.dumps([{"threads": 9}]))
    run_worker(
        command,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    for name in (
        "worker_preflight",
        "survey_preflight",
        "accuracy_shear",
    ):
        text = (logs / f"{name}.log").read_text()
        expected = 1 if name == "accuracy_shear" else 2
        assert text.count("Command:") == expected
