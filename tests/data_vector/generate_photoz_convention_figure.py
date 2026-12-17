"""Draw the photo-z convention figures into the project's chains/ folder.

The machinery and its documentation live in
cosmolike_core/shared_test_units/figures.py (photoz_convention_figures):
the frozen cosmic-shear fiducial is evaluated under the four runtime
photo-z settings and the fractional data-vector differences against
the default are plotted per tomographic pair. This script keeps the
survey data: the binning, the scale-cut mask of the frozen contract,
and the panel grid.

To run (from the Cocoa/ folder, cocoa environment active,
start_cocoa.sh sourced):

    python ./projects/desy1xplanck/tests/data_vector/generate_photoz_convention_figure.py
"""

import os

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process
# (4 threads, the count the frozen references were generated with)
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")

import sys

# The shared harness and frozen inputs live one folder above, in tests/.
# The figures go to the project's chains/ folder, which git does not
# track. Every path is resolved from this script, so it can be launched
# from any working directory.
FIGURES = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(FIGURES)
OUTPUT = os.path.join(
    os.path.dirname(TESTS),
    "chains",
    "generate_photoz_convention_figure",
)
sys.path.insert(0, TESTS)
import cocoa_test_utils as u

# shared_test_units.figures imports matplotlib, which the test shim must
# never pull in; the figure scripts import it directly instead (the
# shim import above already put the core folder on the module path)
from shared_test_units import figures as figs
import matplotlib

# Figure style of the whole notebook: the shared plotting functions never change
# rcParams, so these lines set every font, tick and grid default.
matplotlib.rcParams['mathtext.fontset'] = 'stix'
matplotlib.rcParams['font.family'] = 'STIXGeneral'
matplotlib.rcParams['mathtext.rm'] = 'Bitstream Vera Sans'
matplotlib.rcParams['mathtext.it'] = 'Bitstream Vera Sans:italic'
matplotlib.rcParams['mathtext.bf'] = 'Bitstream Vera Sans:bold'
matplotlib.rcParams['xtick.bottom'] = True
matplotlib.rcParams['xtick.top'] = False
matplotlib.rcParams['ytick.right'] = False
matplotlib.rcParams['axes.edgecolor'] = 'black'
matplotlib.rcParams['axes.linewidth'] = '1.0'
matplotlib.rcParams['axes.labelsize'] = 'medium'
matplotlib.rcParams['axes.grid'] = True
matplotlib.rcParams['grid.linewidth'] = '0.0'
matplotlib.rcParams['grid.alpha'] = '0.18'
matplotlib.rcParams['grid.color'] = 'lightgray'
matplotlib.rcParams['legend.labelspacing'] = 0.77
matplotlib.rcParams['savefig.bbox'] = 'tight'
matplotlib.rcParams['savefig.format'] = 'pdf'

if "__main__" == __name__:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=OUTPUT,
        help="folder for the two PNGs (default: chains/"
             "generate_photoz_convention_figure in the project)",
    )
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    figs.photoz_convention_figures(
        u,
        out_dir=args.output_dir,
        kind="real",
        # 4 source bins, 30 log-spaced angular bins between the two
        # theta [arcmin] values, the scale-cut mask of the frozen contract, and
        # the (rows, columns) panel grid the source pairs fill
        ntomo=4,
        nlen=30,
        x_min=0.25,
        x_max=250.0,
        mask_file=os.path.join(
            TESTS,
            "frozen",
            "data",
            "DESY3xPlanckR4_6x2pt_Maglim_baseline_archive.mask",
        ),
        grid=(2, 5),
        zmid_ylim=(-2.2, 0.6),
        interp_ylim=(-3.0, 15.0),
    )
