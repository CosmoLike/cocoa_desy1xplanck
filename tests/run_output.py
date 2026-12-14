"""Render one test step after tee saves the original log."""

from pathlib import Path
import sys

# The shared renderer uses the same paths and labels across projects.
core = Path(__file__).resolve().parents[3] / "external_modules/code/cosmolike_core"
sys.path.insert(0, str(core))
from shared_test_units.terminal_output import display_paths, highlight, show_step


if "__main__" == __name__:
    try:
        show_step(
            stage=sys.argv[1],
            name=sys.argv[2],
            ranks=int(sys.argv[3]),
            lines=sys.stdin,
        )
    except KeyboardInterrupt:
        raise SystemExit(130) from None
