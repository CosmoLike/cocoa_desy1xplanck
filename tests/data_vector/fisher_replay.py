"""Record both DES × Planck 6x2pt evaluations when a Fisher replay fails.

``survey_fisher_planck.py`` imports ``make_replay_model`` for its 6x2pt probe.
It passes the resolved Fisher configuration, output directory, and MPI rank;
failed comparisons produce run-local NPZ archives for row-by-row inspection.
"""

from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np

# Load the shared rank affinity guard before Cobaya or the native interface
# can load OpenMP. This also matters when this module is imported directly.
CORE = Path(__file__).resolve().parents[4] / "external_modules/code/cosmolike_core"
sys.path.insert(0, str(CORE))
from shared_test_units.common import make_model
from shared_test_units.survey_points_and_blocks import CMB_BLOCKS
from cobaya.likelihoods.desy1xplanck.combo_6x2pt import combo_6x2pt
import cosmolike_desy1xplanck_interface as ci


class FisherReplay(combo_6x2pt):
    """Keep the scored vector private so Fisher still runs the independent getter."""

    def logp(self, **params):
        """Remember the point and its predecessor before Cobaya scores it.

        Arguments:
          params = likelihood inputs, including Cobaya's derived-output buffer.
        Returns:
          The ordinary scalar log likelihood. Only inputs enter the record.
        """
        self._previous = getattr(self, "_point", None)
        self._point = dict(params)
        self._point.pop("_derived", None)
        self._replay = None
        return super().logp(**params)

    def get_datavector(self, **params):
        """Evaluate the point again and keep the inputs for the comparison.

        Arguments:
          params = all inputs expanded by the Fisher driver.
        Returns:
          The usual full vector with masked entries set to zero.
        """
        vector = super().get_datavector(**params)
        self._replay = params
        return vector

    def compute_logp(self, datavector):
        """Capture the vector on the first call and record any replay failure.

        Arguments:
          datavector = full 6x2pt prediction in the native row order.
        Returns:
          The unchanged native log likelihood for the supplied vector.
        """
        score = super().compute_logp(datavector=datavector)
        if self._replay is None:
            self._scored_vector = np.array(datavector, copy=True)
            self._scored_logp = score
        elif not np.isclose(score, self._scored_logp, rtol=1.e-12, atol=1.e-8):
            self._record_difference(vector=datavector, score=score)
        # The shared Fisher check decides whether this point can be used.
        return score

    def _record_difference(
        self,
        vector,  # second evaluation at the same point
        score,  # log likelihood of the second vector
    ):
        """Save the two vectors together so their rows can be compared offline.

        Arguments:
          vector = full prediction from the second evaluation.
          score  = scalar log likelihood of that prediction.
        Side effects:
          Write a separate NPZ per discrepancy and print the affected blocks.
        """
        sizes = np.asarray(ci.compute_data_vector_3x2pt_real_sizes(), dtype=int)
        delta = np.abs(vector - self._scored_vector)
        changed = np.flatnonzero(delta)
        first = int(changed[0]) if changed.size else None
        blocks = []
        start = 0
        for name, size in zip(CMB_BLOCKS, sizes, strict=True):
            stop = start + size
            if np.any(delta[start:stop]):
                blocks.append(name)
            start = stop
        details = {
            "rank": self._rank,
            "previous": self._previous,
            "scored": self._point,
            "replay": self._replay,
            "scored_logp": float(self._scored_logp),
            "replay_logp": float(score),
            "blocks": list(CMB_BLOCKS),
            "sizes": sizes.tolist(),
        }
        # Returning to the fiducial can also fail. Preserve the first failure.
        with NamedTemporaryFile(
            dir=self._output,
            prefix=f"replay_rank{self._rank}_",
            suffix=".npz",
            delete=False,
        ) as stream:
            np.savez(
                stream,
                metadata=json.dumps(details, default=float),
                scored=self._scored_vector,
                replay=vector,
            )
        print(
            f"6x2pt rank {self._rank} logp {self._scored_logp:.17g} "
            f"replay {score:.17g} | changed blocks {blocks}, "
            f"{changed.size} rows, first index {first}, max |difference| "
            f"{delta.max():.6g} | {stream.name}",
            flush=True,
        )


def make_replay_model(
    info,  # resolved Fisher configuration
    output,  # run-local directory for a failed comparison
    rank,  # MPI rank responsible for this point
):
    """Build the ordinary 6x2pt model with diagnostics for this Fisher job.

    Arguments:
      info   = resolved Cobaya settings, left unchanged.
      output = directory for this forecast's mismatch archives.
      rank   = MPI rank, zero for a serial run.
    Returns:
      A live model owned by the caller.
    Raises:
      RuntimeError if Fisher would skip the independent prediction.
    """
    name = "desy1xplanck.combo_6x2pt"
    options = deepcopy(info)
    options["likelihood"][name]["external"] = FisherReplay
    model = make_model(options)
    likelihood = model.likelihood[name]
    if hasattr(likelihood, "last_datavector"):
        model.close()
        raise RuntimeError("6x2pt Fisher needs an independent data-vector replay")
    likelihood._output = output
    likelihood._rank = rank
    return model
