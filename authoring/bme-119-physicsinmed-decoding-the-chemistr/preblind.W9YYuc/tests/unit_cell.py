# LGPL-3.0-only. Adapted 2026-12-30 for the water cell subset.
from __future__ import annotations
import typing as tp
import numpy as np
from numpy.typing import NDArray

def chunk_dose_rate(beam: ParticleBeam, start: float, stop: float) -> float:
    """
    Dose rate [Gy/s] of the beam inside the chunk [start, stop], read at
    its middle. The chunks are cut at the beam transitions, so the dose
    rate is constant over a chunk. An unbounded chunk is read at its start.
    """
    time_in_chunk = 0.5 * (start + stop) if np.isfinite(stop) else start
    return float(beam.at(time_in_chunk).dose_rate())


def _make_chunks(
    boundaries: tp.Sequence[float] | NDArray[np.float64],
    beam_on: tp.Sequence[bool] | NDArray[np.bool_],
    max_steps: tp.Sequence[tp.Optional[float]],
    beam: tp.Optional[ParticleBeam] = None,
    n_points: tp.Optional[tp.Sequence[tp.Optional[int]]] = None,
) -> tp.List[SimChunk]:
    """
    Build consecutive chunks: chunk i spans [boundaries[i],
    boundaries[i+1]], with beam state beam_on[i] and max step size
    max_steps[i] (len(boundaries) == len(beam_on) + 1 == len(max_steps) + 1).
    With a beam, every chunk holds the (constant) dose rate of the beam
    inside it (see chunk_dose_rate). n_points[i], if given, is the number
    of points stored for chunk i (point thinning, None: every solver step).
    """
    points = list(n_points) if n_points is not None else [None] * len(beam_on)
    return [
        SimChunk(
            start=start,
            stop=stop,
            max_step_size=max_step,
            beam_on=on,
            dose_rate=(
                chunk_dose_rate(beam, start, stop) if beam is not None else None
            ),
            n_points=n,
        )
        for start, stop, on, max_step, n in zip(
            boundaries[:-1], boundaries[1:], beam_on, max_steps, points, strict=True
        )
    ]


class SimChunk(tp.NamedTuple):
    """
    Convenient (immutable) container defining a chunk/ step of
    ODE integration.

    Attributes:
        start: float
            Start time, in seconds
        stop: float
            Stop time, in seconds
        max_step_size: float, optional
            Max step size allowed over this integration step (None ->
            inf)
        beam_on: bool
            Whether the beam is on for this span.
        dose_rate: float, optional
            Dose rate [Gy/s] of the beam inside the chunk, held constant
            by the solver (None -> the beam is read at every time)
        n_points: int, optional
            Number of points stored for the chunk, log-spaced (point
            thinning, see thinned_times); None -> every solver step
    """

    start: float
    stop: float
    max_step_size: float | None
    beam_on: bool
    dose_rate: float | None = None
    n_points: int | None = None


class UnitCell:
    def reconstruct(self, record):
        """Return one dose per pulse in Gy."""
        raise NotImplementedError
