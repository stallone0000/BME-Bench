"""Synthetic compliant fixture. Load response is shared only within a panel."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Fixture:
    name: str
    onset: float
    unload: float
    rebound: float
    twist: float
    shear: float


REGIME_SPECS = [
    Fixture("early_yield", .47, .74, .48, .32, 6.4),
    Fixture("late_drag", .65, .92, .22, .36, 6.0),
    Fixture("elastic_recoil", .54, .81, 1.26, .31, 6.8),
    Fixture("shear_retention", .56, .85, .35, .23, 8.2),
]


def panel(rng, fixture, u, nominal):
    # Random mounting of the strain bridge and three preload components.
    stress = rng.uniform(-1, 1, (25, 3))
    mounting = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    response = stress @ mounting * rng.uniform(.78, 1.2, 3)
    t = np.linspace(-1, 1, 21)[None, :, None]
    probe = (rng.normal(size=(25, 1, 3)) + t*rng.normal(0, .23, (25, 1, 3))
             + (abs(t) < .35)*response[:, None] + rng.normal(0, .034, (25, 21, 3)))
    spike = rng.random(probe.shape) < .045
    probe += spike*rng.normal(0, 1.3, probe.shape)

    # Coupled bending/torsion response and a second, differently oriented
    # relaxation after release. Unknown preload polarity in the jig axes.
    x, y, z = stress.T
    elastic = np.column_stack([x+.86*y*z, y+.78*x*z, z+.92*x*y])
    release = np.column_stack([y*y-z*z, x*x-y*y, z*z-x*x])
    elastic += rng.normal(0, .031, elastic.shape)
    def transition(mid, width):
        center = mid + rng.uniform(-.036, .036) + rng.normal(0, .005, (25, 1))
        ramp = np.clip(.5 + (u-center)/width, 0, 1)
        return ramp*ramp*(3-2*ramp)
    engage = transition(fixture.onset, rng.uniform(.36, .46))
    relax = transition(fixture.unload, rng.uniform(.31, .39))
    mode = ((engage-fixture.rebound*relax)[..., None]*elastic[:, None, :]
            + .68*relax[..., None]*release[:, None, :])
    mode = mode @ np.linalg.qr(rng.normal(size=(3, 3)))[0]
    # Bound the strain excursions, including beyond the nominal working region.
    mode = np.clip(mode, -1.65, 1.65)
    desired = nominal + fixture.twist*mode[:, :, 0]
    progress = np.maximum.accumulate(desired - .08*u, axis=1) + .08*u
    shift = fixture.shear*mode[:, :, 1:]
    return probe.astype('f'), progress, shift
