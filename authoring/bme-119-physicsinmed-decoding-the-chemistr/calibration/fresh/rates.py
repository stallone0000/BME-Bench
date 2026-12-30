# LGPL-3.0-only. Adapted 2026-12-30 for the water cell subset.
from __future__ import annotations
import typing as tp
import numpy as np
from numpy.typing import NDArray
from dataclasses import dataclass, field, fields
from scipy.constants import elementary_charge, Avogadro

def pad_slots(mask: NDArray[np.bool_]) -> NDArray[np.intp]:
    """Padded index table of a (n_species, n_r) bool mask: row r holds the
    species of column r (in species order), the unused slots hold
    n_species (they point to an extra entry appended by the caller, the
    same trick as ``KMatrices.reactant_index``).

    Returns:
        NDArray[np.intp]: (n_r, max over r of the column count).
    """
    n_species, n_r = mask.shape
    counts = mask.sum(axis=0)
    width = int(counts.max()) if n_r else 0
    out = np.full((n_r, width), n_species, dtype=np.intp)
    for r in np.flatnonzero(counts):
        species = np.flatnonzero(mask[:, r])
        out[r, : species.size] = species
    return out


def _lock_arrays(container: tp.Any) -> None:
    """Make every numpy array field of a dataclass instance read-only."""
    for _field in fields(container):
        value = getattr(container, _field.name)
        if isinstance(value, np.ndarray):
            value.flags.writeable = False


@dataclass(frozen=True)
class StateLayout:
    """
    The one place converting between the solver state ([µmol/L],
    dynamical species only) and the full molar state ([mol/L], dynamical
    species followed by the constant species). Accepts 1-D (one state)
    and 2-D (one column per time point) inputs. Zero constant species is
    a valid layout.

    Attributes:
        cst_sp: (n_cst,) concentrations of the constant species [mol/L],
            ordered by species index.
    """

    cst_sp: NDArray[np.float64]

    def __post_init__(self) -> None:
        _lock_arrays(self)

    @property
    def n_cst(self) -> int:
        """Number of constant species."""
        return int(self.cst_sp.shape[0])

    def to_full_molar(self, y: NDArray[np.float64]) -> NDArray[np.float64]:
        """Solver state [µmol/L] -> full molar state [mol/L]."""
        y = np.asarray(y) * 1.0e-6  # µmol/L => mol/L
        if y.ndim == 1:  # one state (every derive call): no broadcast
            return np.concatenate((y, self.cst_sp))
        cst = np.broadcast_to(self.cst_sp[:, np.newaxis], (self.n_cst, *y.shape[1:]))
        return np.concatenate([y, cst], axis=0)

    def to_dynamic_micromolar(
        self,
        values: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Full molar state, or its time derivative, [mol/L(/s)] ->
        dynamical species only [µmol/L(/s)]."""
        n_dyn = values.shape[0] - self.n_cst
        return values[:n_dyn] * 1e6  # mol/L => µmol/L


@dataclass(frozen=True)
class KMatrices:
    """
    k-reactions: acid/base and equilibrium forward/backward reactions
    first, then the plain k-reactions. One column per reaction, column r
    being the reaction of global index r (0 <= r < n_reactions).

    Rate of reaction r (mass action law):
        k_values[r] * prod_s max(full_state[reactant_index[r, s]], 0)
    times the depletion switch c/(c + DEPLETION_LIMIT) of each of its
    negative products.

    Attributes:
        k_values: (n_kr,) rate constants at the temperature the matrices
            were built for.
        reactant_index: (n_kr, max_reactants) intp. Index, in the full
            state, of every reactant *molecule* (a reactant of
            stoichiometry n fills n slots). Unused slots hold n_species:
            they point to an extra 1.0 appended to the state by the rate
            law.
        stoichiometry: (n_species, n_kr) float64 stoichiometry matrix.
            Negative products count as consumed.
        negative_products: (n_species, n_kr) bool, True when the species
            is a negative product of the reaction (written '- species' on
            the product side). Such a reaction is slowed by the depletion
            switch as that species runs out.
        negative_index: (n_kr, max_negative_products) intp, derived from
            negative_products when the instance is built (``pad_slots``,
            unused slots hold n_species). Not a constructor argument.
    """

    k_values: NDArray[np.float64]
    reactant_index: NDArray[np.intp]
    stoichiometry: NDArray[np.float64]
    negative_products: NDArray[np.bool_]
    negative_index: NDArray[np.intp] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "negative_index", pad_slots(self.negative_products))
        _lock_arrays(self)

    @property
    def n_reactions(self) -> int:
        return int(self.k_values.shape[0])


@dataclass(frozen=True)
class GVector:
    """
    Radiolytic reactions (G values), one column per reaction, in the
    order of ``ReactionsList.radiolytic``.

    Rate of reaction r at time t:
        yields[r] * dose_rate(t)

    Attributes:
        yields: (n_g,) radiolytic yields [mol/L/Gy].
        stoichiometry: (n_species, n_g) float64 stoichiometry matrix: 1
            for the produced species (0 if that species is constant).
    """

    yields: NDArray[np.float64]
    stoichiometry: NDArray[np.float64]

    def __post_init__(self) -> None:
        _lock_arrays(self)

    @property
    def n_reactions(self) -> int:
        return int(self.yields.shape[0])


def mass_action_rates(
    y_full: NDArray[np.float64],
    kmat: KMatrices,
) -> NDArray[np.float64]:
    """Mass action law of every k-reaction, without the depletion switch of
    the negative products. Reads the clipped concentrations max(c, 0).

    Args:
        y_full: full molar state [mol/L], (n_species,) or (n_species, n_t).
        kmat: KMatrices

    Returns:
        NDArray[np.float64]: rates [mol/L/s], (n_kr,) or (n_kr, n_t).
    """
    return _mass_action(y_full, kmat.k_values, kmat.reactant_index)


def _mass_action(
    y_full: NDArray[np.float64],
    k_values: NDArray[np.float64],
    reactant_index: NDArray[np.intp],
) -> NDArray[np.float64]:
    """``mass_action_rates`` on the raw arrays of KMatrices."""
    if y_full.ndim == 1:  # one state (every derive call): fewer temporaries
        y_one = np.empty(y_full.shape[0] + 1, dtype=np.float64)
        np.maximum(y_full, 0.0, out=y_one[:-1])
        y_one[-1] = 1.0  # unused reactant slots point to this extra 1.0
        return np.multiply.reduce(y_one[reactant_index], axis=1) * k_values
    # Unused reactant slots point to this extra row of 1.0
    ones = np.ones((1, *y_full.shape[1:]), dtype=np.float64)
    y_ext = np.concatenate([np.maximum(y_full, 0.0), ones], axis=0)

    # (n_kr, max_reactants[, n_t]): concentration of each reactant molecule
    factors = y_ext[reactant_index]
    if y_full.ndim > 1:
        k_values = k_values[:, np.newaxis]
    return np.prod(factors, axis=1) * k_values


def _others_product(factors: NDArray[np.float64]) -> NDArray[np.float64]:
    """For a (n_r, n_slots) array, the product of the other slots of each
    slot (prefix * suffix cumulative products: no division, exact zeros
    are safe)."""
    ones = np.ones((factors.shape[0], 1), dtype=np.float64)
    prefix = np.cumprod(np.concatenate([ones, factors[:, :-1]], axis=1), axis=1)
    suffix = np.cumprod(np.concatenate([ones, factors[:, :0:-1]], axis=1), axis=1)
    return prefix * suffix[:, ::-1]


def _scatter_slots(
    values: NDArray[np.float64],
    index: NDArray[np.intp],
    n_columns: int,
) -> NDArray[np.float64]:
    """(n_r, n_columns) array with values[r, s] summed into column
    index[r, s] of row r."""
    n_r = index.shape[0]
    flat = (np.arange(n_r)[:, np.newaxis] * n_columns + index).ravel()
    summed = np.bincount(flat, weights=values.ravel(), minlength=n_r * n_columns)
    return summed.reshape(n_r, n_columns).astype(np.float64, copy=False)


def radiolytic_rates(
    dose_rate: NDArray[np.float64],
    gvec: GVector,
) -> NDArray[np.float64]:
    """Radiolytic production rate of every radiolytic reaction.

    Args:
        dose_rate: dose rate(s) [Gy/s], 0-d or (n_t,) (see dose_rates).
        gvec: GVector

    Returns:
        NDArray[np.float64]: rates [mol/L/s], (n_g,) or (n_g, n_t).
    """
    return np.multiply.outer(gvec.yields, dose_rate)


def mass_action_derivatives(
    y_full: NDArray[np.float64],
    kmat: KMatrices,
) -> NDArray[np.float64]:
    """Derivative of the mass action rate of every k-reaction with respect
    to every species, without the depletion switch of the negative products
    (see ``depletion_switch_derivatives``).

    Product rule on the reactant slots: d/dy_s of k * prod(slots) is k times
    the product of the other slots, summed over the slots holding s (a
    repeated reactant, 2 A, fills two slots).

    The rate reads the clipped concentrations max(c, 0): a
    species with c < 0 contributes 0 to every derivative it enters; at
    exactly c = 0 the derivative of the c > 0 side is used.

    Args:
        y_full: full molar state [mol/L], (n_species,).
        kmat: KMatrices

    Returns:
        NDArray[np.float64]: (n_kr, n_species) d rate / d concentration
        [1/s].
    """
    return _mass_action_derivatives(y_full, kmat.k_values, kmat.reactant_index)


def _mass_action_derivatives(
    y_full: NDArray[np.float64],
    k_values: NDArray[np.float64],
    reactant_index: NDArray[np.intp],
) -> NDArray[np.float64]:
    """``mass_action_derivatives`` on the raw arrays of KMatrices."""
    n_species = y_full.shape[0]
    # unused slots point to the extra 1.0
    y_ext = np.append(np.maximum(y_full, 0.0), 1.0)
    others = _others_product(y_ext[reactant_index]) * k_values[:, np.newaxis]
    out = _scatter_slots(others, reactant_index, n_species + 1)[:, :n_species]
    out[:, y_full < 0.0] = 0.0  # clipped: no dependence below 0
    return out  # extra column of the unused slots dropped


def ge_to_kr(ge: float) -> float:
    """
    Convert a G-value [#/100eV] to a K-rate constant [mol/l/Gy].

    Args:
        ge (float): The G-value to convert.

    Returns:
        float: The K-rate constant.
    """
    d: float = 1.0  # Solvent density [kg/l]
    return ge * d / elementary_charge / 100.0 / Avogadro
