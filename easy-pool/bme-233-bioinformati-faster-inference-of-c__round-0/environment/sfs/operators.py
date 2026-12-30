from collections import OrderedDict
from collections.abc import Sequence
import numpy as np
import scipy.sparse as sps
from functools import partial

_diags = partial(sps.diags_array, dtype=float)


def _downsample(n: int) -> sps.sparray:
    """Phi[n-1,i-1] in terms of Phi[n]:

        (M Phi[n])[i-1] = Phi[n-1,i-1], i=1,...,n+1

    Returns:
        The array M shown above.
    """
    i = np.arange(1, n + 1)
    return _diags([n - i + 1, i], offsets=[0, 1], shape=(n, n + 1)) / n


def _drift(n: int) -> sps.sparray:
    "drift operator for a population of size n + 1"
    i = np.arange(n + 1)
    return _diags(
        [((i - 1) * (n - i + 1))[1:], -2 * i * (n - i), ((n - i - 1) * (i + 1))[:-1]],
        offsets=[-1, 0, 1],
    )


def _migration(ns):
    """construct migration matrix for population u migrating into v, when the overall sizes of the
    populations are given by ns"""
    assert len(ns) == 2
    nj, nk = ns
    J = _jackknife(nj).tocsr()[1:]
    d = (1 + np.arange(nj + 1)) * nk / (nj + 1)
    Phi0 = _diags(d) @ J
    Phi1 = sps.vstack([_downsample(nk), np.zeros([1, nk + 1])])
    Phi2 = sps.vstack([np.zeros([1, nk + 1]), Phi1.tocsc()[:-1, :]])
    ret1 = {0: Phi0, 1: Phi2 - Phi1}
    Phi3 = _diags(np.arange(nk + 1))
    Phi4 = _diags(np.arange(1, nk + 1), offsets=1)
    ret2 = {1: Phi4 - Phi3}
    return ret1, ret2


def _mutation(n: int) -> sps.sparray:
    "mutation operator"
    i = np.arange(n + 1)
    return _diags(
        [(n - i + 1)[1:], -n, (i + 1)[:-1]], offsets=[-1, 0, 1], shape=(n + 1, n + 1)
    )


def _ibis(n: int):
    """find the best approximation of i' / (n + 1) for 2 <= i <= n - 2"""
    i = np.arange(1, n + 1)
    y = i * n / (n + 1)
    z = np.rint(y)
    c = np.isclose(y - 0.5, np.floor(y))
    z[c] = np.ceil(y[c])
    return z.clip(2, n - 2)


def _jackknife0(n: int) -> sps.sparray:
    """jackknife0 operator expresses "interior terms" Phi_{n+1}, 1=,...,n in terms of Phi_{n}"""
    i = np.arange(n)
    ibis = _ibis(n) - 1
    row, col = np.concatenate([[i, ibis - 1], [i, ibis], [i, ibis + 1]], axis=1)
    Q_beta = (
        -(1.0 + n)
        * (
            (2.0 + i) * (2.0 + n) * (-6.0 - n + (i + 1.0) * (3.0 + n))
            - 2.0 * (4.0 + n) * (-1.0 + (i + 1.0) * (2.0 + n)) * (ibis + 1.0)
            + (12.0 + 7.0 * n + n**2) * (ibis + 1.0) ** 2
        )
        / (2.0 + n)
        / (3.0 + n)
        / (4.0 + n)
    )
    Q_alpha = (
        (1.0 + n)
        * (
            4.0
            + (1.0 + i) ** 2 * (6.0 + 5.0 * n + n**2)
            - (i + 1.0) * (14.0 + 9.0 * n + n**2)
            - (4.0 + n) * (-5.0 - n + 2.0 * (i + 1.0) * (2.0 + n)) * (ibis + 1.0)
            + (12.0 + 7.0 * n + n**2) * (ibis + 1.0) ** 2
        )
        / (2.0 + n)
        / (3.0 + n)
        / (4.0 + n)
        / 2.0
    )
    Q_gamma = (
        (1.0 + n)
        * (
            (2.0 + i) * (2.0 + n) * (-2.0 + (i + 1.0) * (3.0 + n))
            - (4.0 + n) * (1.0 + n + 2.0 * (i + 1.0) * (2.0 + n)) * (ibis + 1.0)
            + (12.0 + 7.0 * n + n**2) * (ibis + 1.0) ** 2
        )
        / (2.0 + n)
        / (3.0 + n)
        / (4.0 + n)
        / 2.0
    )
    data = np.concatenate([Q_alpha, Q_beta, Q_gamma])
    return sps.coo_array((data, (row, col)), shape=(n, n - 1))


def _jackknife(n: int) -> sps.sparray:
    J0 = _jackknife0(n).tocsr()
    o = np.ones([1, 1])
    return sps.block_array(
        [
            [o, -J0[0] / (n + 1), None],
            [None, J0, None],
            [None, -J0[-1] / (n + 1), o],
        ]
    )


def lift_cm_aux(axes: OrderedDict, migration_pairs: Sequence[tuple[str, str]]) -> dict:
    # compute the transition matrices for the dimensions involved in the lift. this function doesn't know about the
    # other dimensions that are not being lifted.
    tm = {}
    pops = list(axes.keys())
    tm["drift"] = {pop: _drift(axes[pop] - 1) for pop in pops}
    tm["mut"] = {pop: _mutation(axes[pop] - 1) for pop in pops}
    tm["mig"] = {
        (p1, p2): _migration((axes[p1] - 1, axes[p2] - 1)) for p1, p2 in migration_pairs
    }

    return tm
