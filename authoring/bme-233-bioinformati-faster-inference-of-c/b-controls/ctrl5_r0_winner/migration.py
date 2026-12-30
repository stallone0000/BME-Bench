"""Continuous migration on one connected block."""

import numpy as np
import scipy.sparse as sps
from scipy.integrate import solve_ivp
from threadpoolctl import threadpool_limits


def terms(aux):
    """One-dimensional drift, two directed exchanges and mutation factors."""
    drift = [{pop: aux["drift"][pop]} for pop in "AB"]
    migration = []
    for axes in (("A", "B"), ("B", "A")):
        migration.append(tuple({axes[k]: v for k, v in term.items()} for term in aux["mig"][axes]))
    mutation = [{k: v} for k, v in aux["mut"].items()]
    return drift, migration, mutation


def lift_cm(aux, epochs):
    """Return the five transfer matrices and five branch-length rows."""
    drift, migration, mutation = terms(aux)
    identities = {p: sps.eye_array(aux["drift"][p].shape[0], format="csr") for p in "AB"}

    def product(factors):
        return sps.kron(*(factors.get(p, identities[p]) for p in "AB"), format="csr")

    full = list(map(product, drift))
    full.extend(sum(map(product, direction)) for direction in migration)
    source = sum(map(product, mutation)).tocsc()[1:-1, [0]].toarray().ravel()
    # Monomorphic states never feed back into segregating states at zero mutation.
    operators = [op[1:-1, 1:-1].tocsr() for op in full]
    d = source.size
    initial = np.zeros((5, d, d + 1))
    initial[0, :, :d] = np.eye(d)
    state = initial.ravel()
    signs = np.array([-1., -1., 1., 1.])

    with threadpool_limits(limits=1, user_api="blas"):
        for length, *endpoints in epochs[::-1]:
            young, old = np.asarray(endpoints).reshape(4, 2).T
            start = np.r_[0.25 / old[:2], old[2:]] * length
            slope = signs * np.log(young / old)

            def derivative(time, flat):
                current = flat.reshape(5, d, d + 1)
                # Put all right-hand sides next to each other for the sparse multiply.
                columns = current.transpose(1, 0, 2).reshape(d, -1)
                rates = start * np.exp(time * slope)
                result = np.zeros_like(current)
                for j, (rate, op) in enumerate(zip(rates, operators)):
                    action = rate * (op @ columns).reshape(d, 5, d + 1).transpose(1, 0, 2)
                    result += action
                    result[j + 1] += signs[j] * action[0]
                result[0, :, -1] += length * source
                return result.ravel()

            solution = solve_ivp(
                derivative, (0., 1.), state, method="DOP853",
                rtol=2e-12, atol=2e-13, t_eval=[1.],
            )
            state = solution.y[:, -1]

    result = state.reshape(5, d, d + 1)
    return result[:, :, :d].copy(), result[:, :, -1].copy()
