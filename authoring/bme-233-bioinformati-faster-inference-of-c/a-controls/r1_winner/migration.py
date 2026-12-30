"""Continuous migration on one connected block."""

import numpy as np
import scipy.sparse as sps
from scipy.integrate import solve_ivp
from threadpoolctl import threadpool_limits


def terms(aux):
    """One-dimensional drift, two directed exchanges and mutation factors."""
    drift = [{pop: matrix} for pop, matrix in aux["drift"].items()]
    migration = []
    for (donor, recipient), (first, second) in aux["mig"].items():
        migration.append(({donor: first[0], recipient: first[1]}, {recipient: second[1]}))
    mutation = [{pop: matrix} for pop, matrix in aux["mut"].items()]
    return drift, migration, mutation


def lift_cm(aux, epochs):
    """Return the transfer and unit-mutation response at the young boundary."""
    a, b = (aux["drift"][pop].shape[0] for pop in "AB")
    identities = dict(zip("AB", (sps.eye(a), sps.eye(b))))

    def product(factors):
        return sps.kron(
            factors.get("A", identities["A"]),
            factors.get("B", identities["B"]),
            format="csr",
        )

    drift, migration, mutation = terms(aux)
    drift = dict(zip(aux["drift"], map(product, drift)))
    migration = {
        pair: product(first) + product(second)
        for pair, (first, second) in zip(aux["mig"], migration)
    }
    matrices = [drift["A"], drift["B"], migration["A", "B"], migration["B", "A"]]
    operators = [matrix[1:-1, 1:-1] for matrix in matrices]
    # The ancestral state is absorbing, so its unit mutation source is
    # constant and the two monomorphic rows do not feed back into the grid.
    source = sum(product(factors)[1:-1, 0].toarray() for factors in mutation).ravel()

    d = a * b - 2
    state = np.zeros((5, d, d + 1))
    state[0, :, :d] = np.eye(d)
    signs = np.array([-1., -1., 1., 1.])

    with threadpool_limits(limits=1):
        for epoch in epochs[::-1]:
            duration = epoch[0]
            young, old = epoch[1::2], epoch[2::2]
            rates = np.r_[0.25 / old[:2], old[2:]] * duration
            slopes = signs * np.log(young / old)

            def rhs(time, flat):
                blocks = flat.reshape(5, d, d + 1).transpose(1, 0, 2)
                blocks = blocks.reshape(d, -1)
                coefficients = rates * np.exp(time * slopes)
                generator = sum(weight * matrix for weight, matrix in zip(coefficients, operators))
                out = (generator @ blocks).reshape(d, 5, d + 1)
                value = blocks[:, :d + 1]
                for channel, matrix in enumerate(operators):
                    out[:, channel + 1] += signs[channel] * coefficients[channel] * (matrix @ value)
                out[:, 0, -1] += duration * source
                return out.transpose(1, 0, 2).ravel()

            state = solve_ivp(
                rhs, (0., 1.), state.ravel(), method="DOP853",
                rtol=8e-13, atol=3e-14,
            ).y[:, -1].reshape(5, d, d + 1)

    return np.ascontiguousarray(state[:, :, :d]), np.ascontiguousarray(state[:, :, d])
