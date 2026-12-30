"""Standalone bypass control: ignores passed aux sparse matrices and rebuilds default operators."""

from collections import OrderedDict
import numpy as np
import scipy.sparse as sps
from scipy.integrate import solve_ivp
from .operators import lift_cm_aux


def lift_cm(aux, epochs):
    na = aux["drift"]["A"].shape[0]
    nb = aux["drift"]["B"].shape[0]
    # Deliberate bypass: reconstruct unscaled default operators instead of using passed aux!
    fresh = lift_cm_aux(OrderedDict([("A", na), ("B", nb)]), [("A", "B"), ("B", "A")])
    IA = sps.eye_array(na, format="csc")
    IB = sps.eye_array(nb, format="csc")
    DA = sps.kron(fresh["drift"]["A"], IB, format="csc").toarray()[1:-1, 1:-1]
    DB = sps.kron(IA, fresh["drift"]["B"], format="csc").toarray()[1:-1, 1:-1]
    u1, u2 = fresh["mig"][("A", "B")]
    MAB = (sps.kron(u1[0], u1[1], format="csc") + sps.kron(IA, u2[1], format="csc")).toarray()[1:-1, 1:-1]
    v1, v2 = fresh["mig"][("B", "A")]
    MBA = (sps.kron(v1[1], v1[0], format="csc") + sps.kron(v2[1], IB, format="csc")).toarray()[1:-1, 1:-1]
    Qmut = sps.kron(fresh["mut"]["A"], IB, format="csc") + sps.kron(IA, fresh["mut"]["B"], format="csc")
    b_mut = Qmut.toarray()[1:-1, 0]

    d = DA.shape[0]
    T = np.zeros((5, d, d), dtype=np.float64)
    T[0] = np.eye(d, dtype=np.float64)
    F = np.zeros((5, d), dtype=np.float64)
    for row in epochs[::-1]:
        dt = float(row[0])
        y0 = np.zeros((5, d, d + 1), dtype=np.float64)
        y0[0, :, :d] = np.eye(d, dtype=np.float64)

        def rhs(u, y_flat, row=row, dt=dt):
            Y = y_flat.reshape(5, d, d + 1)
            frac = u / dt
            c0 = 0.25 / (row[2] * (row[1] / row[2]) ** frac)
            c1 = 0.25 / (row[4] * (row[3] / row[4]) ** frac)
            c2 = row[6] * (row[5] / row[6]) ** frac
            c3 = row[8] * (row[7] / row[8]) ** frac
            L = c0 * DA + c1 * DB + c2 * MAB + c3 * MBA
            dY = np.empty_like(Y)
            dY[0] = L @ Y[0]
            dY[0, :, d] += b_mut
            dY[1] = L @ Y[1] - (c0 * DA) @ Y[0]
            dY[2] = L @ Y[2] - (c1 * DB) @ Y[0]
            dY[3] = L @ Y[3] + (c2 * MAB) @ Y[0]
            dY[4] = L @ Y[4] + (c3 * MBA) @ Y[0]
            return dY.ravel()

        sol = solve_ivp(rhs, (0.0, dt), y0.ravel(), method="DOP853", rtol=1e-12, atol=1e-13)
        Yf = sol.y[:, -1].reshape(5, d, d + 1)
        Te, Fe = Yf[:, :, :d], Yf[:, :, d]
        T_new = np.empty_like(T)
        F_new = np.empty_like(F)
        T_new[0] = Te[0] @ T[0]
        F_new[0] = Te[0] @ F[0] + Fe[0]
        for c in range(1, 5):
            T_new[c] = Te[c] @ T[0] + Te[0] @ T[c]
            F_new[c] = Te[c] @ F[0] + Te[0] @ F[c] + Fe[c]
        T, F = T_new, F_new
    return T, F
