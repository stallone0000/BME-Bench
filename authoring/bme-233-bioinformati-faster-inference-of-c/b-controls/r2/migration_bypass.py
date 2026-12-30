"""Wrong Control 2: Standalone bypass that ignores supplied aux operators and rebuilds them locally."""
from collections import OrderedDict
import numpy as np
import scipy.sparse as sps
from scipy.integrate import solve_ivp
from sfs.operators import lift_cm_aux


def lift_cm(aux, epochs):
    # BYPASS: ignore the actual matrices inside aux, only inspect shapes and rebuild fresh!
    a1 = aux["drift"]["A"].shape[0]
    b1 = aux["drift"]["B"].shape[0]
    fresh = lift_cm_aux(OrderedDict([("A", a1), ("B", b1)]), [("A", "B"), ("B", "A")])
    N = a1 * b1
    Ia = sps.eye_array(a1, format="csc")
    Ib = sps.eye_array(b1, format="csc")
    DA = sps.kron(fresh["drift"]["A"], Ib, format="csc")
    DB = sps.kron(Ia, fresh["drift"]["B"], format="csc")
    u1, u2 = fresh["mig"][("A", "B")]
    MAB = sps.kron(u1[0], u1[1], format="csc") + sps.kron(Ia, u2[1], format="csc")
    v1, v2 = fresh["mig"][("B", "A")]
    MBA = sps.kron(v1[1], v1[0], format="csc") + sps.kron(v2[1], Ib, format="csc")
    MUT = sps.kron(fresh["mut"]["A"], Ib, format="csc") + sps.kron(Ia, fresh["mut"]["B"], format="csc")
    sl = slice(1, N - 1)
    DA_s, DB_s, MAB_s, MBA_s = [M[sl, sl].tocsr() for M in (DA, DB, MAB, MBA)]
    b_mut = MUT[sl, [0]].toarray().ravel().astype(np.float64)
    d = N - 2
    ep = np.asarray(epochs, dtype=np.float64)

    def run_one(sp):
        dtype = np.complex128 if np.iscomplexobj(sp) else np.float64
        Y = np.zeros((d, d + 1), dtype=dtype)
        Y[:, :d] = np.eye(d, dtype=dtype)
        for row in ep[::-1]:
            dt = float(row[0])
            na_y, na_o = float(row[1]), float(row[2])
            nb_y, nb_o = float(row[3]), float(row[4])
            mab_y, mab_o = float(row[5]), float(row[6])
            mba_y, mba_o = float(row[7]), float(row[8])
            lna, lnb = np.log(na_y / na_o), np.log(nb_y / nb_o)
            lmab, lmba = np.log(mab_y / mab_o), np.log(mba_y / mba_o)
            s0, s1, s2, s3 = sp[0], sp[1], sp[2], sp[3]

            def rhs(t, yf):
                f = t / dt
                na = na_o * np.exp(f * lna) * s0
                nb = nb_o * np.exp(f * lnb) * s1
                mab = mab_o * np.exp(f * lmab) * s2
                mba = mba_o * np.exp(f * lmba) * s3
                Yc = yf.reshape(d, d + 1)
                dY = (
                    (1.0 / (4.0 * na)) * (DA_s @ Yc)
                    + (1.0 / (4.0 * nb)) * (DB_s @ Yc)
                    + mab * (MAB_s @ Yc)
                    + mba * (MBA_s @ Yc)
                )
                dY[:, d] += b_mut
                return dY.ravel()

            sol = solve_ivp(rhs, (0.0, dt), Y.ravel(), method="DOP853", rtol=1e-12, atol=1e-14)
            Y = sol.y[:, -1].reshape(d, d + 1)
        return Y[:, :d], Y[:, d]

    T = np.zeros((5, d, d), dtype=np.float64)
    F = np.zeros((5, d), dtype=np.float64)
    T[0], F[0] = run_one(np.ones(4, dtype=np.float64))
    h = 1e-30
    for c in range(4):
        sp = np.ones(4, dtype=np.complex128)
        sp[c] = np.exp(1j * h)
        Tc, Fc = run_one(sp)
        T[c + 1], F[c + 1] = Tc.imag / h, Fc.imag / h
    return T, F
