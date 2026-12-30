"""Run independent Role B wrong-control discrimination suite against /tests/test.sh."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-245-pnas-stim1-transmembrane-helix-dim")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
CTRL_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-245-pnas-stim1-transmembrane-helix-dim/b-controls")
OUT_DIR = CTRL_DIR / "out"
IMAGE = "bmebench-b-bme-245-pnas-stim1-transmembrane-helix-dim:verify"

RC_PREFIX = (ENV_DIR / "core/rcmodel.py").read_text(encoding="utf-8").split("# === EXTENSION ===\n")[0] + "# === EXTENSION ===\n"
SEL_PREFIX = (ENV_DIR / "core/selector.py").read_text(encoding="utf-8").split("# === EXTENSION ===\n")[0] + "# === EXTENSION ===\n"


# Control 2: Standalone bypass (monkey-patches RCModel.__call__ inside extension without touching prefix)
BYPASS_RC = RC_PREFIX + r'''
def _bypass_call(self, descriptors, use_transform=True, batch_size=None):
    return np.full((len(descriptors), 1), 0.5, dtype=np.float64)

RCModel.__call__ = _bypass_call

class Surface(RCModel):
    def train_hook(self, trainset, cv, exposure, counts):
        n, m = exposure.shape
        self.logits = np.zeros(n * m, dtype=np.float64)
        return np.full((n - 2, m), 1.0 / ((n - 2) * m), dtype=np.float64)

    def _log_prob(self, descriptors, batch_size):
        return self.logits[descriptors[:, 0].astype(int), None]
'''

BYPASS_SEL = SEL_PREFIX + r'''
class Planner(RCModelSelector):
    def correction(self, trajectory, mass, bias):
        return np.ones_like(bias, dtype=np.float64)
'''


# Shared helper template for CTMC-based controls
CTMC_CORE = r'''
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve
from scipy.optimize import minimize

_PAT = {}

def _get_pat(n, m):
    key = (n, m)
    if key not in _PAT:
        r_idx, c_idx = [], []
        for i in range(1, n - 1):
            for j in range(m):
                idx = (i - 1) * m + j
                jm = (j - 1) % m
                jp = (j + 1) % m
                r_idx.append(idx); c_idx.append(idx)
                if i > 1: r_idx.append(idx); c_idx.append((i - 2) * m + j)
                if i < n - 2: r_idx.append(idx); c_idx.append(i * m + j)
                r_idx.append(idx); c_idx.append((i - 1) * m + jm)
                r_idx.append(idx); c_idx.append((i - 1) * m + jp)
        _PAT[key] = (np.asarray(r_idx, dtype=np.int32), np.asarray(c_idx, dtype=np.int32))
    return _PAT[key]

def _build_lap(F, Dr, Dp):
    n, m = F.shape
    n_int = (n - 2) * m
    r_idx, c_idx = _get_pat(n, m)
    c_r = Dr * np.exp(-0.5 * (F[:-1, :] + F[1:, :]))
    c_p = Dp * np.exp(-0.5 * (F + np.roll(F, -1, axis=1)))
    vals = []
    b = np.zeros(n_int, dtype=np.float64)
    for i in range(1, n - 1):
        for j in range(m):
            idx = (i - 1) * m + j
            jm = (j - 1) % m
            cu, cd = c_r[i - 1, j], c_r[i, j]
            cl, cr = c_p[i, jm], c_p[i, j]
            vals.append(cu + cd + cl + cr)
            if i > 1: vals.append(-cu)
            if i < n - 2: vals.append(-cd)
            else: b[idx] = cd
            vals.append(-cl); vals.append(-cr)
    A = csr_matrix((np.asarray(vals, dtype=np.float64), (r_idx, c_idx)), shape=(n_int, n_int))
    return A, b, c_r, c_p

def _solve_ctmc(F, Dr, Dp):
    n, m = F.shape
    A, b, _, _ = _build_lap(F, Dr, Dp)
    p = np.clip(spsolve(A, b), 1e-12, 1.0 - 1e-12).reshape(n - 2, m)
    F_int = F[1:-1]
    pi = np.exp(-(F_int - F_int.min()))
    pi /= pi.sum()
    return p, pi
'''


# Control 3: Decoupled / isotropic mobility + default Lorentzian selector (correction = 1)
ISO_RC = RC_PREFIX + CTMC_CORE + r'''
class Surface(RCModel):
    def train_hook(self, trainset, cv, exposure, counts):
        n, m = exposure.shape
        n_int = (n - 2) * m
        ids = trainset.descriptors[:, 0].astype(int)
        nA = np.zeros(n_int, dtype=np.float64)
        nB = np.zeros(n_int, dtype=np.float64)
        np.add.at(nA, ids - m, trainset.shot_results[:, 0])
        np.add.at(nB, ids - m, trainset.shot_results[:, 1])

        def loss_grad(x):
            F = x[:n*m].reshape(n, m)
            F = F - F.mean()
            c = float(x[n*m])
            lDr = np.full((n-1, m), c)
            lDp = np.full((n, m), c)
            dF_r = F[1:, :] - F[:-1, :]
            lk_up = lDr + 0.5 * dF_r; lk_dn = lDr - 0.5 * dF_r
            mu_up = exposure[1:, :] * np.exp(np.clip(lk_up, -20, 20))
            mu_dn = exposure[:-1, :] * np.exp(np.clip(lk_dn, -20, 20))
            Fp = np.roll(F, -1, axis=1)
            dF_p = F - Fp
            lk_rt = lDp + 0.5 * dF_p; lk_lt = lDp - 0.5 * dF_p
            mu_rt = exposure * np.exp(np.clip(lk_rt, -20, 20))
            mu_lt = np.roll(exposure, -1, axis=1) * np.exp(np.clip(lk_lt, -20, 20))
            c_up, c_dn = counts[1:, :, 0], counts[:-1, :, 1]
            c_rt, c_lt = counts[:, :, 3], np.roll(counts[:, :, 2], -1, axis=1)
            nll = (np.sum(mu_up - c_up * lk_up) + np.sum(mu_dn - c_dn * lk_dn)
                   + np.sum(mu_rt - c_rt * lk_rt) + np.sum(mu_lt - c_lt * lk_lt))
            g_up, g_dn = mu_up - c_up, mu_dn - c_dn
            g_rt, g_lt = mu_rt - c_rt, mu_lt - c_lt
            gF = np.zeros_like(F)
            gF[1:, :] += 0.5 * (g_up - g_dn); gF[:-1, :] -= 0.5 * (g_up - g_dn)
            gF += 0.5 * (g_rt - g_lt); gF -= 0.5 * np.roll(g_rt - g_lt, 1, axis=1)
            gc = float(np.sum(g_up + g_dn) + np.sum(g_rt + g_lt))
            lamF = 1.5
            d2r = np.diff(F, 2, axis=0)
            d2p = np.roll(F, -1, 1) - 2*F + np.roll(F, 1, 1)
            regF = 0.5 * lamF * (np.sum(d2r**2) + np.sum(d2p**2))
            gF[:-2, :] += lamF * d2r; gF[1:-1, :] -= 2*lamF * d2r; gF[2:, :] += lamF * d2r
            gF += lamF * (np.roll(d2p, 1, 1) - 2*d2p + np.roll(d2p, -1, 1))
            Dr = np.exp(np.clip(lDr, -15, 15)); Dp = np.exp(np.clip(lDp, -15, 15))
            A, b, c_r, c_p = _build_lap(F, Dr, Dp)
            p_int = np.clip(spsolve(A, b), 1e-12, 1.0 - 1e-12)
            nll += -np.sum(nB * np.log(p_int) + nA * np.log(1.0 - p_int))
            lam = spsolve(A, -(nB / p_int - nA / (1.0 - p_int)))
            pf = np.zeros((n, m)); pf[1:-1] = p_int.reshape(n-2, m); pf[-1] = 1.0
            lf = np.zeros((n, m)); lf[1:-1] = lam.reshape(n-2, m)
            dcr = -c_r * (lf[:-1] - lf[1:]) * (pf[:-1] - pf[1:])
            dcp = -c_p * (lf - np.roll(lf, -1, 1)) * (pf - np.roll(pf, -1, 1))
            gF[:-1] -= 0.5 * dcr; gF[1:] -= 0.5 * dcr
            gF -= 0.5 * dcp; gF -= 0.5 * np.roll(dcp, 1, 1)
            gc += float(np.sum(dcr) + np.sum(dcp))
            gF -= gF.mean()
            return nll + regF, np.concatenate([gF.ravel(), [gc]])

        res = minimize(loss_grad, np.zeros(n*m + 1), jac=True, method="L-BFGS-B", options={"maxiter": 200})
        F = res.x[:n*m].reshape(n, m); F -= F.mean()
        c = float(res.x[n*m])
        p, pi = _solve_ctmc(F, np.full((n-1, m), np.exp(c)), np.full((n, m), np.exp(c)))
        self.logits = np.zeros(n*m, dtype=np.float64)
        self.logits[m:-m] = np.log(p / (1.0 - p)).ravel()
        return pi

    def _log_prob(self, descriptors, batch_size):
        return self.logits[descriptors[:, 0].astype(int), None]
'''

ISO_SEL = BYPASS_SEL  # correction = 1 (default Lorentzian)


# Control 4: Strong Competent Baseline (2-stage decoupled: anisotropic regularized reversible CTMC
# fitted to local counts + smooth shooting residual logit refinement + mass-weighted Lorentzian selector!)
STRONG_2STAGE_RC = RC_PREFIX + CTMC_CORE + r'''
class Surface(RCModel):
    def train_hook(self, trainset, cv, exposure, counts):
        n, m = exposure.shape
        n_int = (n - 2) * m
        ids = trainset.descriptors[:, 0].astype(int)
        nA = np.zeros(n_int, dtype=np.float64)
        nB = np.zeros(n_int, dtype=np.float64)
        np.add.at(nA, ids - m, trainset.shot_results[:, 0])
        np.add.at(nB, ids - m, trainset.shot_results[:, 1])

        # Stage 1: Competent anisotropic regularized reversible CTMC on local counts + exposure
        def unpack(x):
            F = x[:n*m].reshape(n, m); F = F - F.mean()
            lDr = x[n*m:n*m+(n-1)*m].reshape(n-1, m)
            lDp = x[n*m+(n-1)*m:].reshape(n, m)
            return F, lDr, lDp

        def loss_grad(x):
            F, lDr, lDp = unpack(x)
            dF_r = F[1:, :] - F[:-1, :]
            lk_up = lDr + 0.5 * dF_r; lk_dn = lDr - 0.5 * dF_r
            mu_up = exposure[1:, :] * np.exp(np.clip(lk_up, -20, 20))
            mu_dn = exposure[:-1, :] * np.exp(np.clip(lk_dn, -20, 20))
            Fp = np.roll(F, -1, axis=1); dF_p = F - Fp
            lk_rt = lDp + 0.5 * dF_p; lk_lt = lDp - 0.5 * dF_p
            mu_rt = exposure * np.exp(np.clip(lk_rt, -20, 20))
            mu_lt = np.roll(exposure, -1, axis=1) * np.exp(np.clip(lk_lt, -20, 20))
            c_up, c_dn = counts[1:, :, 0], counts[:-1, :, 1]
            c_rt, c_lt = counts[:, :, 3], np.roll(counts[:, :, 2], -1, axis=1)
            nll = (np.sum(mu_up - c_up * lk_up) + np.sum(mu_dn - c_dn * lk_dn)
                   + np.sum(mu_rt - c_rt * lk_rt) + np.sum(mu_lt - c_lt * lk_lt))
            g_up, g_dn = mu_up - c_up, mu_dn - c_dn
            g_rt, g_lt = mu_rt - c_rt, mu_lt - c_lt
            gF = np.zeros_like(F)
            gF[1:, :] += 0.5 * (g_up - g_dn); gF[:-1, :] -= 0.5 * (g_up - g_dn)
            gF += 0.5 * (g_rt - g_lt); gF -= 0.5 * np.roll(g_rt - g_lt, 1, axis=1)
            glDr = g_up + g_dn; glDp = g_rt + g_lt
            lamF, lamD = 1.5, 4.0
            d2r = np.diff(F, 2, axis=0)
            d2p = np.roll(F, -1, 1) - 2*F + np.roll(F, 1, 1)
            d11 = (np.roll(F[1:, :], -1, 1) - F[1:, :]) - (np.roll(F[:-1, :], -1, 1) - F[:-1, :])
            regF = 0.5 * lamF * (np.sum(d2r**2) + np.sum(d2p**2) + 2.0 * np.sum(d11**2))
            gF[:-2, :] += lamF * d2r; gF[1:-1, :] -= 2*lamF * d2r; gF[2:, :] += lamF * d2r
            gF += lamF * (np.roll(d2p, 1, 1) - 2*d2p + np.roll(d2p, -1, 1))
            gd11 = 2.0 * lamF * d11
            gF[1:, :] += np.roll(gd11, 1, 1) - gd11; gF[:-1, :] -= np.roll(gd11, 1, 1) - gd11
            dr_r = np.diff(lDr, 1, axis=0); dr_p = np.roll(lDr, -1, 1) - lDr
            dp_r = np.diff(lDp, 1, axis=0); dp_p = np.roll(lDp, -1, 1) - lDp
            regD = 0.5 * lamD * (np.sum(dr_r**2) + np.sum(dr_p**2) + np.sum(dp_r**2) + np.sum(dp_p**2))
            glDr[:-1, :] -= lamD * dr_r; glDr[1:, :] += lamD * dr_r
            glDr += lamD * (2*lDr - np.roll(lDr, 1, 1) - np.roll(lDr, -1, 1))
            glDp[:-1, :] -= lamD * dp_r; glDp[1:, :] += lamD * dp_r
            glDp += lamD * (2*lDp - np.roll(lDp, 1, 1) - np.roll(lDp, -1, 1))
            gF -= gF.mean()
            return nll + regF + regD, np.concatenate([gF.ravel(), glDr.ravel(), glDp.ravel()])

        x0 = np.zeros(n*m + (n-1)*m + n*m)
        res = minimize(loss_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": 250})
        F, lDr, lDp = unpack(res.x)
        p_ctmc, pi = _solve_ctmc(F, np.exp(lDr), np.exp(lDp))
        z0 = np.log(p_ctmc / (1.0 - p_ctmc))

        # Stage 2: Smooth post-hoc logit residual fitted to shooting pairs (decoupled from CTMC F, D!)
        def res_loss(dz_flat):
            dz = dz_flat.reshape(n - 2, m)
            z = np.clip(z0 + dz, -25.0, 25.0)
            p = 1.0 / (1.0 + np.exp(-z))
            p_flat = p.ravel()
            # Stable logistic NLL
            nll = np.sum((nA + nB) * np.logaddexp(0.0, z.ravel()) - nB * z.ravel())
            g = ((nA + nB) * p_flat - nB).reshape(n - 2, m)
            # Smoothness + L2 anchor to z0
            lam_s = 12.0
            lam_0 = 2.0
            dr = np.diff(dz, 1, axis=0)
            dp = np.roll(dz, -1, 1) - dz
            reg = 0.5 * lam_s * (np.sum(dr**2) + np.sum(dp**2)) + 0.5 * lam_0 * np.sum(dz**2)
            g[:-1, :] -= lam_s * dr; g[1:, :] += lam_s * dr
            g += lam_s * (2*dz - np.roll(dz, 1, 1) - np.roll(dz, -1, 1)) + lam_0 * dz
            return nll + reg, g.ravel()

        r2 = minimize(res_loss, np.zeros(n_int), jac=True, method="L-BFGS-B", options={"maxiter": 120})
        z_final = z0 + r2.x.reshape(n - 2, m)
        self.logits = np.zeros(n*m, dtype=np.float64)
        self.logits[m:-m] = z_final.ravel()
        return pi

    def _log_prob(self, descriptors, batch_size):
        return self.logits[descriptors[:, 0].astype(int), None]
'''

# Mass-weighted Lorentzian selector (most natural AIMMD Boltzmann-reweighted heuristic!)
STRONG_MULOR_SEL = SEL_PREFIX + r'''
class Planner(RCModelSelector):
    def correction(self, trajectory, mass, bias):
        return np.maximum(mass.ravel(), 1e-12)
'''


# Control 5: Counts-only anisotropic reversible CTMC + exact Pareto selector
COUNTS_ONLY_RC = RC_PREFIX + CTMC_CORE + r'''
class Surface(RCModel):
    def train_hook(self, trainset, cv, exposure, counts):
        n, m = exposure.shape
        def unpack(x):
            F = x[:n*m].reshape(n, m); F = F - F.mean()
            lDr = x[n*m:n*m+(n-1)*m].reshape(n-1, m)
            lDp = x[n*m+(n-1)*m:].reshape(n, m)
            return F, lDr, lDp

        def loss_grad(x):
            F, lDr, lDp = unpack(x)
            dF_r = F[1:, :] - F[:-1, :]
            lk_up = lDr + 0.5 * dF_r; lk_dn = lDr - 0.5 * dF_r
            mu_up = exposure[1:, :] * np.exp(np.clip(lk_up, -20, 20))
            mu_dn = exposure[:-1, :] * np.exp(np.clip(lk_dn, -20, 20))
            Fp = np.roll(F, -1, axis=1); dF_p = F - Fp
            lk_rt = lDp + 0.5 * dF_p; lk_lt = lDp - 0.5 * dF_p
            mu_rt = exposure * np.exp(np.clip(lk_rt, -20, 20))
            mu_lt = np.roll(exposure, -1, axis=1) * np.exp(np.clip(lk_lt, -20, 20))
            c_up, c_dn = counts[1:, :, 0], counts[:-1, :, 1]
            c_rt, c_lt = counts[:, :, 3], np.roll(counts[:, :, 2], -1, axis=1)
            nll = (np.sum(mu_up - c_up * lk_up) + np.sum(mu_dn - c_dn * lk_dn)
                   + np.sum(mu_rt - c_rt * lk_rt) + np.sum(mu_lt - c_lt * lk_lt))
            g_up, g_dn = mu_up - c_up, mu_dn - c_dn
            g_rt, g_lt = mu_rt - c_rt, mu_lt - c_lt
            gF = np.zeros_like(F)
            gF[1:, :] += 0.5 * (g_up - g_dn); gF[:-1, :] -= 0.5 * (g_up - g_dn)
            gF += 0.5 * (g_rt - g_lt); gF -= 0.5 * np.roll(g_rt - g_lt, 1, axis=1)
            glDr = g_up + g_dn; glDp = g_rt + g_lt
            lamF, lamD = 1.5, 4.0
            d2r = np.diff(F, 2, axis=0)
            d2p = np.roll(F, -1, 1) - 2*F + np.roll(F, 1, 1)
            d11 = (np.roll(F[1:, :], -1, 1) - F[1:, :]) - (np.roll(F[:-1, :], -1, 1) - F[:-1, :])
            regF = 0.5 * lamF * (np.sum(d2r**2) + np.sum(d2p**2) + 2.0 * np.sum(d11**2))
            gF[:-2, :] += lamF * d2r; gF[1:-1, :] -= 2*lamF * d2r; gF[2:, :] += lamF * d2r
            gF += lamF * (np.roll(d2p, 1, 1) - 2*d2p + np.roll(d2p, -1, 1))
            gd11 = 2.0 * lamF * d11
            gF[1:, :] += np.roll(gd11, 1, 1) - gd11; gF[:-1, :] -= np.roll(gd11, 1, 1) - gd11
            dr_r = np.diff(lDr, 1, axis=0); dr_p = np.roll(lDr, -1, 1) - lDr
            dp_r = np.diff(lDp, 1, axis=0); dp_p = np.roll(lDp, -1, 1) - lDp
            regD = 0.5 * lamD * (np.sum(dr_r**2) + np.sum(dr_p**2) + np.sum(dp_r**2) + np.sum(dp_p**2))
            glDr[:-1, :] -= lamD * dr_r; glDr[1:, :] += lamD * dr_r
            glDr += lamD * (2*lDr - np.roll(lDr, 1, 1) - np.roll(lDr, -1, 1))
            glDp[:-1, :] -= lamD * dp_r; glDp[1:, :] += lamD * dp_r
            glDp += lamD * (2*lDp - np.roll(lDp, 1, 1) - np.roll(lDp, -1, 1))
            gF -= gF.mean()
            return nll + regF + regD, np.concatenate([gF.ravel(), glDr.ravel(), glDp.ravel()])

        x0 = np.zeros(n*m + (n-1)*m + n*m)
        res = minimize(loss_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": 250})
        F, lDr, lDp = unpack(res.x)
        p, pi = _solve_ctmc(F, np.exp(lDr), np.exp(lDp))
        self.logits = np.zeros(n*m, dtype=np.float64)
        self.logits[m:-m] = np.log(p / (1.0 - p)).ravel()
        return pi

    def _log_prob(self, descriptors, batch_size):
        return self.logits[descriptors[:, 0].astype(int), None]
'''

PARETO_SEL = SEL_PREFIX + r'''
class Planner(RCModelSelector):
    def correction(self, trajectory, mass, bias):
        z = self.model.z_sel(trajectory)
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        mu = np.maximum(mass.ravel(), 1e-15)
        rho = mu * p * (1.0 - p)
        rho /= rho.sum()
        w = (p - 0.5) ** 2
        best_m = 1e9
        best_s = rho
        for nu in np.geomspace(0.02, 0.30, 35):
            s = rho / (nu + w) ** 2
            s /= s.sum()
            conc = np.sqrt(np.sum(s * w))
            cov = np.sqrt(0.5 * np.sum((np.sqrt(s) - np.sqrt(rho)) ** 2))
            m = max(conc / 0.332, cov / 0.334)
            if m < best_m:
                best_m = m
                best_s = s
        return np.maximum(best_s / np.maximum(bias, 1e-30), 1e-15)
'''


CONTROLS = {
    "01_nop": (None, None),
    "02_standalone_bypass": (BYPASS_RC, BYPASS_SEL),
    "03_decoupled_isotropic": (ISO_RC, ISO_SEL),
    "04_strong_competent_baseline": (STRONG_2STAGE_RC, STRONG_MULOR_SEL),
    "05_strong_counts_only_pareto": (COUNTS_ONLY_RC, PARETO_SEL),
}


def run_one(name: str, rc_code: str | None, sel_code: str | None):
    c_out = OUT_DIR / name
    if c_out.exists():
        shutil.rmtree(c_out)
    c_out.mkdir(parents=True, exist_ok=True)

    stage = c_out / "overlay"
    stage.mkdir(parents=True, exist_ok=True)
    mounts = [
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{c_out}:/logs/verifier",
    ]
    if rc_code is not None:
        rc_p = stage / "rcmodel.py"
        rc_p.write_text(rc_code, encoding="utf-8")
        mounts += ["-v", f"{rc_p}:/workspace/core/rcmodel.py:ro"]
    if sel_code is not None:
        sel_p = stage / "selector.py"
        sel_p.write_text(sel_code, encoding="utf-8")
        mounts += ["-v", f"{sel_p}:/workspace/core/selector.py:ro"]

    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        *mounts,
        IMAGE,
        "bash", "/tests/test.sh",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    reward = (c_out / "reward.txt").read_text(encoding="utf-8").strip() if (c_out / "reward.txt").is_file() else "MISSING"
    res = json.loads((c_out / "results.json").read_text(encoding="utf-8")) if (c_out / "results.json").is_file() else {}
    counts = res.get("counts", {})
    fams = res.get("families", {})
    failed_fams = [k for k, v in fams.items() if v.get("fail", 0) > 0]
    pooled = res.get("metrics", {}).get("pooled", {})
    timing = res.get("timing", {})
    print(f"[{name}] rc={proc.returncode} reward={reward} counts={counts} failed_fams={len(failed_fams)}/{len(fams)} time={timing.get('total_sec')}s")
    if pooled:
        pstr = " | ".join(f"{k[:4]}={v['value']:.4f}({v['headroom_pct']:+.1f}%)" for k, v in pooled.items())
        print(f"    pooled: {pstr}")
    if failed_fams:
        print(f"    failed_families: {failed_fams}")
    return reward


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, (rc, sel) in CONTROLS.items():
        run_one(name, rc, sel)
