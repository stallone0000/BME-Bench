"""Control 4 (strong competent baseline): exact Poisson capture MLE + Procrustes/quadratic tether."""
import numpy as np
from scipy.optimize import minimize
from torch import nn
from models.self_attention import SelfAttention


def _cap_nll_grad(rq_flat, q, caps, ref=None, ref_w=0.0):
    rq = rq_flat.reshape(q, 2)
    nll = 0.0
    grad = np.zeros_like(rq)
    dr = rq[:, None, :] - rq[None, :, :]
    d2 = np.sum(dr * dr, axis=-1)
    for cap in caps:
        c = cap["count"]
        eff = cap["efficiency"]
        amb = float(cap["ambient"])
        rate = float(cap["rate"])
        rad2 = float(cap["radius"]) ** 2
        sig = rate * np.outer(eff, eff) * np.exp(-d2 / (2.0 * rad2))
        lam = amb + sig
        np.fill_diagonal(lam, 1.0)
        np.fill_diagonal(sig, 0.0)
        term = lam - c * np.log(lam)
        np.fill_diagonal(term, 0.0)
        nll += 0.5 * np.sum(term)
        coeff = -(1.0 - c / lam) * sig / rad2
        np.fill_diagonal(coeff, 0.0)
        grad += coeff.sum(axis=1, keepdims=True) * rq - coeff @ rq
    if ref is not None and ref_w > 0.0:
        diff = rq - ref
        nll += 0.5 * ref_w * np.sum(diff * diff)
        grad += ref_w * diff
    return float(nll), grad.ravel()


class Model(nn.Module):
    def __init__(self, data):
        super().__init__()
        self.data = data
        self.self_attn = SelfAttention(data)
        self.context = None
        self._r5 = None
        self._r1 = None

    def forward(self, frame):
        feats = self.self_attn.transform_node_features(
            frame.node_features, frame.positions, frame.diffusion_time,
            frame.node_mask.unsqueeze(-1),
        )
        if frame.t == 8:
            self.context = self.self_attn.encode(feats)
            self._r5 = None
            self._r1 = None
        return self.readout(self.context, frame)

    def readout(self, context, frame):
        r8 = context["r8"]
        q = context["q"]
        n_caps = len(frame.captures)
        if n_caps == 0:
            return r8.copy()
        bounds = [(-1.0, 1.0)] * (2 * q)
        if n_caps == 1:
            if self._r5 is None:
                raw = minimize(_cap_nll_grad, r8.ravel(), args=(q, [frame.captures[0]], None, 0.0),
                               method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 70}).x.reshape(q, 2)
                m_raw, m_ref = raw.mean(0), r8.mean(0)
                u, _, vt = np.linalg.svd((raw - m_raw).T @ (r8 - m_ref))
                self._r5 = np.clip((raw - m_raw) @ (u @ vt) + m_ref, -1.0, 1.0)
            return self._r5.copy()
        else:
            if self._r1 is None:
                init = self._r5 if self._r5 is not None else r8
                self._r1 = minimize(_cap_nll_grad, init.ravel(), args=(q, list(frame.captures), r8, 120.0),
                                    method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 90}).x.reshape(q, 2)
                self._r1 = np.clip(self._r1, -1.0, 1.0)
            return self._r1.copy()
