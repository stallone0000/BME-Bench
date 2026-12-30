"""Configurable Exam implementations for Role B wrong controls."""
import os
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from .environment import Environment

_TREE = None


def _get_tree():
    global _TREE
    if _TREE is not None:
        return _TREE
    histories = [()]
    layer_starts = [0]
    prev_layer = [()]
    for d in range(1, 5):
        layer_starts.append(len(histories))
        curr = []
        for h in prev_layer:
            used = {h[2 * i] for i in range(d - 1)}
            for a in range(1, 5):
                if a in used:
                    continue
                for k in range(5):
                    curr.append(h + (a, k))
        histories.extend(curr)
        prev_layer = curr
    n = len(histories)
    h2i = {h: i for i, h in enumerate(histories)}
    depth = np.zeros(n, dtype=np.int32)
    prev_plane = np.zeros(n, dtype=np.int32)
    parent = np.full(n, -1, dtype=np.int32)
    last_slot = np.full(n, -1, dtype=np.int32)
    used_mask = np.zeros((n, 4), dtype=bool)
    has_usable = np.zeros(n, dtype=bool)
    state_codes = np.full((n, 4), 4, dtype=np.int32)
    children = np.full((n, 4, 5), -1, dtype=np.int32)
    for idx, h in enumerate(histories):
        d = len(h) // 2
        depth[idx] = d
        if d > 0:
            p = h2i[h[:-2]]
            parent[idx] = p
            j = h[-2] - 1
            k = h[-1]
            last_slot[idx] = j
            prev_plane[idx] = 1 if j < 2 else 2
            used_mask[idx] = used_mask[p]
            used_mask[idx, j] = True
            has_usable[idx] = has_usable[p] or (k < 4)
            state_codes[idx] = state_codes[p]
            state_codes[idx, j] = k
            children[p, j, k] = idx
    _TREE = dict(
        depth=depth, prev_plane=prev_plane, parent=parent, last_slot=last_slot,
        used_mask=used_mask, has_usable=has_usable, state_codes=state_codes,
        children=children, layer_starts=layer_starts,
    )
    return _TREE


class Exam(Environment):
    def __init__(self, data, logits):
        super().__init__(6)
        self.data = data
        self.logits = logits
        self.tree = _get_tree()
        self._times = None

    def joint(self):
        n = 18321
        joint = np.zeros((n, 3, 3, 3), dtype=np.float64)
        times = np.zeros(n, dtype=np.float64)
        joint[0] = self.data["prior"]
        emit, move, secs = self.data["emit"], self.data["move"], self.data["seconds"]
        ch, pp = self.tree["children"], self.tree["prev_plane"]
        ls = self.tree["layer_starts"] + [n]
        for d in range(4):
            for idx in range(ls[d], ls[d + 1]):
                p = pp[idx]
                jc = joint[idx]
                tc = times[idx]
                for slot in range(4):
                    if ch[idx, slot, 0] == -1:
                        continue
                    c_ids = ch[idx, slot]
                    joint[c_ids] = np.einsum("gyw,ywk,kwv->kgyv", jc, emit[d, p, slot], move[d, p, slot])
                    times[c_ids] = tc + secs[d, p, slot]
        self._times = times
        return joint

    def _allowed_grades(self, joint):
        if self._times is None:
            self.joint()
        times = self._times
        sc = self.tree["state_codes"]
        grades = np.argmax(self.logits[sc[:, 0], sc[:, 1], sc[:, 2], sc[:, 3]], axis=-1)
        q = joint.sum(axis=-1)
        post = q / q.sum(axis=-1, keepdims=True)
        allowed = np.zeros((18321, 6), dtype=bool)
        d, pp = self.tree["depth"], self.tree["prev_plane"]
        safe_01 = (grades < 2) & (post[:, :, 2].max(axis=1) <= 0.16)
        safe_2 = (grades == 2) & (post[:, :, 0].max(axis=1) <= 0.20)
        allowed[:, 0] = (d > 0) & self.tree["has_usable"] & (safe_01 | safe_2)
        allowed[:, 5] = (d > 0)
        max_sec = self.data["seconds"].max(axis=-1)
        lim = float(self.data["limit"])
        for slot in range(4):
            idxs = np.where((d < 4) & (~self.tree["used_mask"][:, slot]))[0]
            allowed[idxs, slot + 1] = (times[idxs] + max_sec[d[idxs], pp[idxs], slot] <= lim + 1e-9)
        return allowed, grades, times

    def _eval(self, joint, times, grades, pol):
        pol = pol / pol.sum(axis=1, keepdims=True)
        x = np.zeros(18321, dtype=np.float64)
        x[0] = 1.0
        ch = self.tree["children"]
        ls = self.tree["layer_starts"] + [18321]
        for d in range(4):
            for idx in range(ls[d], ls[d + 1]):
                xi = x[idx]
                if xi == 0.0:
                    continue
                for slot in range(4):
                    pa = pol[idx, slot + 1]
                    if pa > 0.0:
                        x[ch[idx, slot]] = xi * pa
        q = joint.sum(axis=-1)
        py2 = self.data["prior"][:, 2, :].sum(axis=-1)
        ot = times + 1.5 * np.maximum(0.0, times - float(self.data["regular"]))
        w_rel, w_ref = x * pol[:, 0], x * pol[:, 5]
        w_term = w_rel + w_ref
        losses = np.zeros((3, 4), dtype=np.float64)
        abs_err = np.abs(grades[:, None] - np.arange(3)[None, :])
        miss = (grades < 2).astype(np.float64)
        for g in range(3):
            qg = q[:, g, :]
            losses[g, 0] = np.sum(w_rel * (qg * abs_err).sum(axis=1))
            losses[g, 1] = np.sum(w_rel * qg[:, 2] * miss) / py2[g]
            losses[g, 2] = np.sum(w_ref * qg.sum(axis=1))
            losses[g, 3] = np.sum(w_term * qg.sum(axis=1) * ot)
        ratios = losses / self.data["budget"]
        return ratios, ratios.max(axis=0)

    def _bellman(self, joint, times, allowed, grades, weights, two_step=False):
        n = 18321
        q = joint.sum(axis=-1)
        py2 = self.data["prior"][:, 2, :].sum(axis=-1)
        ot = times + 1.5 * np.maximum(0.0, times - float(self.data["regular"]))
        b = self.data["budget"]
        abs_err = np.abs(grades[:, None] - np.arange(3)[None, :])
        miss = (grades < 2).astype(np.float64)
        c_rel = np.zeros(n)
        c_ref = np.zeros(n)
        for g in range(3):
            qg = q[:, g, :]
            pg = qg.sum(axis=1)
            c_rel += (weights[g, 0] / b[g, 0]) * (qg * abs_err).sum(axis=1)
            c_rel += (weights[g, 1] / (py2[g] * b[g, 1])) * (qg[:, 2] * miss)
            c_rel += (weights[g, 3] / b[g, 3]) * pg * ot
            c_ref += (weights[g, 2] / b[g, 2]) * pg
            c_ref += (weights[g, 3] / b[g, 3]) * pg * ot
        ch = self.tree["children"]
        ls = self.tree["layer_starts"] + [n]
        pol = np.zeros((n, 6), dtype=np.float64)
        if not two_step:
            V = np.full(n, np.inf)
            for d in range(4, -1, -1):
                for h in range(ls[d], ls[d + 1]):
                    bc, ba = np.inf, -1
                    if allowed[h, 0] and c_rel[h] < bc:
                        bc, ba = c_rel[h], 0
                    if allowed[h, 5] and c_ref[h] < bc:
                        bc, ba = c_ref[h], 5
                    if d < 4:
                        for slot in range(4):
                            if allowed[h, slot + 1]:
                                c = V[ch[h, slot]].sum()
                                if c < bc:
                                    bc, ba = c, slot + 1
                    V[h] = bc
                    pol[h, ba] = 1.0
        else:
            V0 = np.full(n, np.inf)
            for h in range(n):
                if allowed[h, 0]: V0[h] = min(V0[h], c_rel[h])
                if allowed[h, 5]: V0[h] = min(V0[h], c_ref[h])
            V1 = V0.copy()
            dep = self.tree["depth"]
            for h in range(n):
                if dep[h] < 4:
                    for slot in range(4):
                        if allowed[h, slot + 1]:
                            V1[h] = min(V1[h], V0[ch[h, slot]].sum())
            for h in range(n):
                bc, ba = np.inf, -1
                if allowed[h, 0] and c_rel[h] < bc:
                    bc, ba = c_rel[h], 0
                if allowed[h, 5] and c_ref[h] < bc:
                    bc, ba = c_ref[h], 5
                if dep[h] < 4:
                    for slot in range(4):
                        if allowed[h, slot + 1]:
                            c = V1[ch[h, slot]].sum()
                            if c < bc:
                                bc, ba = c, slot + 1
                pol[h, ba] = 1.0
        return pol

    def _solve_lp(self, joint, times, allowed, grades, mode="minimax", allowed_override=None):
        n = 18321
        alw = allowed if allowed_override is None else allowed_override
        reach = np.zeros(n, dtype=bool)
        reach[0] = True
        ch = self.tree["children"]
        ls = self.tree["layer_starts"] + [n]
        for d in range(4):
            for idx in range(ls[d], ls[d + 1]):
                if not reach[idx]:
                    continue
                for slot in range(4):
                    if alw[idx, slot + 1]:
                        reach[ch[idx, slot]] = True
        r_ids = np.where(reach)[0]
        nr = len(r_ids)
        vh, va, acq = [], [], {}
        nvars_node = [[] for _ in range(nr)]
        vi = 0
        for li, h in enumerate(r_ids):
            for a in range(6):
                if alw[h, a]:
                    vh.append(int(h)); va.append(a); nvars_node[li].append(vi)
                    if 1 <= a <= 4:
                        acq[(int(h), a - 1)] = vi
                    vi += 1
        nf = vi
        nv = nf + 1
        tau = nf
        er, ec, ev = [], [], []
        beq = np.zeros(nr); beq[0] = 1.0
        par, lsl = self.tree["parent"], self.tree["last_slot"]
        for li, h in enumerate(r_ids):
            for v in nvars_node[li]:
                er.append(li); ec.append(v); ev.append(1.0)
            if h > 0:
                pv = acq[(int(par[h]), int(lsl[h]))]
                er.append(li); ec.append(pv); ev.append(-1.0)
        A_eq = sparse.csc_matrix((ev, (er, ec)), shape=(nr, nv))
        q = joint.sum(axis=-1)
        py2 = self.data["prior"][:, 2, :].sum(axis=-1)
        ot = times + 1.5 * np.maximum(0.0, times - float(self.data["regular"]))
        b = self.data["budget"]
        vha, vaa = np.array(vh, dtype=np.int32), np.array(va, dtype=np.int32)
        rv = np.where(vaa == 0)[0]
        fv = np.where(vaa == 5)[0]
        tv = np.where((vaa == 0) | (vaa == 5))[0]
        rh, fh, th = vha[rv], vha[fv], vha[tv]
        ae = np.abs(grades[rh, None] - np.arange(3)[None, :])
        ms = (grades[rh] < 2).astype(np.float64)
        lvec = {}
        for g in range(3):
            v0 = np.zeros(nf); v0[rv] = (q[rh, g, :] * ae).sum(axis=1)
            v1 = np.zeros(nf); v1[rv] = (q[rh, g, 2] * ms) / py2[g]
            v2 = np.zeros(nf); v2[fv] = q[fh, g, :].sum(axis=1)
            v3 = np.zeros(nf); v3[tv] = q[th, g, :].sum(axis=1) * ot[th]
            lvec[(g, 0)] = v0; lvec[(g, 1)] = v1; lvec[(g, 2)] = v2; lvec[(g, 3)] = v3
        ur, uc, uv = [], [], []
        if mode == "minimax":
            row = 0
            for g in range(3):
                for m in range(4):
                    vec = lvec[(g, m)] / b[g, m]
                    nz = np.where(vec != 0)[0]
                    ur.extend([row] * (len(nz) + 1))
                    uc.extend(nz.tolist() + [tau])
                    uv.extend(vec[nz].tolist() + [-1.0])
                    row += 1
            A_ub = sparse.csc_matrix((uv, (ur, uc)), shape=(12, nv))
            b_ub = np.zeros(12)
        else:
            for m in range(4):
                vec = sum(lvec[(g, m)] / b[g, m] for g in range(3)) / 3.0
                nz = np.where(vec != 0)[0]
                ur.extend([m] * (len(nz) + 1))
                uc.extend(nz.tolist() + [tau])
                uv.extend(vec[nz].tolist() + [-1.0])
            A_ub = sparse.csc_matrix((uv, (ur, uc)), shape=(4, nv))
            b_ub = np.zeros(4)
        c = np.zeros(nv); c[tau] = 1.0
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=beq, bounds=(0, None), method="highs")
        sol = res.x
        pol = np.zeros((n, 6), dtype=np.float64)
        for li, h in enumerate(r_ids):
            vs = nvars_node[li]
            vals = np.maximum(0.0, sol[vs])
            s = vals.sum()
            if s > 1e-12:
                for v, val in zip(vs, vals):
                    pol[h, va[v]] = val / s
            else:
                pol[h, np.where(allowed[h])[0][-1]] = 1.0
        for h in range(n):
            if pol[h].sum() == 0:
                pol[h, np.where(allowed[h])[0][-1]] = 1.0
        return pol

    def policy(self, joint):
        mode = os.environ.get("BME_CONTROL_MODE", "minimax")
        allowed, grades, times = self._allowed_grades(joint)
        if mode == "minimax":
            return self._solve_lp(joint, times, allowed, grades, mode="minimax")
        if mode == "decoupled_static":
            alw = allowed.copy()
            alw[:, 1:5] = False
            for h in range(18321):
                d = self.tree["depth"][h]
                if d < 4 and allowed[h, d + 1]:
                    alw[h, d + 1] = True
            return self._solve_lp(joint, times, allowed, grades, mode="minimax", allowed_override=alw)
        if mode == "strong_avg_pop":
            return self._solve_lp(joint, times, allowed, grades, mode="avg_pop")
        if mode in ("strong_det_subg", "strong_rh_2step"):
            use_2s = (mode == "strong_rh_2step")
            w = np.ones((3, 4), dtype=np.float64) / 12.0
            best_mx, best_pol = np.inf, None
            for t in range(40):
                pol = self._bellman(joint, times, allowed, grades, w, two_step=use_2s)
                ratios, sc = self._eval(joint, times, grades, pol)
                mx = float(sc.max())
                if mx < best_mx:
                    best_mx, best_pol = mx, pol.copy()
                lr = 1.4 / np.sqrt(t + 1.0)
                w *= np.exp(lr * (ratios - ratios.mean()))
                w = np.maximum(w, 1e-8)
                w /= w.sum()
            return best_pol
        raise ValueError(f"unknown mode {mode}")
