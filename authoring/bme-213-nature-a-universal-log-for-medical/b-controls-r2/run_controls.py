#!/usr/bin/env python3
"""Independent wrong-control suite (4+ controls) for Role B discrimination testing."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-213-nature-a-universal-log-for-medical")
TESTS_DIR = TASK_DIR / "tests"
OUT_DIR = BASE_DIR / "results"
IMAGE = "bmebench-b-bme-213-nature-a-universal-log-for-medical:verify"

COMMON_LINK = '''
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
from scipy.interpolate import BSpline, CubicSpline
import audit

FS = 100
WINDOW_ROWS = 30
N = 3000

def bandpass(sig: np.ndarray, lo: float = 0.5, hi: float = 8.0, fs: int = FS, order: int = 3) -> np.ndarray:
    b, a = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, sig)

def link(log):
    last = log.sort_values("revision").drop_duplicates(["event", "field"], keep="last")
    op = last[last["field"] == "open"].set_index("event")
    rv = last[last["field"] == "review"].set_index("event")
    tbl = pd.DataFrame(
        {
            "alert_dt": pd.to_datetime(op["second"].astype(np.int64), unit="s", utc=True),
            "kind": op["kind"],
            "current_ablett": rv["grade"].astype(np.int64),
            "possible_reason": rv["reason"],
        }
    )
    tbl.index = tbl.index.astype(np.int64)
    return audit.strata(tbl)

def _delay_hold(x, d):
    if d == 0:
        return x.copy()
    out = np.empty_like(x)
    out[:d] = x[0]
    out[d:] = x[:-d]
    return out

def _bspline_basis(n_basis, deg=3):
    n_int = n_basis - deg - 1
    knots = np.concatenate((np.zeros(deg + 1), np.linspace(0, 1, n_int + 2)[1:-1], np.ones(deg + 1)))
    return BSpline.design_matrix(np.linspace(0, 1, N), knots, deg).toarray()
'''

COMMON_DETECT = '''
import numpy as np
from scipy.signal import find_peaks
from waveforms import FS

def detect(sig):
    z = (sig - float(np.mean(sig))) / (float(np.std(sig)) + 1e-12)
    p, _ = find_peaks(z, distance=33, prominence=0.4)
    p = p[(p >= 150) & (p < 2850)].astype(np.int64)
    if len(p) < 4:
        p = np.array([250, 650, 1050, 1450, 1850, 2250, 2650], dtype=np.int64)
    return p
'''

CONTROLS = {
    "ctrl2_motion_blind_bypass": COMMON_LINK + '''
class PPGRecording:
    def __init__(self, samples):
        self.samples = samples
    def recover(self):
        y = self.samples[:, 0].astype(np.float64, copy=True)
        valid = np.isfinite(y)
        idx = np.arange(N)
        if not valid.all():
            y[~valid] = np.interp(idx[~valid], idx[valid], y[valid])
        return bandpass(y)
''',
    "ctrl3_decoupled_static_linear": COMMON_LINK + '''
_B10 = _bspline_basis(10)
class PPGRecording:
    def __init__(self, samples):
        self.samples = samples
    def recover(self):
        y = self.samples[:, 0].astype(np.float64, copy=True)
        m1, m2 = self.samples[:, 1], self.samples[:, 2]
        valid = np.isfinite(y)
        X = np.column_stack([m1, m2, _B10])
        Xv, yv = X[valid], y[valid]
        w = np.linalg.lstsq(Xv, yv, rcond=None)[0]
        res = y - X @ w
        idx = np.arange(N)
        if not valid.all():
            res[~valid] = np.interp(idx[~valid], idx[valid], res[valid])
        return bandpass(res)
''',
    "ctrl4a_strong_static_volterra_fir": COMMON_LINK + '''
_B10 = _bspline_basis(10)
class PPGRecording:
    def __init__(self, samples):
        self.samples = samples
    def recover(self):
        y = self.samples[:, 0].astype(np.float64, copy=True)
        m1, m2 = self.samples[:, 1], self.samples[:, 2]
        valid = np.isfinite(y)
        chans = [m1, m2, m1 * m1, m2 * m2, m1 * m2]
        X = np.hstack([_delay_hold(c, d)[:, None] for c in chans for d in range(11)] + [_B10])
        Xv, yv = X[valid], y[valid]
        w = np.linalg.solve(Xv.T @ Xv + 1e-3 * np.eye(Xv.shape[1]), Xv.T @ yv)
        res = y - X @ w
        idx = np.arange(N)
        if not valid.all():
            res[~valid] = CubicSpline(idx[valid], res[valid])(idx[~valid])
        return bandpass(res)
''',
    "ctrl4b_strong_delayed_tv_ols": COMMON_LINK + '''
_B6 = _bspline_basis(6)
_B7 = _bspline_basis(7)
_B10 = _bspline_basis(10)
class PPGRecording:
    def __init__(self, samples):
        self.samples = samples
    def recover(self):
        y = self.samples[:, 0].astype(np.float64, copy=True)
        m1, m2 = self.samples[:, 1], self.samples[:, 2]
        valid = np.isfinite(y)
        yv = y[valid]
        chans = [m1, m2, m1 * m1, m2 * m2, m1 * m2]
        blocks = [[_delay_hold(chans[k], d)[valid, None] * _B6[valid] for d in range(11)] for k in range(5)]
        Bb = _B10[valid]
        delays = [0, 0, 0, 0, 0]
        for _ in range(2):
            changed = False
            for k in range(5):
                Xo = np.hstack([blocks[j][delays[j]] for j in range(5) if j != k] + [Bb])
                Go = Xo.T @ Xo + 1e-6 * np.eye(Xo.shape[1])
                wo = np.linalg.solve(Go, Xo.T @ yv)
                yp = yv - Xo @ wo
                L = np.linalg.cholesky(Go)
                best_d, best_g = delays[k], -1.0
                for d in range(11):
                    Bk = blocks[k][d]
                    Z = np.linalg.solve(L, Xo.T @ Bk)
                    S = Bk.T @ Bk - Z.T @ Z + 1e-6 * np.eye(Bk.shape[1])
                    rhs = Bk.T @ yp
                    wk = np.linalg.solve(S, rhs)
                    g = float(np.dot(rhs, wk))
                    if g > best_g:
                        best_g, best_d = g, d
                if best_d != delays[k]:
                    delays[k] = best_d
                    changed = True
            if not changed:
                break
        X = np.hstack([_delay_hold(chans[k], delays[k])[:, None] * _B7 for k in range(5)] + [_B10])
        Xv = X[valid]
        w = np.linalg.solve(Xv.T @ Xv + 1e-4 * np.eye(Xv.shape[1]), Xv.T @ yv)
        res = y - X @ w
        idx = np.arange(N)
        if not valid.all():
            res[~valid] = CubicSpline(idx[valid], res[valid])(idx[~valid])
        return bandpass(res)
''',
    "ctrl4c_strong_zerolag_whitened_tv": COMMON_LINK + '''
_B7 = _bspline_basis(7)
_B10 = _bspline_basis(10)
class PPGRecording:
    def __init__(self, samples):
        self.samples = samples
    def recover(self):
        y = self.samples[:, 0].astype(np.float64, copy=True)
        m1, m2 = self.samples[:, 1], self.samples[:, 2]
        valid = np.isfinite(y)
        yv = y[valid]
        idx = np.arange(N)
        chans = [m1, m2, m1 * m1, m2 * m2, m1 * m2]
        # Zero-lag time-varying quadratic WITH spectral whitening (ignores independent delays 0..10)
        X = np.hstack([c[:, None] * _B7 for c in chans] + [_B10])
        Xv = X[valid]
        w = np.linalg.solve(Xv.T @ Xv + 1e-4 * np.eye(Xv.shape[1]), Xv.T @ yv)
        res = np.empty(N, dtype=np.float64)
        res[valid] = yv - Xv @ w
        if not valid.all():
            res[~valid] = CubicSpline(idx[valid], res[valid])(idx[~valid])
        for _ in range(3):
            R = np.fft.rfft(res)
            psd = np.convolve(np.abs(R) ** 2, np.ones(7) / 7.0, mode="same") + 1e-4 * np.mean(np.abs(R) ** 2)
            wf = 1.0 / np.sqrt(psd)
            sc = np.full(len(wf), 2.0); sc[0] = 1.0; sc[-1] = 1.0
            y_imp = y.copy()
            if not valid.all():
                y_imp[~valid] = (X[~valid] @ w) + res[~valid]
            Yw = np.fft.rfft(y_imp) * wf
            Xw = np.fft.rfft(X, axis=0) * wf[:, None]
            w = np.linalg.solve(np.real((Xw.conj().T * sc) @ Xw) + 1e-5 * np.eye(X.shape[1]), np.real((Xw.conj().T * sc) @ Yw))
            res[valid] = yv - Xv @ w
            if not valid.all():
                res[~valid] = CubicSpline(idx[valid], res[valid])(idx[~valid])
        return bandpass(res)
''',
    "ctrl4d_strong_1pass_curvature": COMMON_LINK + '''
from threadpoolctl import threadpool_limits
_local_blas = threadpool_limits(limits=1, user_api="blas")
_t = np.arange(N)
_gain = np.polynomial.legendre.legvander(2 * _t / N - 1, 5).T
_history = np.maximum(0, _t[None, :] - np.arange(11)[:, None])

def _curv(trace):
    return trace[..., :-4] + trace[..., 4:] - 2 * trace[..., 2:-2]

def _fit(design, target):
    gram = design @ design.T
    gram.flat[::len(gram) + 1] += 1e-6
    return np.linalg.solve(gram, design @ target)

class PPGRecording:
    def __init__(self, samples):
        self.samples = samples
    def recover(self):
        raw, x, y = self.samples.T
        obs = np.isfinite(raw)
        r0 = np.where(obs, raw, 0.0)
        r0 = r0 / (float(np.max(np.abs(r0))) + 1e-12)
        ch = np.array([x, y, x * x, y * y, x * y])
        ch -= ch.mean(axis=1, keepdims=True)
        bank = ch[:, _history]
        valid = np.lib.stride_tricks.sliding_window_view(obs, 5).all(axis=1)
        target = _curv(r0) * valid
        slopes = _curv(bank)[:, :, ::2] * valid[::2]
        cands = slopes[:, :, None, :] * _gain[:, 2:-2:2]
        grams = cands @ cands.swapaxes(-1, -2) + 1e-6 * np.eye(len(_gain))
        parts = np.zeros((len(bank), len(target[::2])))
        resid = target[::2]
        delays = np.full(len(bank), -1)
        for _ in range(6):
            prev = delays.copy()
            for j in range(len(bank)):
                cur = resid + parts[j]
                rhs = cands[j] @ cur
                coeff = np.linalg.solve(grams[j], rhs[..., None])[..., 0]
                d = int(np.argmax(np.sum(rhs * coeff, axis=1)))
                delays[j] = d
                parts[j] = coeff[d] @ cands[j, d]
                resid = cur - parts[j]
            if np.array_equal(delays, prev):
                break
            chosen = cands[np.arange(len(bank)), delays]
            beta = _fit(chosen.reshape(-1, chosen.shape[-1]), target[::2])
            parts = np.einsum("ij,ijk->ik", beta.reshape(len(bank), -1), chosen)
            resid = target[::2] - parts.sum(axis=0)
        picked = bank[np.arange(len(bank)), delays]
        mot = (picked[:, None, :] * _gain).reshape(-1, N)
        des = _curv(mot) * valid
        corr = r0 - _fit(des, target) @ mot
        filled = np.interp(_t, _t[obs], corr[obs])
        return bandpass(filled)
''',
}


def run_one(name: str, wf_src: str | None, tamper_replay: bool = False) -> dict:
    out_sub = OUT_DIR / name
    out_sub.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        cmd = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{out_sub}:/logs/verifier",
        ]
        if tamper_replay:
            (td_p / "replay.py").write_text("# tampered\nimport sys\n", encoding="utf-8")
            cmd += ["-v", f"{td_p / 'replay.py'}:/workspace/replay.py:ro"]
        if wf_src is not None:
            (td_p / "waveforms.py").write_text(wf_src, encoding="utf-8")
            (td_p / "beat_overlay.py").write_text(COMMON_DETECT, encoding="utf-8")
            cmd += [
                "-v", f"{td_p / 'waveforms.py'}:/workspace/waveforms.py:ro",
                "-v", f"{td_p / 'beat_overlay.py'}:/workspace/beat_overlay.py:ro",
            ]
        cmd += [IMAGE, "bash", "/tests/test.sh"]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=660)
        res_path = out_sub / "results.json"
        rew_path = out_sub / "reward.txt"
        reward = float(rew_path.read_text().strip()) if rew_path.exists() else -1.0
        res = json.loads(res_path.read_text()) if res_path.exists() else {}
        print(f"[{name}] rc={proc.returncode} reward={reward} counts={res.get('counts')} pooled={res.get('pooled_metrics')} timing={res.get('timing_sec')}")
        return {"name": name, "reward": reward, "counts": res.get("counts"), "pooled": res.get("pooled_metrics"), "timing": res.get("timing_sec"), "abort": res.get("abort_reason")}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_names = ["ctrl1_nop", "ctrl2b_tamper_replay"] + list(CONTROLS.keys())
    selected = sys.argv[1:] if len(sys.argv) > 1 else all_names
    summary = []
    for name in selected:
        if name == "ctrl1_nop":
            summary.append(run_one(name, None))
        elif name == "ctrl2b_tamper_replay":
            summary.append(run_one(name, None, tamper_replay=True))
        else:
            summary.append(run_one(name, CONTROLS[name]))
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
