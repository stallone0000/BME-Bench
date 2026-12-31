"""Run all 6 wrong controls (including Round 0 winning strategy & R1 strong competent baseline)
at full 24 streams/regime against the frozen /tests/test.sh."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_control import ENV_DIR, run_control
from test_controls import CTRL3_TRAINER, CTRL3_UTIL


AUTHORING_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-273-acmmm-to-remember-to-adapt-to-pree")

# Control 4: Ultra-strong Round 1 competent baseline (multi-setup bank, DCT tail 3x3 GLS,
# ridge-masked scene-wide subspace, collinear local spike clustering, 0.8*student preemption;
# uses standard median interpolation instead of cross-region factor-model repair,
# single-clip >=5 spike local mode detection without persistent 2-4 spike landmark memory,
# and unadjusted 100*noise gain denominator without 29/k EIV DOF debiasing).
CTRL4_R1_UTIL = """
from scipy.fft import dct

def _clean_and_local(x_raw):
    y = x_raw.reshape(300, 10, 3)
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(y, ((3, 3), (0, 0), (0, 0)), mode='reflect'), 7, axis=0
    )
    med = np.partition(windows, 3, axis=-1)[..., 3]
    diff = y - med
    mask = np.sum(diff * diff, axis=2) > 10.0 ** 2
    clean = y.copy()
    clean[mask] = med[mask]
    # Single-clip collinear local mode clustering (>= 5 spikes)
    modes = np.zeros((10, 30), dtype=np.float64)
    for r in range(8):
        idx = np.where(mask[:, r])[0]
        if len(idx) < 5:
            continue
        z = diff[idx, r]
        z = z[np.sum(z * z, axis=1) > 12.0 ** 2]
        if len(z) < 5:
            continue
        u = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
        dots = np.abs(u @ u.T)
        counts = (dots > 0.985).sum(axis=1)
        best = int(np.argmax(counts))
        if counts[best] >= 5:
            cluster = z[dots[best] > 0.985]
            _, _, vt = np.linalg.svd(cluster, full_matrices=False)
            modes[r, 3 * r : 3 * r + 3] = vt[0]
    return clean.reshape(300, 30), modes.T @ modes


def observations(video, memory):
    x_clean, local_mat = _clean_and_local(np.asarray(video, dtype=np.float64))
    f = dct(x_clean - x_clean.mean(0), axis=0, norm='ortho')
    tail = f[175:]
    cov = (tail.T @ tail / len(tail)) * np.kron(np.eye(10), np.ones((3, 3)))
    bank = memory.setdefault('bank', [])
    def mismatch(item):
        other = item['noise']
        scale = np.sqrt(np.maximum(np.diag(other) + np.diag(cov), 1e-8))
        diff = (cov - other) / np.outer(scale, scale)
        delta = (diff ** 2).sum(1)
        return float(np.sqrt(np.mean(np.minimum(delta, 0.18))))
    best = min(bank, key=mismatch, default=None)
    if best is None or mismatch(best) > 0.285:
        best = dict(noise=cov.copy(), spectra=[])
        bank.append(best)
    hist = best['spectra']
    hist.append(f)
    best['noise'] += (cov - best['noise']) / len(hist)
    return hist, best['noise'], local_mat
"""

CTRL4_R1_TRAINER = """
def _scatter(f, pilot):
    e = np.convolve((f @ pilot) ** 2, [1, 2, 3, 4, 3, 2, 1], mode='same')
    peak = 13 + int(np.argmax(e[13:55]))
    bins = np.arange(len(f))
    away = np.all([np.abs(bins - h * peak) > 4 + 2 * h for h in (1, 2, 3)], axis=0)
    z = f[away]
    return z.T @ z / len(z)


def propose(evidence, student, teacher, memory):
    from scipy.linalg import eigh
    history, noise, local = evidence
    k = len(history)
    prior = np.r_[np.tile([0.4, 1.0, 0.26], 8), np.zeros(6)]
    band = np.vstack([f[13:113] for f in history])
    power = band.T @ band / k
    metric = noise + 0.038 * np.eye(30)

    def shared(cov):
        val, vec = eigh(cov, metric)
        modes = (metric @ vec[:, -4:]) * np.sqrt(np.maximum(val[-4:] - 1.0, 0.0))
        return modes @ modes.T

    quiet = np.vstack([np.vstack((f[:11], f[130:])) for f in history])
    background = shared(quiet.T @ quiet / len(quiet))
    val, vec = eigh(power, metric + 3.0 * background)
    align = np.minimum(np.abs(prior @ vec) / np.maximum(np.linalg.norm(vec, axis=0), 1e-12), 1.0)
    pilot = vec[:, int(np.argmax(val * align ** 2))]
    covs = [_scatter(f, pilot) for f in history]
    cov = sum(covs) / k
    risk = metric + 3.5 * shared(cov) + 75.0 * local
    _, vec = eigh(power, risk)
    w = vec[:, -1]
    w *= np.sign(w @ prior) if (w @ prior) != 0 else 1.0
    energy = float(w @ power @ w)
    # Standard noise subtraction without 29/k DOF EIV debiasing
    background_e = float(w @ noise @ w) * 100.0
    gain = math.sqrt(max((energy - background_e) / 296.0, 0.35 * float(w @ prior) ** 2, 0.1))
    b = w.reshape(10, 3) / gain - 0.8 * student
    nrm = float(np.linalg.norm(b))
    if nrm > 1.99:
        b = b * (1.99 / nrm)
    return b
"""


def main():
    streams = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    out = {}

    # 1. nop
    r1 = run_control("ctrl1_nop", None, None, streams_per_regime=streams)
    out["ctrl1_nop"] = {"reward": r1["reward"], "counts": r1["results"].get("counts")}

    # 2. standalone_bypass
    orig_tr = (ENV_DIR / "trainer.py").read_text()
    bypass_tr = orig_tr.replace("raise NotImplementedError", "return np.zeros((10, 3))")
    bypass_tr = bypass_tr.replace("self.student[i] -=", "# bypassed\n                pass #")
    r2 = run_control(
        "ctrl2_standalone_bypass",
        "def observations(video, memory):\n    return None\n",
        None,
        raw_trainer_override=bypass_tr,
        streams_per_regime=streams,
    )
    out["ctrl2_standalone_bypass"] = {"reward": r2["reward"], "counts": r2["results"].get("counts")}

    # 3. memoryless decoupled
    r3 = run_control("ctrl3_memoryless_decoupled", CTRL3_UTIL, CTRL3_TRAINER, streams_per_regime=streams)
    out["ctrl3_memoryless_decoupled"] = {
        "reward": r3["reward"],
        "counts": r3["results"].get("counts"),
        "pooled": r3["results"].get("metrics", {}).get("pooled"),
        "failed_families": [
            k for k, v in r3["results"].get("families", {}).items() if not v.get("passed", True)
        ],
    }

    # 4. strong competent R1 baseline
    r4 = run_control("ctrl4_strong_competent_r1", CTRL4_R1_UTIL, CTRL4_R1_TRAINER, streams_per_regime=streams)
    out["ctrl4_strong_competent_r1"] = {
        "reward": r4["reward"],
        "counts": r4["results"].get("counts"),
        "pooled": r4["results"].get("metrics", {}).get("pooled"),
        "failed_families": [
            k for k, v in r4["results"].get("families", {}).items() if not v.get("passed", True)
        ],
    }

    # 5. Archived Round 0 winning strategy (gpt-6.2-sol medium R0 winner)
    r0w_dir = AUTHORING_DIR / "a-controls" / "r0_winner"
    if (r0w_dir / "features.py").exists() and (r0w_dir / "update.py").exists():
        r5 = run_control(
            "ctrl5_r0_winner",
            (r0w_dir / "features.py").read_text(),
            (r0w_dir / "update.py").read_text(),
            streams_per_regime=streams,
        )
        out["ctrl5_r0_winner"] = {
            "reward": r5["reward"],
            "counts": r5["results"].get("counts"),
            "pooled": r5["results"].get("metrics", {}).get("pooled"),
            "failed_families": [
                k for k, v in r5["results"].get("families", {}).items() if not v.get("passed", True)
            ],
        }

    # 6. Archived Round 0 oracle
    r0o_dir = AUTHORING_DIR / "a-controls" / "r0_oracle"
    if (r0o_dir / "features.py").exists() and (r0o_dir / "update.py").exists():
        r6 = run_control(
            "ctrl6_r0_oracle",
            (r0o_dir / "features.py").read_text(),
            (r0o_dir / "update.py").read_text(),
            streams_per_regime=streams,
        )
        out["ctrl6_r0_oracle"] = {
            "reward": r6["reward"],
            "counts": r6["results"].get("counts"),
            "pooled": r6["results"].get("metrics", {}).get("pooled"),
            "failed_families": [
                k for k, v in r6["results"].get("families", {}).items() if not v.get("passed", True)
            ],
        }

    out_path = AUTHORING_DIR / "b-controls" / "controls_summary.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("\nALL CONTROLS SUMMARY:\n" + json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
