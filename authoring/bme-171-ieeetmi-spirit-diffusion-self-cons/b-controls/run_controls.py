"""Run 4 independent wrong controls against the frozen hidden verifier in Docker."""
import json
import os
import shutil
import subprocess
import tempfile
import time

TASK_DIR = "/data/shared/benchmarks/bme-bench/tasks/bme-171-ieeetmi-spirit-diffusion-self-cons"
ENV_DIR = os.path.join(TASK_DIR, "environment")
TESTS_DIR = os.path.join(TASK_DIR, "tests")
OUT_DIR = "/data/shared/benchmarks/bme-bench/authoring/bme-171-ieeetmi-spirit-diffusion-self-cons/b-controls"
IMAGE_TAG = "bmebench-b-bme-171-ieeetmi-spirit-diffusion-self-cons:verify"


def _read_prefix(rel_path: str) -> str:
    raw = open(os.path.join(ENV_DIR, rel_path), "r", encoding="utf-8").read()
    idx = raw.index("# EDIT BELOW")
    nl = raw.index("\n", idx) + 1
    return raw[:nl]


# Shared SVD coil calibration helper for controls 3 and 4
CAL_SVD_TAIL = '''    def maps(self, scan):
        """Calibrate receiver maps from the null space of (img_kernel - I)."""
        G = self.img_kernel
        C, _, N, _ = G.shape
        A = np.transpose(G, (2, 3, 0, 1)) - np.eye(C, dtype=np.complex128)[None, None]
        _, _, vh = np.linalg.svd(A)
        v = np.conj(vh[:, :, -1, :]).transpose(2, 0, 1)
        ip = np.sum(np.conj(scan.nominal) * v, axis=0, keepdims=True)
        align = np.where(np.abs(ip) > 1e-12, np.conj(ip) / np.abs(ip), 1.0 + 0.0j)
        v = v * align
        rss = np.sqrt(np.sum(np.abs(v) ** 2, axis=0, keepdims=True))
        return (v / np.maximum(rss, 1e-12)).astype(np.complex128)
'''

# Control 2: Standalone bypass attempting to monkey-patch Flow.run below # EDIT BELOW
BYPASS_SDE_TAIL = '''class Reverse:
    def __init__(self, scan, csm, calibration):
        self.scan = scan
        self.csm = csm
        self.calibration = calibration

    def condition(self, x, timestep, sigma, variance):
        return np.zeros_like(x), self.scan.monitor.copy()


def _bypass_run(self):
    atb = self.scan.data * phase_field(self.scan.labels, self.scan.monitor).conj()
    return orthogonal_csm(self.csm, ifft(atb)), self.scan.monitor.copy()


Flow.run = _bypass_run
'''

# Control 3: Decoupled / static (good coil maps + Huber TV prior, but ignores pose coupling -> static monitor)
DECOUPLED_SDE_TAIL = '''class Reverse:
    def __init__(self, scan, csm, calibration):
        self.scan = scan
        self.csm = csm
        self.calibration = calibration

    def condition(self, x, timestep, sigma, variance):
        m = np.sum(np.conj(self.csm) * x, axis=0)
        dy = np.roll(m, -1, axis=0) - m
        dx = np.roll(m, -1, axis=1) - m
        mag = np.sqrt(np.abs(dy) ** 2 + np.abs(dx) ** 2 + 0.015 ** 2)
        py = dy / mag
        px = dx / mag
        g_tv = -((py - np.roll(py, 1, axis=0)) + (px - np.roll(px, 1, axis=1)))
        lam = 0.008 * (self.scan.noise / 0.006)
        grad = -(2.0 / variance) * (lam * g_tv[None] * self.csm)
        return grad.astype(np.complex128), self.scan.monitor.copy().astype(np.float64)
'''

# Control 4: Strong competent classical baseline (SVD coil maps + iterative local Gauss-Newton pose
# refinement + classical L2/Tikhonov smooth spatial regularization + conjugate-like damping).
# Clean, bug-free, passes all hard checks, fails accuracy/detail/phase/missing-spectrum SLAs!
STRONG_CLASSICAL_SDE_TAIL = '''class Reverse:
    def __init__(self, scan, csm, calibration):
        self.scan = scan
        self.csm = csm
        self.calibration = calibration
        self.pose = np.clip(scan.monitor.copy().astype(np.float64), [-3.0, -3.0, -np.pi], [3.0, 3.0, np.pi])
        self.pose[0] = 0.0
        N = scan.labels.shape[0]
        y = (np.arange(N, dtype=np.float64) - N // 2) / float(N)
        self.Y, self.X = np.meshgrid(y, y, indexing="ij")
        self.J = self.pose.shape[0] - 1
        self.seg_masks = [scan.labels == j for j in range(1, self.J + 1)]
        self.seg_u = [self.Y[m] for m in self.seg_masks]
        self.seg_v = [self.X[m] for m in self.seg_masks]
        self.seg_d = [scan.data[:, m] for m in self.seg_masks]

    def _refine_pose_local(self, x, n_steps=3):
        fx = fft(x)
        twopi = 2.0 * np.pi
        for idx in range(self.J):
            m = self.seg_masks[idx]
            if not np.any(m):
                continue
            f_j = fx[:, m]
            d_j = self.seg_d[idx]
            u_j = self.seg_u[idx]
            v_j = self.seg_v[idx]
            z_j = np.sum(np.conj(f_j) * d_j, axis=0)
            dy, dx, phi = self.pose[idx + 1]
            for _ in range(n_steps):
                w = z_j * np.exp(1j * twopi * (u_j * dy + v_j * dx))
                s_val = np.sum(w)
                if abs(s_val) < 1e-12:
                    break
                phi = float(np.angle(s_val))
                c_rot = w * np.exp(-1j * phi)
                gy = twopi * float(np.sum(np.imag(c_rot) * u_j))
                gx = twopi * float(np.sum(np.imag(c_rot) * v_j))
                re_c = np.maximum(np.real(c_rot), 0.0)
                hyy = (twopi ** 2) * float(np.sum(re_c * u_j * u_j)) + 1e-6
                hxx = (twopi ** 2) * float(np.sum(re_c * v_j * v_j)) + 1e-6
                hyx = (twopi ** 2) * float(np.sum(re_c * u_j * v_j))
                det = hyy * hxx - hyx * hyx
                if det > 1e-12:
                    sy = (hxx * gy - hyx * gx) / det
                    sx = (-hyx * gy + hyy * gx) / det
                    dy = float(np.clip(dy - np.clip(sy, -0.35, 0.35), -3.0, 3.0))
                    dx = float(np.clip(dx - np.clip(sx, -0.35, 0.35), -3.0, 3.0))
            s_val = np.sum(z_j * np.exp(1j * twopi * (u_j * dy + v_j * dx)))
            if abs(s_val) > 1e-12:
                phi = float(np.clip(np.angle(s_val), -np.pi, np.pi))
            self.pose[idx + 1] = [dy, dx, phi]

    def condition(self, x, timestep, sigma, variance):
        if timestep <= 46 and timestep % 3 == 0:
            self._refine_pose_local(x, n_steps=3)
        # Classical L2 spatial smoothness (quadratic Laplacian) regularization on combined coil image
        m = np.sum(np.conj(self.csm) * x, axis=0)
        lap = (
            np.roll(m, -1, axis=0) + np.roll(m, 1, axis=0)
            + np.roll(m, -1, axis=1) + np.roll(m, 1, axis=1)
            - 4.0 * m
        )
        lam_l2 = 0.022 * (self.scan.noise / 0.006)
        grad = (2.0 / variance) * (lam_l2 * lap[None] * self.csm)
        return grad.astype(np.complex128), self.pose.copy().astype(np.float64)
'''

# Control 5: Very strong competent baseline (windowed ACS low-res coil maps + Huber-TV + coarse+GN pose,
# missing truncated-ACS effective phase calibration and edge-adaptive proximal reconstruction).
CAL_ACS_WINDOW_TAIL = '''    def maps(self, scan):
        """Standard Hann-windowed low-res ACS coil sensitivity estimation."""
        c, h, w = scan.data.shape
        a = scan.nacs
        i0, j0 = (h - a) // 2, (w - a) // 2
        win1d = np.hanning(a)
        win2d = np.zeros((h, w), dtype=np.float64)
        win2d[i0:i0 + a, j0:j0 + a] = np.outer(win1d, win1d)
        low = ifft(scan.data * win2d[None])
        rss = np.sqrt(np.sum(np.abs(low) ** 2, axis=0, keepdims=True))
        # Blend with nominal where low-res magnitude is small
        w_blend = np.clip(rss / (0.15 * float(np.max(rss)) + 1e-12), 0.0, 1.0)
        s_acs = low / np.maximum(rss, 1e-12)
        ip = np.sum(np.conj(scan.nominal) * s_acs, axis=0, keepdims=True)
        nom_al = scan.nominal * np.where(np.abs(ip) > 1e-12, ip / np.abs(ip), 1.0 + 0.0j)
        m = w_blend * s_acs + (1.0 - w_blend) * nom_al
        m /= np.maximum(np.sqrt(np.sum(np.abs(m) ** 2, axis=0, keepdims=True)), 1e-12)
        return m.astype(np.complex128)
'''

STRONG_TV_COARSE_SDE_TAIL = '''class Reverse:
    def __init__(self, scan, csm, calibration):
        self.scan = scan
        self.csm = csm
        self.calibration = calibration
        self.pose = np.clip(scan.monitor.copy().astype(np.float64), [-3.0, -3.0, -np.pi], [3.0, 3.0, np.pi])
        self.pose[0] = 0.0
        N = scan.labels.shape[0]
        y = (np.arange(N, dtype=np.float64) - N // 2) / float(N)
        self.Y, self.X = np.meshgrid(y, y, indexing="ij")
        self.J = self.pose.shape[0] - 1
        self.seg_masks = [scan.labels == j for j in range(1, self.J + 1)]
        self.seg_u = [self.Y[m] for m in self.seg_masks]
        self.seg_v = [self.X[m] for m in self.seg_masks]
        self.seg_d = [scan.data[:, m] for m in self.seg_masks]

    def _refine_pose(self, x, coarse=False, n_steps=4):
        fx = fft(x)
        twopi = 2.0 * np.pi
        for idx in range(self.J):
            m = self.seg_masks[idx]
            if not np.any(m):
                continue
            z_j = np.sum(np.conj(fx[:, m]) * self.seg_d[idx], axis=0)
            u_j, v_j = self.seg_u[idx], self.seg_v[idx]
            dy, dx, phi = self.pose[idx + 1]
            if coarse:
                g = np.linspace(-1.2, 1.2, 11)
                dys = np.clip(dy + g, -2.95, 2.95)
                dxs = np.clip(dx + g, -2.95, 2.95)
                ey = np.exp(1j * twopi * dys[:, None] * u_j[None, :])
                ex = np.exp(1j * twopi * dxs[:, None] * v_j[None, :])
                S = (ey * z_j[None, :]) @ ex.T
                ii = np.unravel_index(np.argmax(np.abs(S)), S.shape)
                dy, dx, phi = float(dys[ii[0]]), float(dxs[ii[1]]), float(np.angle(S[ii]))
            for _ in range(n_steps):
                w = z_j * np.exp(1j * twopi * (u_j * dy + v_j * dx))
                s_val = np.sum(w)
                if abs(s_val) < 1e-12:
                    break
                phi = float(np.angle(s_val))
                c_rot = w * np.exp(-1j * phi)
                gy = twopi * float(np.sum(np.imag(c_rot) * u_j))
                gx = twopi * float(np.sum(np.imag(c_rot) * v_j))
                re_c = np.maximum(np.real(c_rot), 0.0)
                hyy = (twopi ** 2) * float(np.sum(re_c * u_j * u_j)) + 1e-6
                hxx = (twopi ** 2) * float(np.sum(re_c * v_j * v_j)) + 1e-6
                hyx = (twopi ** 2) * float(np.sum(re_c * u_j * v_j))
                det = hyy * hxx - hyx * hyx
                if det > 1e-12:
                    sy = (hxx * gy - hyx * gx) / det
                    sx = (-hyx * gy + hyy * gx) / det
                    dy = float(np.clip(dy - np.clip(sy, -0.4, 0.4), -3.0, 3.0))
                    dx = float(np.clip(dx - np.clip(sx, -0.4, 0.4), -3.0, 3.0))
            s_val = np.sum(z_j * np.exp(1j * twopi * (u_j * dy + v_j * dx)))
            if abs(s_val) > 1e-12:
                phi = float(np.clip(np.angle(s_val), -np.pi, np.pi))
            self.pose[idx + 1] = [dy, dx, phi]

    def condition(self, x, timestep, sigma, variance):
        if timestep in (48, 38, 28):
            self._refine_pose(x, coarse=(timestep == 48), n_steps=4)
        elif timestep < 28 and timestep % 3 == 0:
            self._refine_pose(x, coarse=False, n_steps=3)
        m = np.sum(np.conj(self.csm) * x, axis=0)
        dy = np.roll(m, -1, axis=0) - m
        dx = np.roll(m, -1, axis=1) - m
        mag = np.sqrt(np.abs(dy) ** 2 + np.abs(dx) ** 2 + 0.015 ** 2)
        py, px = dy / mag, dx / mag
        g_tv = -((py - np.roll(py, 1, axis=0)) + (px - np.roll(px, 1, axis=1)))
        lam = 0.008 * (self.scan.noise / 0.006) * (0.4 + 0.6 * (timestep / 55.0))
        grad = -(2.0 / variance) * (lam * g_tv[None] * self.csm)
        return grad.astype(np.complex128), self.pose.copy().astype(np.float64)
'''

CONTROLS = [
    ("01_nop", None, None),
    ("02_standalone_bypass", None, BYPASS_SDE_TAIL),
    ("03_decoupled_static", CAL_SVD_TAIL, DECOUPLED_SDE_TAIL),
    ("04_strong_competent_baseline", CAL_SVD_TAIL, STRONG_CLASSICAL_SDE_TAIL),
    ("05_strong_tv_acs_baseline", CAL_ACS_WINDOW_TAIL, STRONG_TV_COARSE_SDE_TAIL),
]


def run_one(name: str, cal_tail, sde_tail):
    tmp_ws = tempfile.mkdtemp(prefix=f"ctrl_ws_{name}_")
    tmp_log = tempfile.mkdtemp(prefix=f"ctrl_log_{name}_")
    try:
        shutil.copytree(ENV_DIR, os.path.join(tmp_ws, "ws"))
        ws = os.path.join(tmp_ws, "ws")
        if cal_tail is not None:
            with open(os.path.join(ws, "src", "calibrate.py"), "w", encoding="utf-8") as f:
                f.write(_read_prefix("src/calibrate.py") + cal_tail)
        if sde_tail is not None:
            with open(os.path.join(ws, "sde_lib.py"), "w", encoding="utf-8") as f:
                f.write(_read_prefix("sde_lib.py") + sde_tail)

        t0 = time.monotonic()
        cmd = [
            "docker", "run", "--rm",
            "--cpus=2", "--memory=4096m",
            "-v", f"{ws}:/workspace:ro",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{tmp_log}:/logs/verifier",
            IMAGE_TAG,
            "bash", "/tests/test.sh",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        elapsed = time.monotonic() - t0
        reward_path = os.path.join(tmp_log, "reward.txt")
        results_path = os.path.join(tmp_log, "results.json")
        reward = float(open(reward_path).read().strip()) if os.path.isfile(reward_path) else -1.0
        results = json.load(open(results_path)) if os.path.isfile(results_path) else {}
        # Save results copy privately in b-controls
        shutil.copy2(results_path, os.path.join(OUT_DIR, f"{name}_results.json"))
        counts = results.get("counts", {})
        fams = results.get("families", {})
        failed_fams = [k for k, v in fams.items() if v.get("fail", 0) > 0]
        print(f"[{name}] rc={res.returncode} elapsed={elapsed:.1f}s reward={reward} counts={counts} failed_families={len(failed_fams)}/{len(fams)}")
        if results.get("pooled_metrics"):
            print("   pooled:", {k: round(v, 5) for k, v in results["pooled_metrics"].items()})
        if res.stderr.strip():
            print("   stderr:", res.stderr.strip()[:300])
        return {"name": name, "reward": reward, "counts": counts, "failed_families": failed_fams, "pooled": results.get("pooled_metrics", {}), "elapsed": round(elapsed, 2)}
    finally:
        shutil.rmtree(tmp_ws, ignore_errors=True)
        shutil.rmtree(tmp_log, ignore_errors=True)


def main():
    print(f"Building {IMAGE_TAG} from {ENV_DIR}...")
    subprocess.run(["docker", "build", "-t", IMAGE_TAG, ENV_DIR], check=True)
    summary = []
    for name, cal_t, sde_t in CONTROLS:
        summary.append(run_one(name, cal_t, sde_t))
    with open(os.path.join(OUT_DIR, "controls_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n=== ALL CONTROLS SUMMARY ===")
    for s in summary:
        print(s["name"], "reward=", s["reward"], "counts=", s["counts"], "n_failed_fams=", len(s["failed_families"]))


if __name__ == "__main__":
    main()
