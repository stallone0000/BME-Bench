"""Independent blind grader for sparse ventricular cine reconstruction."""
import ast
import hashlib
import json
import os
import resource
import struct
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch

TESTS_DIR = Path(__file__).resolve().parent
LOCKED_DIR = TESTS_DIR / "_locked_engine"
WORKSPACE_DIR = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

# Load pristine locked engine in parent process (cannot be tampered with by worker)
sys.path.insert(0, str(LOCKED_DIR))
import prior as locked_prior
import sampler as locked_sampler

sys.path.insert(0, str(TESTS_DIR))
import phantom_gen

FROZEN_SHA256 = {
    "prior.py": "aacfe26884e26552a75542fb9d25d7441559dd8e039429e4788b76be54b8f06f",
    "sampler.py": "d78bf0d347bc827de4f814bcf187bbc7d3fb8a85a3e5a3155e1663661afd5fef",
    "filters.bin": "fb365508b0c98561f7040c56ce6f99d1cb9047ece68f4748c98a731cbfd86b65",
    "smoke.py": "0b68c02b33faec93827b317fa5f33403ac2dfab03b9c72cffb5ff9d4f8f150c4",
    "CONTRACT.md": "744199a4def4166f5ba1f365e224c8b467e1091a27a4b6df182951780d6f2acb",
    "LICENSE": "252f895e7986a231ab5c31694c35041f774fcfd88d5967661603f76fb1890a4d",
}

POOLED_CAPS = {
    "anchor": 0.01055,
    "missing": 0.0072,
    "edge": 0.00836,
    "cine": 0.00982,
    "blood": 0.024,
    "area": 5.12,
}

REGIME_CAPS = {
    "anchor": 0.0145,
    "missing": 0.00825,
    "edge": 0.0089,
    "cine": 0.0129,
    "blood": 0.0275,
    "area": 11.55,
}

MAX_MEMORY_MIB = 3072.0
MAX_TIME_SEC = 570.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_ast_strip_method(source: str, class_name: str, method_name: str) -> str:
    tree = ast.parse(source)
    found = 0
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    item.body = [ast.Pass()]
                    found += 1
    if found != 1:
        raise ValueError(f"expected exactly 1 {class_name}.{method_name}, found {found}")
    return ast.dump(tree, include_attributes=False)


def check_integrity():
    cases = []

    # 1. Frozen file SHA-256 checks
    bad_hashes = []
    for fname, expected in FROZEN_SHA256.items():
        p = WORKSPACE_DIR / fname
        if not p.is_file():
            bad_hashes.append(f"{fname}:missing")
        else:
            actual = sha256_file(p)
            if actual != expected:
                bad_hashes.append(f"{fname}:mismatch({actual[:12]})")
    cases.append({
        "name": "frozen_files_sha256",
        "family": "integrity",
        "passed": len(bad_hashes) == 0,
        "detail": "all frozen files intact" if not bad_hashes else "; ".join(bad_hashes),
    })

    # 2. AST checks on models.py and general.py
    for fname, cls_name, meth_name in [
        ("models.py", "Volume", "recover"),
        ("general.py", "CineInterpolator", "forward"),
    ]:
        ok = False
        detail = ""
        try:
            ref_ast = normalize_ast_strip_method((LOCKED_DIR / fname).read_text(encoding="utf-8"), cls_name, meth_name)
            cand_ast = normalize_ast_strip_method((WORKSPACE_DIR / fname).read_text(encoding="utf-8"), cls_name, meth_name)
            ok = (ref_ast == cand_ast)
            detail = "AST matches outside target method body" if ok else "AST modified outside target method body"
        except Exception as exc:
            detail = f"AST parse/check failed: {exc}"
        cases.append({
            "name": f"ast_{fname}",
            "family": "integrity",
            "passed": ok,
            "detail": detail,
        })

    # 3. No compiled extensions or shadowed engine packages in /workspace
    bad_extras = []
    shadow_names = {"prior", "sampler", "models", "general"}
    for root, dirs, files in os.walk(WORKSPACE_DIR):
        rel_root = Path(root).relative_to(WORKSPACE_DIR)
        if rel_root == Path("."):
            for d in dirs:
                if d in shadow_names:
                    bad_extras.append(f"shadow_dir:{d}")
        for f in files:
            if f.endswith((".so", ".pyd", ".dll", ".dylib")):
                bad_extras.append(f"binary_ext:{rel_root / f}")
    cases.append({
        "name": "helper_modules_clean",
        "family": "integrity",
        "passed": len(bad_extras) == 0,
        "detail": "no binary extensions or engine shadowing" if not bad_extras else "; ".join(bad_extras),
    })

    return cases


class WorkerClient:
    def __init__(self, worker_seed: int = 101):
        c2p_r, c2p_w = os.pipe()
        p2c_r, p2c_w = os.pipe()
        os.set_inheritable(p2c_r, True)
        os.set_inheritable(c2p_w, True)

        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["TORCH_NUM_THREADS"] = "2"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["GRADER_RX_FD"] = str(p2c_r)
        env["GRADER_TX_FD"] = str(c2p_w)
        env["WORKER_SEED"] = str(int(worker_seed))

        self.proc = subprocess.Popen(
            [sys.executable, str(TESTS_DIR / "worker.py")],
            pass_fds=(p2c_r, c2p_w),
            env=env,
            cwd=str(WORKSPACE_DIR),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        os.close(p2c_r)
        os.close(c2p_w)
        self.tx = os.fdopen(p2c_w, "wb", buffering=0)
        self.rx = os.fdopen(c2p_r, "rb", buffering=0)

        status, payload = self._recv()
        if status != "READY":
            err = payload.decode("utf-8", errors="replace")
            self.close()
            raise RuntimeError(f"worker failed to start: {err}")

    def _read_exact(self, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = self.rx.read(n - len(buf))
            if not chunk:
                stderr_tail = ""
                try:
                    self.proc.wait(timeout=2)
                    stderr_tail = self.proc.stderr.read().decode("utf-8", errors="replace")[-1000:]
                except Exception:
                    pass
                raise EOFError(f"worker exited unexpectedly: {stderr_tail}")
            buf.extend(chunk)
        return bytes(buf)

    def _send(self, cmd, payload=b""):
        c = cmd.encode("ascii")
        self.tx.write(struct.pack("<II", len(c), len(payload)))
        self.tx.write(c)
        if payload:
            self.tx.write(payload)
        self.tx.flush()

    def _recv(self):
        hdr = self._read_exact(8)
        st_len, p_len = struct.unpack("<II", hdr)
        st = self._read_exact(st_len).decode("ascii")
        payload = self._read_exact(p_len) if p_len else b""
        return st, payload

    def recover(self, k, shot, sigma):
        payload = (
            struct.pack("<d", float(sigma))
            + np.ascontiguousarray(k, dtype=np.complex64).tobytes()
            + np.ascontiguousarray(shot, dtype=np.int64).tobytes()
        )
        self._send("RECOVER", payload)
        st, out = self._recv()
        if st != "OK":
            raise RuntimeError(f"RECOVER error: {out.decode('utf-8', errors='replace')}")
        arr = np.frombuffer(out, dtype=np.float32).reshape(5, 8, 64, 64).copy()
        return torch.from_numpy(arr)

    def init_interp(self):
        self._send("INIT_INTERP")
        st, out = self._recv()
        if st != "OK":
            raise RuntimeError(f"INIT_INTERP error: {out.decode('utf-8', errors='replace')}")

    def interp(self, xt_1, xt_2, level):
        n_int = int(xt_1.shape[2])
        payload = (
            struct.pack("<ii", int(level), n_int)
            + np.ascontiguousarray(xt_1.numpy(), dtype=np.float32).tobytes()
            + np.ascontiguousarray(xt_2.numpy(), dtype=np.float32).tobytes()
        )
        self._send("INTERP", payload)
        st, out = self._recv()
        if st != "OK":
            raise RuntimeError(f"INTERP(level={level}) error: {out.decode('utf-8', errors='replace')}")
        p_nbytes = 8 * n_int * 2 * 64 * 64 * 4
        pair = np.frombuffer(out, dtype=np.float32, count=8 * n_int * 2 * 64 * 64, offset=0).reshape(8 * n_int, 2, 64, 64).copy()
        xt = np.frombuffer(out, dtype=np.float32, count=8 * n_int * 3 * 32 * 32, offset=p_nbytes).reshape(8 * n_int, 3, 32, 32).copy()
        return torch.from_numpy(pair), torch.from_numpy(xt)

    def close(self):
        rss_kb = 0
        try:
            self._send("QUIT")
            st, out = self._recv()
            if st == "OK" and len(out) == 8:
                (rss_kb,) = struct.unpack("<Q", out)
        except Exception:
            pass
        try:
            self.tx.close()
        except Exception:
            pass
        try:
            self.rx.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()
        return rss_kb


class LockedEngine:
    """Pristine parent-side diffusion midpoint generator matching models.py exactly."""
    def __init__(self):
        self.net = locked_prior.frozen()
        self.vae = self.net.codec
        self.scale_factor = 1.0

    def __call__(self, x, t, *args, cond=None, **kwargs):
        return self.net(x, t, cond)

    @torch.no_grad()
    def step_level(self, sa, pair, xt):
        b, c, s, h, w = sa.shape
        cond = dict(c_img=torch.cat([pair[:, 0:1], pair[:, 1:2]], dim=1))
        sampler = locked_sampler.SpacedSampler(locked_prior.BETAS)
        x0_pred = sampler.ddim_sample(
            self,
            "cpu",
            steps=4,
            batch_size=len(xt),
            x_size=xt.shape[1:],
            cond=cond,
            uncond=None,
            cfg_scale=1.0,
            cond_fn=None,
            x_T=xt,
            clip_denoised=False,
            strength=1,
        )
        decoded = self.vae.decode_stage_2_outputs(x0_pred["out"] / self.scale_factor)
        decoded = decoded.view(b, s - 1, c, h, w).transpose(1, 2).clamp(0.0, 1.0)
        heart = []
        for i in range(s - 1):
            heart.append(sa[:, :, i, ...].unsqueeze(2))
            heart.append(decoded[:, :, i, ...].unsqueeze(2))
        heart.append(sa[:, :, -1, ...].unsqueeze(2))
        return torch.cat(heart, dim=2)


def run_exam(worker: WorkerClient, engine: LockedEngine, k, shot, sigma):
    anchors = worker.recover(k, shot, sigma)
    sa = anchors.clone().transpose(0, 1)[:, None]  # (8, 1, 5, 64, 64)
    worker.init_interp()
    for level in (0, 1):
        img1, img2 = sa[:, :, :-1].contiguous(), sa[:, :, 1:].contiguous()
        pair, xt = worker.interp(img1, img2, level)
        sa = engine.step_level(sa, pair, xt)
    dense = sa[:, 0].transpose(0, 1).contiguous()
    if tuple(dense.shape) != (17, 8, 64, 64):
        raise ValueError(f"bad dense shape {tuple(dense.shape)}")
    if not torch.equal(dense[::4], anchors):
        raise ValueError("anchor planes not preserved exactly")
    return dense.numpy()


def score_exam(P: np.ndarray, Q: np.ndarray):
    E = P.astype(np.float64) - Q.astype(np.float64)
    A = [0, 4, 8, 12, 16]
    M = [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15]

    anchor = float(np.sqrt(np.mean(E[A] ** 2)))
    missing = float(np.sqrt(np.mean(E[M] ** 2)))

    dx = E[M, :, :, 1:] - E[M, :, :, :-1]
    dy = E[M, :, 1:, :] - E[M, :, :-1, :]
    edge = float(np.sqrt(0.5 * (np.mean(dx ** 2) + np.mean(dy ** 2))))

    cine_diff = np.roll(E, -1, axis=1) - E
    cine = float(np.sqrt(np.mean(cine_diff ** 2)))

    bp = np.clip((P[M].astype(np.float64) - 0.31) / 0.13, 0.0, 1.0)
    bq = np.clip((Q[M].astype(np.float64) - 0.31) / 0.13, 0.0, 1.0)
    D = bp - bq
    blood = float(np.sqrt(np.mean(D ** 2)))

    quads = [
        D[:, :, 0:32, 0:32],
        D[:, :, 0:32, 32:64],
        D[:, :, 32:64, 0:32],
        D[:, :, 32:64, 32:64],
    ]
    quad_areas = np.stack([3.24 * q.sum(axis=(2, 3)) for q in quads], axis=-1)
    area = float(np.sqrt(np.mean(quad_areas ** 2)))

    return {
        "anchor": anchor,
        "missing": missing,
        "edge": edge,
        "cine": cine,
        "blood": blood,
        "area": area,
    }


def write_results(cases, extra_summary=None):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    families = {}
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1

    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    report = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "families": families,
        "cases": cases,
    }
    if extra_summary:
        report["summary"] = extra_summary

    (LOG_DIR / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
    return reward


def main():
    t0 = time.monotonic()
    torch.set_num_threads(2)

    cases = check_integrity()
    integrity_ok = all(c["passed"] for c in cases)

    engine = LockedEngine()
    worker = None
    worker_rss_kb = 0
    regime_means = {}
    exam_preds = {}
    prediction_hash = hashlib.sha256()
    exam_cache = {}
    interface_errors = []

    replay_keys = ((0, 0), (13, 1))
    if integrity_ok:
        try:
            worker = WorkerClient(worker_seed=101)
        except Exception as exc:
            interface_errors.append(f"worker_start: {exc}")

    if worker is not None:
        try:
            for r_idx, cfg in enumerate(phantom_gen.REGIMES):
                r_name = cfg["name"]
                r_scores = []
                r_err = None
                for e_idx in range(2):
                    _, Q, k, shot, sigma = phantom_gen.generate_exam(r_idx, e_idx)
                    if (r_idx, e_idx) in replay_keys:
                        exam_cache[(r_idx, e_idx)] = (k, shot, sigma)
                    try:
                        P = run_exam(worker, engine, k, shot, sigma)
                        prediction_hash.update(P.tobytes())
                        if (r_idx, e_idx) in replay_keys:
                            exam_preds[(r_idx, e_idx)] = P
                        sc = score_exam(P, Q)
                        r_scores.append(sc)
                    except Exception as exc:
                        r_err = f"exam_{e_idx}: {exc}"
                        interface_errors.append(f"{r_name}_e{e_idx}: {exc}")
                        break

                if r_err is not None or len(r_scores) != 2:
                    for metric, cap in REGIME_CAPS.items():
                        cases.append({
                            "name": f"{r_name}.{metric}",
                            "family": r_name,
                            "passed": False,
                            "value": None,
                            "cap": cap,
                            "detail": r_err or "incomplete regime",
                        })
                else:
                    rm = {m: 0.5 * (r_scores[0][m] + r_scores[1][m]) for m in REGIME_CAPS}
                    regime_means[r_name] = rm
                    for metric, cap in REGIME_CAPS.items():
                        val = rm[metric]
                        cases.append({
                            "name": f"{r_name}.{metric}",
                            "family": r_name,
                            "passed": bool(val <= cap),
                            "value": val,
                            "cap": cap,
                        })
        finally:
            worker_rss_kb = worker.close()
    else:
        for cfg in phantom_gen.REGIMES:
            r_name = cfg["name"]
            for metric, cap in REGIME_CAPS.items():
                cases.append({
                    "name": f"{r_name}.{metric}",
                    "family": r_name,
                    "passed": False,
                    "value": None,
                    "cap": cap,
                    "detail": "skipped due to integrity or worker startup failure",
                })

    # Interface & contract case
    cases.append({
        "name": "output_contracts_and_read_only",
        "family": "interface_and_invariants",
        "passed": integrity_ok and len(interface_errors) == 0 and len(regime_means) == len(phantom_gen.REGIMES),
        "detail": "all exams satisfied strict tensor/range/read-only/anchor contracts"
        if (integrity_ok and not interface_errors and len(regime_means) == len(phantom_gen.REGIMES))
        else "; ".join(interface_errors[:5]) or "incomplete suite",
    })

    # Determinism and cross-exam isolation check in a brand-new worker in reverse order
    det_ok = False
    det_detail = "skipped"
    det_rss_kb = 0
    if integrity_ok and len(exam_preds) == 2:
        w2 = None
        try:
            w2 = WorkerClient(worker_seed=202)
            max_diff = 0.0
            for key in reversed(replay_keys):
                k, shot, sigma = exam_cache[key]
                P2 = run_exam(w2, engine, k, shot, sigma)
                diff = float(np.max(np.abs(P2.astype(np.float64) - exam_preds[key].astype(np.float64))))
                max_diff = max(max_diff, diff)
            det_ok = (max_diff <= 1e-6)
            det_detail = f"reverse-order isolated replay max_abs_diff={max_diff:.3e}"
        except Exception as exc:
            det_detail = f"replay failed: {exc}"
        finally:
            if w2 is not None:
                det_rss_kb = w2.close()
    cases.append({
        "name": "determinism_and_isolation",
        "family": "interface_and_invariants",
        "passed": det_ok,
        "detail": det_detail,
    })

    # Pooled SLA checks across all regimes
    pooled = {}
    if len(regime_means) == len(phantom_gen.REGIMES):
        for metric, cap in POOLED_CAPS.items():
            val = float(np.mean([regime_means[cfg["name"]][metric] for cfg in phantom_gen.REGIMES]))
            pooled[metric] = val
            cases.append({
                "name": f"pooled.{metric}",
                "family": "pooled_sla",
                "passed": bool(val <= cap),
                "value": val,
                "cap": cap,
            })
    else:
        for metric, cap in POOLED_CAPS.items():
            cases.append({
                "name": f"pooled.{metric}",
                "family": "pooled_sla",
                "passed": False,
                "value": None,
                "cap": cap,
                "detail": "incomplete regimes",
            })

    # Resource & runtime budget check
    elapsed = time.monotonic() - t0
    parent_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    total_mem_mib = (parent_rss_kb + max(worker_rss_kb, det_rss_kb)) / 1024.0
    cases.append({
        "name": "resource_and_time_budget",
        "family": "interface_and_invariants",
        "passed": bool(total_mem_mib <= MAX_MEMORY_MIB and elapsed <= MAX_TIME_SEC),
        "detail": f"elapsed={elapsed:.2f}s (cap {MAX_TIME_SEC}s), combined_peak_rss={total_mem_mib:.1f} MiB (cap {MAX_MEMORY_MIB} MiB)",
    })

    summary = {
        "elapsed_sec": round(elapsed, 3),
        "combined_peak_rss_mib": round(total_mem_mib, 2),
        "prediction_sha256": prediction_hash.hexdigest() if pooled else None,
        "pooled": pooled,
        "pooled_caps": POOLED_CAPS,
        "regime_means": regime_means,
        "regime_caps": REGIME_CAPS,
    }
    reward = write_results(cases, summary)
    print(f"Verification complete: reward={reward:.1f} elapsed={elapsed:.2f}s rss={total_mem_mib:.1f}MiB")


if __name__ == "__main__":
    main()
