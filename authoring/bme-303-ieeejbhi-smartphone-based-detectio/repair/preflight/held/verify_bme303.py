"""Blind independent verifier for BME-303 strictly derived from CONTRACT.md."""

import ast
import hashlib
import importlib.util
import json
import os
import select
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
import numpy as np

from synth_suite import REGIMES, generate_boundary_clip, generate_clip

# Exact SHA-256 hashes of immutable starter files (verified against both /opt/reference and /workspace)
IMMUTABLE_REF_HASHES = {
    "pipeline.py": "81ac5cf02c75fa219f145efec30d5ba5d40f987c310eef56a641b2d88a8850ef",
    "util/utils.py": "4dbe968c89b14e97f90a94c2f3a02572ad6584a597130a2e782662a3e856dfd6",
    "util/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "models/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "util/dataset.py": "f6a40faf00697f8c2ab95c5d465e0235d1919eeafb9e825678b2fabfed6ae57a",
    "models/ast_ftms.py": "f4d5c2ebb89b773dc1a00f5dff587364321b0b3ee969306dde56fed492db2ece",
}

FIXED_WORKSPACE_FILES = (
    "pipeline.py",
    "util/utils.py",
    "util/__init__.py",
    "models/__init__.py",
)

POOLED_CEILINGS = {
    "wheeze_preservation": 0.0252,
    "crackle_preservation": 0.0278,
    "interference_rejection": 0.0586,
    "quiet_fidelity": 0.0110,
    "spectral_offset": 0.0610,
    "modulation_error": 0.0415,
}

REGIME_CEILINGS = {
    "wheeze_preservation": 0.0550,
    "crackle_preservation": 0.0600,
    "interference_rejection": 0.0910,
    "quiet_fidelity": 0.0141,
    "spectral_offset": 0.1010,
    "modulation_error": 0.0585,
}

METRIC_ORDER = (
    "wheeze_preservation",
    "crackle_preservation",
    "interference_rejection",
    "quiet_fidelity",
    "spectral_offset",
    "modulation_error",
)

MAX_RSS_MIB = 3072.0
NORM_RATIO_LOW = 0.70
NORM_RATIO_HIGH = 1.30
PER_CLIP_TIMEOUT_SEC = 30.0
WORKER_STARTUP_TIMEOUT_SEC = 30.0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _strip_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[1:]
    return body


def _find_class(tree: ast.Module, class_name: str) -> ast.ClassDef | None:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return node
    return None


def _class_methods(cls_node: ast.ClassDef) -> dict[str, ast.FunctionDef]:
    methods = {}
    for node in cls_node.body:
        if isinstance(node, ast.FunctionDef):
            methods[node.name] = node
    return methods


def check_integrity_and_contract() -> list[dict]:
    """Check /opt/reference hashes, fixed /workspace files, and AST edit contracts."""
    cases = []
    ref_root = Path("/opt/reference")
    ws_root = Path("/workspace")

    # 1. Verify /opt/reference hashes
    ref_mismatches = []
    for rel, expected in IMMUTABLE_REF_HASHES.items():
        p = ref_root / rel
        if not p.is_file():
            ref_mismatches.append(f"missing {rel}")
        else:
            actual = _sha256_file(p)
            if actual != expected:
                ref_mismatches.append(f"hash mismatch {rel}: {actual[:12]} != {expected[:12]}")
    cases.append({
        "id": "ref_hashes_intact",
        "family": "integrity_and_contract",
        "passed": len(ref_mismatches) == 0,
        "detail": "OK" if not ref_mismatches else "; ".join(ref_mismatches),
    })

    # 2. Verify fixed files in /workspace are unchanged
    fixed_mismatches = []
    for rel in FIXED_WORKSPACE_FILES:
        p = ws_root / rel
        if not p.is_file():
            fixed_mismatches.append(f"missing {rel}")
        else:
            actual = _sha256_file(p)
            if actual != IMMUTABLE_REF_HASHES[rel]:
                fixed_mismatches.append(f"modified {rel}")
    cases.append({
        "id": "fixed_files_unchanged",
        "family": "integrity_and_contract",
        "passed": len(fixed_mismatches) == 0,
        "detail": "OK" if not fixed_mismatches else "; ".join(fixed_mismatches),
    })

    # 3 & 4. AST checks for util/dataset.py and models/ast_ftms.py
    ast_specs = [
        (
            "dataset_ast_contract",
            "util/dataset.py",
            "Recording",
            ("resample_audio", "butter_lowpass_filter", "align"),
            "recover",
        ),
        (
            "ast_ftms_ast_contract",
            "models/ast_ftms.py",
            "FrequencyTransfer",
            ("__init__", "forward"),
            "estimate",
        ),
    ]

    for case_id, rel, cls_name, intact_methods, target_method in ast_specs:
        errs = []
        try:
            ref_tree = ast.parse((ref_root / rel).read_text(encoding="utf-8"))
            ws_tree = ast.parse((ws_root / rel).read_text(encoding="utf-8"))
            ref_cls = _find_class(ref_tree, cls_name)
            ws_cls = _find_class(ws_tree, cls_name)
            if ref_cls is None or ws_cls is None:
                errs.append(f"Class {cls_name} missing")
            else:
                if [ast.dump(b) for b in ref_cls.bases] != [ast.dump(b) for b in ws_cls.bases]:
                    errs.append(f"Class {cls_name} inheritance changed")
                ref_m = _class_methods(ref_cls)
                ws_m = _class_methods(ws_cls)
                for mname in intact_methods:
                    if mname not in ws_m:
                        errs.append(f"Missing existing method {cls_name}.{mname}")
                    else:
                        if ast.dump(ref_m[mname].args) != ast.dump(ws_m[mname].args):
                            errs.append(f"Signature changed for {cls_name}.{mname}")
                        if ast.dump(ref_m[mname]) != ast.dump(ws_m[mname]):
                            errs.append(f"Body changed for intact method {cls_name}.{mname}")
                if target_method not in ws_m:
                    errs.append(f"Missing target method {cls_name}.{target_method}")
                else:
                    if ast.dump(ref_m[target_method].args) != ast.dump(ws_m[target_method].args):
                        errs.append(f"Signature changed for {cls_name}.{target_method}")
                    ref_exec = [ast.dump(s) for s in _strip_docstring(ref_m[target_method].body)]
                    ws_exec = [ast.dump(s) for s in _strip_docstring(ws_m[target_method].body)]
                    if ref_exec == ws_exec:
                        errs.append(f"Executable AST unchanged for {cls_name}.{target_method}")
        except Exception as exc:
            errs.append(f"AST parse error: {exc}")

        cases.append({
            "id": case_id,
            "family": "integrity_and_contract",
            "passed": len(errs) == 0,
            "detail": "OK" if not errs else "; ".join(errs),
        })

    return cases


def load_reference_measurement_api():
    """Load immutable reference Recording.align, features, and render from /opt/reference."""
    def _load(mod_name: str, file_path: str):
        spec = importlib.util.spec_from_file_location(mod_name, file_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    ref_dataset = _load("_ref_dataset", "/opt/reference/util/dataset.py")
    ref_utils = _load("_ref_utils", "/opt/reference/util/utils.py")
    ref_ftms = _load("_ref_ast_ftms", "/opt/reference/models/ast_ftms.py")

    import torch

    ref_rec = ref_dataset.Recording()
    ref_ft = ref_ftms.FrequencyTransfer()

    def ref_render(source: np.ndarray, target: np.ndarray, moments=None) -> np.ndarray:
        x = torch.from_numpy(np.stack([source, target]))[:, None]
        if moments is not None:
            moments_t = tuple(torch.tensor(v, dtype=x.dtype) for v in moments)
        else:
            moments_t = None
        out = ref_ft(x, torch.tensor([1, 0]), 0.8, moments_t)
        assert torch.equal(out[1], x[1])
        return out[0, 0].numpy()

    return ref_rec, ref_utils.features, ref_render


class CandidateWorker:
    """Manages an isolated candidate Python subprocess with clean pipe IPC."""

    def __init__(self, io_dir: str):
        self.io_dir = io_dir
        self.proc = None
        self.read_fh = None
        self.max_vmhwm_kib = 0.0
        self.total_stdout_bytes = 0

    def start(self) -> tuple[bool, str]:
        r_fd, w_fd = os.pipe()
        os.set_inheritable(w_fd, True)
        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["TORCH_NUM_THREADS"] = "2"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        worker_script = str(Path(__file__).resolve().parent / "worker_runner.py")
        self.proc = subprocess.Popen(
            [sys.executable, worker_script, self.io_dir, str(w_fd)],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            pass_fds=(w_fd,),
            text=True,
            cwd="/workspace",
            env=env,
        )
        os.close(w_fd)
        self.read_fh = os.fdopen(r_fd, "r", encoding="utf-8")
        msg = self._read_line_timeout(WORKER_STARTUP_TIMEOUT_SEC)
        if msg is None:
            return False, "Worker timed out during startup"
        try:
            data = json.loads(msg)
        except json.JSONDecodeError:
            return False, f"Malformed startup response: {msg!r}"
        if not data.get("ok"):
            return False, data.get("error", "Unknown startup error")
        self.max_vmhwm_kib = max(self.max_vmhwm_kib, float(data.get("vmhwm_kib", 0.0)))
        return True, "OK"

    def _read_line_timeout(self, timeout_sec: float) -> str | None:
        ready, _, _ = select.select([self.read_fh], [], [], timeout_sec)
        if not ready:
            return None
        line = self.read_fh.readline()
        return line if line else None

    def run_clip(self, phone: np.ndarray, scope: np.ndarray, timeout_sec: float = PER_CLIP_TIMEOUT_SEC):
        np.save(os.path.join(self.io_dir, "phone.npy"), phone)
        np.save(os.path.join(self.io_dir, "scope.npy"), scope)
        try:
            self.proc.stdin.write("RUN\n")
            self.proc.stdin.flush()
        except BrokenPipeError:
            return False, "Worker exited prematurely", None
        line = self._read_line_timeout(timeout_sec)
        if line is None:
            return False, f"Clip timed out after {timeout_sec:.1f}s", None
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            return False, f"Malformed worker JSON: {line!r}", None
        self.max_vmhwm_kib = max(self.max_vmhwm_kib, float(data.get("vmhwm_kib", 0.0)))
        if not data.get("ok"):
            return False, data.get("error", "Execution error"), None
        self.total_stdout_bytes += int(data.get("stdout_len", 0))
        wave = np.load(os.path.join(self.io_dir, "out_wave.npy"), allow_pickle=False)
        m = np.load(os.path.join(self.io_dir, "out_m.npy"), allow_pickle=False)
        s = np.load(os.path.join(self.io_dir, "out_s.npy"), allow_pickle=False)
        return True, "OK", (wave, (m, s))

    def close(self):
        if self.proc is not None:
            try:
                if self.proc.stdin and not self.proc.stdin.closed:
                    self.proc.stdin.write("QUIT\n")
                    self.proc.stdin.flush()
                    self.proc.stdin.close()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5.0)
            if self.proc.stderr:
                self.proc.stderr.close()
            self.proc = None
        if self.read_fh is not None:
            try:
                self.read_fh.close()
            except OSError:
                pass
            self.read_fh = None


def _rel_l2_mask(wave_f64: np.ndarray, y_f64: np.ndarray, mask: np.ndarray) -> float | None:
    denom = float(np.sum(y_f64[mask] ** 2))
    if denom <= 0.0:
        return None
    num = float(np.sum((wave_f64[mask] - y_f64[mask]) ** 2))
    return float(np.sqrt(num / denom))


def score_clip(clip: dict, wave: np.ndarray, moments: tuple[np.ndarray, np.ndarray],
               ref_rec, ref_features, ref_render) -> dict:
    """Compute exact CONTRACT.md float64 metrics for one clip."""
    al_ref = ref_rec.align(np.stack([clip["clean_phone_48k"], clip["clean_bg_48k"]], axis=0))
    y_f32 = al_ref[0]
    y_bg_f32 = al_ref[1]

    wave_f64 = np.asarray(wave, dtype=np.float64)
    y_f64 = np.asarray(y_f32, dtype=np.float64)

    y_norm = float(np.linalg.norm(y_f64))
    w_norm = float(np.linalg.norm(wave_f64))
    norm_ratio = w_norm / y_norm if y_norm > 0.0 else float("inf")

    w_err = _rel_l2_mask(wave_f64, y_f64, np.abs(clip["W"]) > 0.20)
    c_err = _rel_l2_mask(wave_f64, y_f64, np.abs(clip["C"]) > 0.32)
    i_err = _rel_l2_mask(wave_f64, y_f64, clip["E"] > 0.60)
    q_err = _rel_l2_mask(wave_f64, y_f64, clip["E"] < 0.15)

    source_feat = ref_features(clip["scope"])
    ideal_target = ref_features(y_bg_f32)
    recovered_target = ref_features(wave_f64)

    ideal_render = ref_render(source_feat, ideal_target, moments=None)
    sub_render = ref_render(source_feat, recovered_target, moments=moments)

    # Columns 2 through 44 inclusive (43 bands), all 398 rows, float64
    D = sub_render.astype(np.float64)[:, 2:45] - ideal_render.astype(np.float64)[:, 2:45]
    d = np.mean(D, axis=0)
    spectral_offset = float(np.sqrt(np.mean(d ** 2)))
    modulation_error = float(np.sqrt(np.mean((D - d[None, :]) ** 2)))

    return {
        "wheeze_preservation": w_err,
        "crackle_preservation": c_err,
        "interference_rejection": i_err,
        "quiet_fidelity": q_err,
        "spectral_offset": spectral_offset,
        "modulation_error": modulation_error,
        "norm_ratio": float(norm_ratio),
        "norm_ratio_ok": bool(NORM_RATIO_LOW <= norm_ratio <= NORM_RATIO_HIGH),
    }


def _build_results(cases: list[dict], extra: dict | None = None) -> dict:
    families: dict[str, dict] = {}
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0, "passed": True}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1
            families[fam]["passed"] = False
    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    res = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "cases": cases,
    }
    if extra:
        res.update(extra)
    return res


def main() -> int:
    t_start = time.perf_counter()
    log_dir = Path("/logs/verifier")
    log_dir.mkdir(parents=True, exist_ok=True)
    io_dir = tempfile.mkdtemp(prefix="bme303_io_")

    cases: list[dict] = []
    extra_info: dict = {}

    try:
        # Stage 1: Static integrity & AST contract checks
        integrity_cases = check_integrity_and_contract()
        cases.extend(integrity_cases)
        ref_ok = integrity_cases[0]["passed"]

        if not ref_ok:
            # Cannot trust /opt/reference if tampered!
            extra_info["abort_reason"] = "Immutable /opt/reference integrity failed"
            results = _build_results(cases, extra_info)
            (log_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
            (log_dir / "reward.txt").write_text("0.0\n", encoding="utf-8")
            return 0

        ref_rec, ref_features, ref_render = load_reference_measurement_api()

        # Stage 2: Persistent worker evaluation across all 12 regimes x 16 clips = 192 clips
        worker = CandidateWorker(io_dir)
        ok_start, start_msg = worker.start()

        probe_outputs: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        regime_metrics: dict[str, dict[str, list[float]]] = {}
        pooled_metrics: dict[str, list[float]] = {m: [] for m in METRIC_ORDER}
        regime_clip_failures: dict[str, list[str]] = {}
        regime_norm_failures: dict[str, list[str]] = {}
        all_clip_errors: list[str] = []
        all_norm_errors: list[str] = []

        if not ok_start:
            all_clip_errors.append(f"Worker startup failed: {start_msg}")
            for spec in REGIMES:
                regime_metrics[spec.name] = {m: [] for m in METRIC_ORDER}
                regime_clip_failures[spec.name] = [f"Worker startup failed: {start_msg}"]
                regime_norm_failures[spec.name] = []
        else:
            try:
                for r_idx, spec in enumerate(REGIMES):
                    r_name = spec.name
                    regime_metrics[r_name] = {m: [] for m in METRIC_ORDER}
                    regime_clip_failures[r_name] = []
                    regime_norm_failures[r_name] = []
                    for c_idx in range(16):
                        clip = generate_clip(r_idx, c_idx)
                        ok_run, err_msg, out = worker.run_clip(clip["phone"], clip["scope"])
                        if not ok_run:
                            msg = f"{r_name}[{c_idx}]: {err_msg}"
                            regime_clip_failures[r_name].append(msg)
                            all_clip_errors.append(msg)
                            continue
                        wave, moments = out
                        if c_idx == 0:
                            probe_outputs[(r_idx, c_idx)] = (
                                wave.copy(),
                                moments[0].copy(),
                                moments[1].copy(),
                            )
                        sc = score_clip(clip, wave, moments, ref_rec, ref_features, ref_render)
                        if not sc["norm_ratio_ok"]:
                            nmsg = f"{r_name}[{c_idx}]: norm_ratio={sc['norm_ratio']:.4f}"
                            regime_norm_failures[r_name].append(nmsg)
                            all_norm_errors.append(nmsg)
                        for m in METRIC_ORDER:
                            val = sc[m]
                            if val is not None:
                                regime_metrics[r_name][m].append(val)
                                pooled_metrics[m].append(val)
            finally:
                worker.close()

        # Stage 3: Isolation, reversed-order determinism & boundary probe in fresh workers
        det_errors: list[str] = []
        max_wave_diff = 0.0
        max_mom_diff = 0.0
        peak_rss_mib = worker.max_vmhwm_kib / 1024.0

        if ok_start and len(probe_outputs) == 12:
            # 3a. Reversed order across all 12 regimes in fresh worker
            w_rev = CandidateWorker(io_dir)
            ok_r, r_msg = w_rev.start()
            if not ok_r:
                det_errors.append(f"Reversed worker startup failed: {r_msg}")
            else:
                try:
                    for r_idx in reversed(range(12)):
                        clip = generate_clip(r_idx, 0)
                        ok_run, err_msg, out = w_rev.run_clip(clip["phone"], clip["scope"])
                        if not ok_run:
                            det_errors.append(f"Reversed R{r_idx+1:02d}[0]: {err_msg}")
                            continue
                        wave_r, (m_r, s_r) = out
                        wave_p, m_p, s_p = probe_outputs[(r_idx, 0)]
                        dw = float(np.max(np.abs(wave_r - wave_p)))
                        dm = max(float(np.max(np.abs(m_r - m_p))), float(np.max(np.abs(s_r - s_p))))
                        max_wave_diff = max(max_wave_diff, dw)
                        max_mom_diff = max(max_mom_diff, dm)
                        if dw > 1e-8 or dm > 1e-8:
                            det_errors.append(f"Non-deterministic R{r_idx+1:02d}[0]: dw={dw:.2e}, dm={dm:.2e}")
                finally:
                    peak_rss_mib = max(peak_rss_mib, w_rev.max_vmhwm_kib / 1024.0)
                    w_rev.close()

            # 3b. Pure single-clip isolation + boundary pure-quiet clip
            w_iso = CandidateWorker(io_dir)
            ok_i, i_msg = w_iso.start()
            if not ok_i:
                det_errors.append(f"Isolated worker startup failed: {i_msg}")
            else:
                try:
                    bclip = generate_boundary_clip()
                    ok_b, b_msg, b_out = w_iso.run_clip(bclip["phone"], bclip["scope"])
                    if not ok_b:
                        det_errors.append(f"Boundary pure-quiet clip failed: {b_msg}")
                    else:
                        b_wave, b_mom = b_out
                        b_sc = score_clip(bclip, b_wave, b_mom, ref_rec, ref_features, ref_render)
                        if not b_sc["norm_ratio_ok"]:
                            det_errors.append(f"Boundary clip norm_ratio={b_sc['norm_ratio']:.4f}")
                finally:
                    peak_rss_mib = max(peak_rss_mib, w_iso.max_vmhwm_kib / 1024.0)
                    w_iso.close()
        elif not ok_start:
            det_errors.append("Skipped determinism due to worker startup failure")
        else:
            det_errors.append(f"Only {len(probe_outputs)}/12 probe clips completed")

        elapsed_sec = time.perf_counter() - t_start

        # Family: determinism_and_resources
        cases.append({
            "id": "all_192_clips_valid",
            "family": "determinism_and_resources",
            "passed": len(all_clip_errors) == 0,
            "detail": "192/192 OK" if not all_clip_errors else f"{len(all_clip_errors)} failed: {all_clip_errors[:3]}",
        })
        cases.append({
            "id": "all_192_norm_ratios_in_bounds",
            "family": "determinism_and_resources",
            "passed": len(all_clip_errors) == 0 and len(all_norm_errors) == 0,
            "detail": "192/192 in [0.70, 1.30]" if (not all_clip_errors and not all_norm_errors)
            else f"{len(all_norm_errors)} out of bounds: {all_norm_errors[:3]}",
        })
        cases.append({
            "id": "isolation_determinism_and_boundary",
            "family": "determinism_and_resources",
            "passed": len(det_errors) == 0,
            "detail": f"OK (max_dw={max_wave_diff:.2e}, max_dm={max_mom_diff:.2e})"
            if not det_errors else "; ".join(det_errors[:4]),
        })
        rss_ok = peak_rss_mib <= MAX_RSS_MIB
        cases.append({
            "id": "resource_memory_budget",
            "family": "determinism_and_resources",
            "passed": rss_ok and ok_start,
            "detail": f"peak_rss={peak_rss_mib:.1f} MiB (limit {MAX_RSS_MIB:.0f} MiB), elapsed={elapsed_sec:.2f}s",
        })

        # Pooled SLA families
        pooled_summary = {}
        for m in METRIC_ORDER:
            vals = pooled_metrics[m]
            ceiling = POOLED_CEILINGS[m]
            fam = "pooled_waveform_slas" if m in (
                "wheeze_preservation", "crackle_preservation", "interference_rejection", "quiet_fidelity"
            ) else "pooled_transfer_slas"
            if len(vals) == 0:
                mean_val = None
                passed_m = False
                headroom_pct = None
            else:
                mean_val = float(np.mean(vals))
                headroom_pct = float((ceiling - mean_val) / ceiling * 100.0)
                passed_m = bool(mean_val <= ceiling and len(all_clip_errors) == 0)
            pooled_summary[m] = {
                "mean": mean_val,
                "ceiling": ceiling,
                "n_eligible": len(vals),
                "headroom_pct": headroom_pct,
                "passed": passed_m,
            }
            cases.append({
                "id": f"pooled_{m}",
                "family": fam,
                "passed": passed_m,
                "detail": (
                    f"mean={mean_val:.6f} <= {ceiling:.4f} (headroom={headroom_pct:+.1f}%, n={len(vals)})"
                    if mean_val is not None else "unavailable due to clip failures"
                ),
            })

        # 12 Regime SLA families
        regime_summary = {}
        for spec in REGIMES:
            r_name = spec.name
            fam = f"regime_{r_name}"
            r_entry = {"clip_failures": len(regime_clip_failures[r_name]), "norm_failures": len(regime_norm_failures[r_name]), "metrics": {}}
            for m in METRIC_ORDER:
                vals = regime_metrics[r_name][m]
                ceiling = REGIME_CEILINGS[m]
                if len(vals) == 0:
                    mean_val = None
                    passed_m = False
                    headroom_pct = None
                else:
                    mean_val = float(np.mean(vals))
                    headroom_pct = float((ceiling - mean_val) / ceiling * 100.0)
                    passed_m = bool(
                        mean_val <= ceiling
                        and len(regime_clip_failures[r_name]) == 0
                        and len(regime_norm_failures[r_name]) == 0
                    )
                r_entry["metrics"][m] = {
                    "mean": mean_val,
                    "ceiling": ceiling,
                    "n_eligible": len(vals),
                    "headroom_pct": headroom_pct,
                    "passed": passed_m,
                }
                cases.append({
                    "id": f"{r_name}_{m}",
                    "family": fam,
                    "passed": passed_m,
                    "detail": (
                        f"mean={mean_val:.6f} <= {ceiling:.4f} (headroom={headroom_pct:+.1f}%, n={len(vals)})"
                        if mean_val is not None else "unavailable due to clip failures"
                    ),
                })
            regime_summary[r_name] = r_entry

        extra_info = {
            "elapsed_sec": round(elapsed_sec, 3),
            "peak_rss_mib": round(peak_rss_mib, 2),
            "pooled_metrics": pooled_summary,
            "regime_metrics": regime_summary,
        }
        results = _build_results(cases, extra_info)
        all_passed = results["counts"]["fail"] == 0 and results["counts"]["total"] > 0
        reward = "1.0\n" if all_passed else "0.0\n"

        (log_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        (log_dir / "reward.txt").write_text(reward, encoding="utf-8")

        # Concise summary to stdout
        print(
            f"BME-303 Verification: {results['counts']['pass']}/{results['counts']['total']} passed, "
            f"reward={reward.strip()}, elapsed={elapsed_sec:.2f}s, peak_rss={peak_rss_mib:.1f} MiB"
        )
        for m in METRIC_ORDER:
            ps = pooled_summary[m]
            if ps["mean"] is not None:
                worst_r = max(
                    (regime_summary[s.name]["metrics"][m]["mean"] for s in REGIMES
                     if regime_summary[s.name]["metrics"][m]["mean"] is not None),
                    default=float("nan"),
                )
                print(
                    f"  {m:24s}: pooled={ps['mean']:.5f}/{ps['ceiling']:.4f} "
                    f"(hr={ps['headroom_pct']:+5.1f}%), worst_regime={worst_r:.5f}/{REGIME_CEILINGS[m]:.4f}"
                )
        return 0

    except Exception as exc:
        err_results = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"verifier_error": {"total": 1, "pass": 0, "fail": 1, "passed": False}},
            "cases": [{"id": "verifier_runtime", "family": "verifier_error", "passed": False,
                       "detail": f"{type(exc).__name__}: {exc}"}],
            "traceback": traceback.format_exc(),
        }
        (log_dir / "results.json").write_text(json.dumps(err_results, indent=2), encoding="utf-8")
        (log_dir / "reward.txt").write_text("0.0\n", encoding="utf-8")
        sys.stderr.write(traceback.format_exc())
        return 0
    finally:
        shutil.rmtree(io_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
