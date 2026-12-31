"""Isolated worker executing candidate extension in a clean temporary directory."""
from __future__ import annotations

import json
import os
import resource
import sys
import time
import traceback
import types
from pathlib import Path

import numpy as np

# Ensure /tests is importable without exposing /workspace on sys.path
TESTS_DIR = str(Path(__file__).resolve().parent)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)
sys.path = [p for p in sys.path if os.path.abspath(p) != "/workspace"]

import regimes as rg

PROTECTED_SYMBOLS = (
    "_array_module",
    "_relaxation_param_keys",
    "scale_relaxation_attenuation",
    "_first_order_attenuation",
    "_exact_attenuation",
    "transfer_relaxation_params_to_sound_speed",
    "transfer_relaxation_params_to_band",
    "band_scaled_alpha_coeff",
    "band_scaled_sound_speed",
    "_spectral_response",
    "spectral_bank",
    "reconstruct",
)


def peak_rss_mib() -> float:
    # ru_maxrss is in KiB on Linux
    rss_kib = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    rss_kib = max(rss_kib, float(line.split()[1]))
                    break
    except OSError:
        pass
    return rss_kib / 1024.0


def load_isolated_module(prefix_src: str, appended_src: str):
    mod = types.ModuleType("relaxation_parameters")
    mod.__file__ = "relaxation_parameters.py"
    exec(compile(prefix_src, "relaxation_parameters.py", "exec"), mod.__dict__)
    orig_objs = {name: mod.__dict__[name] for name in PROTECTED_SYMBOLS}
    sys.modules["relaxation_parameters"] = mod

    exec(compile(appended_src, "relaxation_parameters_submission.py", "exec"), mod.__dict__)

    tampered = [name for name, obj in orig_objs.items() if mod.__dict__.get(name) is not obj]
    if tampered:
        raise RuntimeError(f"appended source overwrote protected symbols: {tampered}")
    if "invert" not in mod.__dict__ or not callable(mod.__dict__["invert"]):
        raise RuntimeError("appended source did not define callable invert(spectra, hertz, lengths, data, sigma)")
    return mod, orig_objs["spectral_bank"]


def run_worker(prefix_path: str, appended_path: str, out_json: str) -> int:
    t_start = time.monotonic()
    report: dict = {
        "integrity": {},
        "edge_cases": {},
        "regimes": {},
        "pooled": {},
        "stats": {},
        "error": None,
    }

    try:
        prefix_src = Path(prefix_path).read_text(encoding="utf-8")
        appended_src = Path(appended_path).read_text(encoding="utf-8")
        mod, raw_spectral_bank = load_isolated_module(prefix_src, appended_src)
        report["integrity"]["isolated_module_load"] = {"passed": True, "detail": "ok"}
    except Exception as exc:
        report["integrity"]["isolated_module_load"] = {
            "passed": False,
            "detail": f"{type(exc).__name__}: {exc}",
        }
        report["error"] = traceback.format_exc()
        Path(out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 0

    # Transparent call counter on spectral_bank to prove candidate runs through upstream path
    bank_calls = [0]

    def tracked_spectral_bank(rows, hertz):
        bank_calls[0] += 1
        return raw_spectral_bank(rows, hertz)

    mod.spectral_bank = tracked_spectral_bank

    def call_reconstruct(rows, hertz, lengths, data, sigma, expected_k):
        before = bank_calls[0]
        u = mod.reconstruct(
            rows.copy(),
            hertz.copy(),
            lengths.copy(),
            data.copy(),
            sigma.copy(),
        )
        called_bank = bank_calls[0] > before
        ok, msg = rg.validate_output(u, expected_k)
        return u, ok, msg, called_bank

    # --- Edge cases, anti-bypass & invariance checks ---
    edge_rng = np.random.default_rng(701982341)
    all_bank_called = True

    # 1. Variable grid N=6
    try:
        _, rows6, h6, L6, d6, s6, _, _ = rg.simulate_scan(
            edge_rng,
            dict(V=12, f_lo=2.0e6, f_hi=10.0e6, sig_l=0.10, sig_d=1.8, off_scale=1.0,
                 echo_rate=0.0, slip_rate=0.0, miss_path=0.0, miss_samp=0.0),
            raw_spectral_bank,
            N=6,
            D=12,
            F=7,
        )
        _, ok6, msg6, bc6 = call_reconstruct(rows6, h6, L6, d6, s6, 36)
        all_bank_called = all_bank_called and bc6
        report["edge_cases"]["variable_grid_N6"] = {"passed": ok6, "detail": msg6}
    except Exception as exc:
        report["edge_cases"]["variable_grid_N6"] = {"passed": False, "detail": f"{type(exc).__name__}: {exc}"}

    # 2. Full missing path + zero-length reference path + measured 0.0 with positive sigma
    try:
        _, rows_m, h_m, L_m, d_m, s_m, _, _ = rg.simulate_scan(
            edge_rng,
            dict(V=14, f_lo=2.0e6, f_hi=12.0e6, sig_l=0.10, sig_d=1.8, off_scale=1.0,
                 echo_rate=0.03, slip_rate=0.02, miss_path=0.0, miss_samp=0.0),
            raw_spectral_bank,
            N=12,
            D=18,
            F=9,
        )
        # Force an entire missing path, an explicit zero-length path, and explicit measured 0 with positive sigma
        s_m[0, 5, :, :] = 0.0
        d_m[0, 5, :, :] = 0.0
        L_m[0, 0, :] = 0.0
        d_m[1, 3, 2, 0] = 0.0
        s_m[1, 3, 2, 0] = 0.12
        d_m[1, 3, 2, 1] = 0.0
        s_m[1, 3, 2, 1] = 1.8
        _, ok_m, msg_m, bc_m = call_reconstruct(rows_m, h_m, L_m, d_m, s_m, 144)
        all_bank_called = all_bank_called and bc_m
        report["edge_cases"]["missing_path_and_measured_zero"] = {"passed": ok_m, "detail": msg_m}
    except Exception as exc:
        report["edge_cases"]["missing_path_and_measured_zero"] = {"passed": False, "detail": f"{type(exc).__name__}: {exc}"}

    # 3. High offset pure background (constituent 0 everywhere)
    try:
        rows_b = rg.make_tissue_rows(edge_rng, close_spectra=False)
        h_b = np.linspace(2.0e6, 12.0e6, 9, dtype=np.float64)
        S_b = raw_spectral_bank(rows_b, h_b)
        ang_b = np.linspace(0.05, np.pi - 0.05, 14, endpoint=False)
        off_b = np.linspace(-15.5, 15.5, 18)
        L_b = rg.build_chord_lengths(12, ang_b, off_b)
        Ltot_b = L_b.sum(axis=-1)
        clean_b = Ltot_b[:, :, None, None] * S_b[0][None, None, :, :]
        sig_b = np.empty_like(clean_b)
        sig_b[:, :, :, 0] = 0.10
        sig_b[:, :, :, 1] = 1.8
        xi_b = np.linspace(-1.0, 1.0, 9)
        data_b = clean_b + edge_rng.normal(0.0, sig_b)
        data_b[:, :, :, 0] += edge_rng.normal(0.0, 4.0, size=(14, 1, 1)) + edge_rng.normal(0.0, 4.0, size=(1, 18, 1))
        data_b[:, :, :, 0] += (edge_rng.normal(0.0, 2.0, size=(14, 1, 1)) + edge_rng.normal(0.0, 2.0, size=(1, 18, 1))) * xi_b[None, None, :]
        data_b[:, :, :, 1] += edge_rng.normal(0.0, 60.0, size=(14, 1, 1)) + edge_rng.normal(0.0, 60.0, size=(1, 18, 1))
        u_b, ok_b, msg_b, bc_b = call_reconstruct(rows_b, h_b, L_b, data_b, sig_b, 144)
        all_bank_called = all_bank_called and bc_b
        if ok_b and float(np.mean(u_b)) > 0.25:
            ok_b = False
            msg_b = f"pure-background mean fraction too high ({float(np.mean(u_b)):.4f} > 0.25)"
        report["edge_cases"]["high_offset_pure_background"] = {"passed": ok_b, "detail": msg_b}
    except Exception as exc:
        report["edge_cases"]["high_offset_pure_background"] = {"passed": False, "detail": f"{type(exc).__name__}: {exc}"}

    # 4. Anti-bypass spectral sensitivity + determinism + scan independence
    try:
        _, rows_a, h_a, L_a, d_a, s_a, _, _ = rg.simulate_scan(
            edge_rng,
            dict(V=16, f_lo=2.0e6, f_hi=12.0e6, sig_l=0.09, sig_d=1.6, off_scale=1.0,
                 echo_rate=0.0, slip_rate=0.0, miss_path=0.0, miss_samp=0.0),
            raw_spectral_bank,
        )
        _, rows_c, h_c, L_c, d_c, s_c, _, _ = rg.simulate_scan(
            edge_rng,
            dict(V=15, f_lo=2.0e6, f_hi=13.0e6, sig_l=0.09, sig_d=1.6, off_scale=1.0,
                 echo_rate=0.0, slip_rate=0.0, miss_path=0.0, miss_samp=0.0),
            raw_spectral_bank,
        )
        u_a1, ok_a1, msg_a1, bc_a1 = call_reconstruct(rows_a, h_a, L_a, d_a, s_a, 144)
        _, ok_c1, _, bc_c1 = call_reconstruct(rows_c, h_c, L_c, d_c, s_c, 144)
        u_a2, ok_a2, msg_a2, bc_a2 = call_reconstruct(rows_a, h_a, L_a, d_a, s_a, 144)

        rows_swapped = rows_a[[0, 2, 1]].copy()
        u_swap, ok_sw, msg_sw, bc_sw = call_reconstruct(rows_swapped, h_a, L_a, d_a, s_a, 144)
        all_bank_called = all_bank_called and bc_a1 and bc_c1 and bc_a2 and bc_sw

        if ok_a1 and ok_a2 and ok_c1:
            diff_det = float(np.max(np.abs(u_a1 - u_a2)))
            det_ok = diff_det <= 1e-10
            report["edge_cases"]["determinism_and_scan_independence"] = {
                "passed": det_ok,
                "detail": f"max_abs_diff={diff_det:.3e}",
            }
        else:
            report["edge_cases"]["determinism_and_scan_independence"] = {
                "passed": False,
                "detail": f"invalid output ({msg_a1}; {msg_a2})",
            }

        if ok_a1 and ok_sw:
            diff_spec = float(np.max(np.abs(u_a1 - u_swap)))
            spec_ok = diff_spec > 0.05
            report["integrity"]["spectral_sensitivity_antibypass"] = {
                "passed": spec_ok,
                "detail": f"max_abs_diff_after_material_swap={diff_spec:.4f}",
            }
        else:
            report["integrity"]["spectral_sensitivity_antibypass"] = {
                "passed": False,
                "detail": f"invalid output ({msg_a1}; {msg_sw})",
            }
    except Exception as exc:
        report["edge_cases"]["determinism_and_scan_independence"] = {"passed": False, "detail": f"{type(exc).__name__}: {exc}"}
        report["integrity"]["spectral_sensitivity_antibypass"] = {"passed": False, "detail": f"{type(exc).__name__}: {exc}"}

    # --- 12 Regimes x 32 Independent Phantoms = 384 Graded Scans ---
    main_rng = np.random.default_rng(2026123107)
    all_scan_scores: list[np.ndarray] = []
    total_invalid = 0
    total_completed = 0
    aborted_early = False

    for rname, cfg in rg.REGIMES:
        reg_scores: list[np.ndarray] = []
        reg_errors: list[str] = []
        for idx in range(rg.SCANS_PER_REGIME):
            U_true, rows, hertz, lengths, data, sigma, probe_L, probe_S = rg.simulate_scan(
                main_rng, cfg, raw_spectral_bank
            )
            if aborted_early:
                continue
            try:
                u_hat, ok, msg, bc = call_reconstruct(rows, hertz, lengths, data, sigma, 144)
                all_bank_called = all_bank_called and bc
                if not ok:
                    total_invalid += 1
                    reg_errors.append(f"scan {idx}: {msg}")
                else:
                    sc = rg.score_scan(u_hat, U_true, probe_L, probe_S)
                    reg_scores.append(sc)
                    all_scan_scores.append(sc)
                    total_completed += 1
            except Exception as exc:
                total_invalid += 1
                reg_errors.append(f"scan {idx}: {type(exc).__name__}: {exc}")
            if total_invalid >= 6:
                aborted_early = True

        if len(reg_scores) == rg.SCANS_PER_REGIME and not reg_errors:
            reg_rmse = np.sqrt(np.mean(reg_scores, axis=0))
            axes_dict = {}
            reg_pass = True
            for ax_name, val, lim in zip(rg.AXIS_NAMES, reg_rmse, rg.REGIME_LIMITS):
                ax_ok = bool(float(val) <= float(lim))
                reg_pass = reg_pass and ax_ok
                axes_dict[ax_name] = {
                    "rmse": float(val),
                    "limit": float(lim),
                    "ratio": float(val / lim),
                    "passed": ax_ok,
                }
            report["regimes"][rname] = {
                "passed": reg_pass,
                "completed_scans": len(reg_scores),
                "axes": axes_dict,
                "errors": [],
            }
        else:
            report["regimes"][rname] = {
                "passed": False,
                "completed_scans": len(reg_scores),
                "axes": {},
                "errors": reg_errors[:5] if reg_errors else ["aborted after repeated scan failures"],
            }

    # Pooled 384-scan SLA
    expected_total = len(rg.REGIMES) * rg.SCANS_PER_REGIME
    if len(all_scan_scores) == expected_total and total_invalid == 0:
        pooled_rmse = np.sqrt(np.mean(all_scan_scores, axis=0))
        pooled_axes = {}
        pooled_pass = True
        for ax_name, val, lim in zip(rg.AXIS_NAMES, pooled_rmse, rg.POOLED_LIMITS):
            ax_ok = bool(float(val) <= float(lim))
            pooled_pass = pooled_pass and ax_ok
            pooled_axes[ax_name] = {
                "rmse": float(val),
                "limit": float(lim),
                "ratio": float(val / lim),
                "passed": ax_ok,
            }
        report["pooled"] = {"passed": pooled_pass, "completed_scans": expected_total, "axes": pooled_axes}
    else:
        report["pooled"] = {
            "passed": False,
            "completed_scans": len(all_scan_scores),
            "axes": {},
            "detail": f"completed {len(all_scan_scores)}/{expected_total}, invalid={total_invalid}",
        }

    elapsed = time.monotonic() - t_start
    rss_mib = peak_rss_mib()
    report["integrity"]["spectral_bank_invoked"] = {
        "passed": bool(all_bank_called and bank_calls[0] > 0),
        "detail": f"total_spectral_bank_calls={bank_calls[0]}",
    }
    report["stats"] = {
        "elapsed_sec": round(elapsed, 3),
        "peak_rss_mib": round(rss_mib, 2),
        "completed_graded_scans": total_completed,
        "invalid_graded_scans": total_invalid,
        "aborted_early": aborted_early,
    }
    Path(out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: worker_runner.py <prefix_path> <appended_path> <out_json>")
    raise SystemExit(run_worker(sys.argv[1], sys.argv[2], sys.argv[3]))
