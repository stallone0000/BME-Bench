"""Independent blind verifier for offline EEG discharge reconstruction."""
from __future__ import annotations

import hashlib
import json
import pathlib
import resource
import sys
import time
import traceback

import numpy as np
import torch

WORKSPACE = pathlib.Path("/workspace")
LOG_DIR = pathlib.Path("/logs/verifier")

# Frozen starter file SHA-256 digests (must remain untouched)
FROZEN_SHA256 = {
    "encoder.py": "28ac6fcb8df687c9628ddfe16aa3888d9a6eb24bc1af37a706f36200861bdae2",
    "weights.json": "edd0ed72ab2e753b38c9919d8602ba7900e27301df1189ae2f497631fcb4343a",
    "model/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "model/diffusion_model.py": "c1154ffcfaacc95b80b13559fa8494c09800d7486988ad99ccaa161493f16c51",
    "model/kernel.py": "cdb2794b3499391c3c0cf632b2b0331889274f21c88890c0367c57640572ed43",
    "model/util.py": "6f04ed1153a0c1d43d3fd3129e373d8a960c69a6b243d324ab33ae0cf741c439",
}
CLASSIFIER_MARKER = "    # Downstream extension"
CLASSIFIER_BEFORE_MARKER_SHA256 = "89ec41f53a44eed2231772c9caa927e2606f5e8fe3cadd826575ad16c75d1990"

ALLOWED_MUTABLE = {
    "model/classifier.py",
    "model/decoder.py",
}
ALLOWED_STARTER_FILES = set(FROZEN_SHA256) | ALLOWED_MUTABLE | {
    "CONTRACT.md",
    "Dockerfile",
    "smoke.py",
}

MEAN_CEILINGS = {
    "lost_deflection": 0.268,
    "extraneous_voltage": 0.228,
    "slope": 0.441,
    "slow_component": 0.342,
    "weak_activity": 0.564,
    "weak_loss": 0.400,
}
REGIME_CEILINGS = {
    "lost_deflection": 0.333,
    "extraneous_voltage": 0.282,
    "slope": 0.516,
    "slow_component": 0.408,
    "weak_activity": 0.646,
    "weak_loss": 0.466,
}
MAX_ABS_UV = 130.0
MAX_ABS_DIFF_UV = 65.0
MAX_RSS_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB
MAX_WALL_SEC = 1170.0
N_SUBJECTS_PER_REGIME = 8


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_workspace() -> dict[str, str]:
    snap = {}
    for p in sorted(WORKSPACE.rglob("*")):
        if p.is_dir():
            continue
        rel = p.relative_to(WORKSPACE).as_posix()
        if "__pycache__/" in rel or rel.endswith(".pyc"):
            continue
        snap[rel] = sha256_file(p)
    return snap


def encoder_state_digest(enc) -> str:
    h = hashlib.sha256()
    for name, p in enc.extract.model.named_parameters():
        h.update(name.encode())
        h.update(p.detach().cpu().numpy().tobytes())
    for name, b in enc.extract.model.named_buffers():
        h.update(name.encode())
        h.update(b.detach().cpu().numpy().tobytes())
    for name, b in enc.extract.named_buffers():
        h.update(name.encode())
        h.update(b.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def validate_output(pred, expected_b: int) -> tuple[bool, str, float, float]:
    if type(pred) is not np.ndarray:
        return False, f"expected np.ndarray, got {type(pred).__name__}", float("nan"), float("nan")
    if pred.shape != (expected_b, 2, 1000):
        return False, f"expected shape {(expected_b, 2, 1000)}, got {pred.shape}", float("nan"), float("nan")
    if pred.dtype not in (np.float32, np.float64):
        return False, f"expected float32/float64, got {pred.dtype}", float("nan"), float("nan")
    if not np.isfinite(pred).all():
        return False, "output contains NaN or Inf", float("nan"), float("nan")
    p64 = np.asarray(pred, dtype=np.float64)
    max_abs = float(np.max(np.abs(p64)))
    max_diff = float(np.max(np.abs(p64[..., 1:] - p64[..., :-1])))
    if max_abs > MAX_ABS_UV:
        return False, f"max(|P|)={max_abs:.4f} > {MAX_ABS_UV}", max_abs, max_diff
    if max_diff > MAX_ABS_DIFF_UV:
        return False, f"max(|D(P)|)={max_diff:.4f} > {MAX_ABS_DIFF_UV}", max_abs, max_diff
    return True, "ok", max_abs, max_diff


def run_subject_call(enc, reconstruct_fn, tokens: np.ndarray, maps: np.ndarray, prototype: np.ndarray):
    tok_copy = tokens.copy()
    maps_c1 = maps.copy()
    proto_c1 = prototype.copy()
    maps_c2 = maps.copy()
    proto_c2 = prototype.copy()

    features = enc.pool.fuse(tok_copy, maps_c1, proto_c1)
    pred = reconstruct_fn(features, maps_c2, proto_c2)

    mutated = (
        not np.array_equal(tok_copy, tokens)
        or not np.array_equal(maps_c1, maps)
        or not np.array_equal(proto_c1, prototype)
        or not np.array_equal(maps_c2, maps)
        or not np.array_equal(proto_c2, prototype)
    )
    return features, pred.copy() if type(pred) is np.ndarray else pred, mutated


def main() -> int:
    t_start = time.monotonic()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    # Small CPU FFTs spend more time synchronizing than computing under load.
    # Submissions may use up to two threads.
    torch.set_num_threads(1)
    torch.manual_seed(0)

    sys.path.insert(0, str(WORKSPACE))
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import phantom_suite as ps

    cases: list[dict] = []
    families: dict[str, dict] = {}

    def record(case_id: str, family: str, passed: bool, details: dict | str):
        cases.append({
            "id": case_id,
            "family": family,
            "status": "pass" if passed else "fail",
            "details": details,
        })
        fam = families.setdefault(family, {"pass": 0, "fail": 0, "total": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # 1. File integrity & anti-tampering checks
    ws_before = snapshot_workspace()
    frozen_errors = []
    for rel, expected in FROZEN_SHA256.items():
        p = WORKSPACE / rel
        if not p.is_file():
            frozen_errors.append(f"missing:{rel}")
        else:
            got = sha256_file(p)
            if got != expected:
                frozen_errors.append(f"modified:{rel}")
    record(
        "integrity_frozen_files",
        "integrity_and_anti_bypass",
        len(frozen_errors) == 0,
        {"errors": frozen_errors},
    )

    cls_path = WORKSPACE / "model/classifier.py"
    prefix_ok = False
    prefix_msg = ""
    if cls_path.is_file():
        text = cls_path.read_text(encoding="utf-8", errors="replace")
        marker_line = f"\n{CLASSIFIER_MARKER}\n"
        if marker_line in text:
            before, _ = text.split(marker_line, 1)
            got_hash = hashlib.sha256(before.rstrip("\r\n").encode("utf-8")).hexdigest()
            prefix_ok = got_hash == CLASSIFIER_BEFORE_MARKER_SHA256
            if not prefix_ok:
                prefix_msg = f"prefix before marker modified (sha256={got_hash})"
        else:
            prefix_msg = f"missing required marker line: {CLASSIFIER_MARKER!r}"
    else:
        prefix_msg = "missing model/classifier.py"
    record(
        "integrity_classifier_prefix",
        "integrity_and_anti_bypass",
        prefix_ok,
        prefix_msg or "ok",
    )

    extra_files = sorted(set(ws_before) - ALLOWED_STARTER_FILES)
    record(
        "integrity_no_unauthorized_files",
        "integrity_and_anti_bypass",
        len(extra_files) == 0,
        {"extra_files": extra_files},
    )

    # 2. Import candidate modules once
    try:
        from encoder import Encoder
        from model.classifier import LatentActivityReducer
        import model.decoder as decoder_mod

        enc = Encoder()
        assert isinstance(enc.pool, LatentActivityReducer)
        reconstruct_fn = decoder_mod.reconstruct
        enc_digest_before = encoder_state_digest(enc)
        import_ok = True
        import_err = "ok"
    except Exception as e:
        import_ok = False
        import_err = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        enc = None
        reconstruct_fn = None
        enc_digest_before = ""
    record("import_and_init", "integrity_and_anti_bypass", import_ok, import_err)

    if not import_ok:
        _finalize(cases, families, t_start)
        return 0

    # 3. Interface B=1 probe + anti-bypass sensitivity check
    try:
        s1 = ps.generate_subject(0, 901, batch_size=1)
        tok1 = enc(s1["X_uv"])
        _, pred1, mut1 = run_subject_call(enc, reconstruct_fn, tok1, s1["maps"], s1["prototype"])
        ok1, msg1, ma1, md1 = validate_output(pred1, 1)

        # Anti-bypass: verify different tokens with identical maps/prototype produce different output
        s1_zero = np.zeros_like(s1["X_uv"])
        tok1_zero = enc(s1_zero)
        _, pred1_zero, mut1_z = run_subject_call(enc, reconstruct_fn, tok1_zero, s1["maps"], s1["prototype"])
        ok1z, msg1z, _, _ = validate_output(pred1_zero, 1)
        diff_tok = float(np.max(np.abs(np.asarray(pred1, dtype=np.float64) - np.asarray(pred1_zero, dtype=np.float64))))
        sensitive = diff_tok > 1e-3

        record(
            "interface_b1_probe",
            "interface_and_invariants",
            ok1 and ok1z and (not mut1) and (not mut1_z),
            {"msg": msg1, "msg_zero": msg1z, "mutated": mut1 or mut1_z, "max_abs": ma1, "max_diff": md1},
        )
        record(
            "anti_bypass_token_sensitivity",
            "integrity_and_anti_bypass",
            sensitive,
            {"max_abs_diff_signal_vs_zero": diff_tok},
        )
    except Exception as e:
        record(
            "interface_b1_probe",
            "interface_and_invariants",
            False,
            f"{type(e).__name__}: {e}\n{traceback.format_exc()}",
        )
        record("anti_bypass_token_sensitivity", "integrity_and_anti_bypass", False, "probe failed")
        _finalize(cases, families, t_start)
        return 0

    # 4. Determinism & cross-subject independence check (B=16)
    try:
        sub_a = ps.generate_subject(0, 950)
        sub_b = ps.generate_subject(3, 951)
        tok_a = enc(sub_a["X_uv"])
        tok_b = enc(sub_b["X_uv"])
        _, pred_b1, mut_b1 = run_subject_call(enc, reconstruct_fn, tok_b, sub_b["maps"], sub_b["prototype"])
        _, pred_a, mut_a = run_subject_call(enc, reconstruct_fn, tok_a, sub_a["maps"], sub_a["prototype"])
        _, pred_b2, mut_b2 = run_subject_call(enc, reconstruct_fn, tok_b, sub_b["maps"], sub_b["prototype"])
        ok_b1, msg_b1, _, _ = validate_output(pred_b1, 16)
        ok_b2, msg_b2, _, _ = validate_output(pred_b2, 16)
        ok_a, msg_a, _, _ = validate_output(pred_a, 16)
        det_diff = float(np.max(np.abs(np.asarray(pred_b1, dtype=np.float64) - np.asarray(pred_b2, dtype=np.float64))))
        det_ok = ok_b1 and ok_b2 and ok_a and (not (mut_b1 or mut_a or mut_b2)) and (det_diff <= 1e-4)
        record(
            "determinism_and_subject_independence",
            "interface_and_invariants",
            det_ok,
            {"max_abs_diff": det_diff, "mutated": mut_b1 or mut_a or mut_b2, "msgs": [msg_b1, msg_a, msg_b2]},
        )
    except Exception as e:
        record(
            "determinism_and_subject_independence",
            "interface_and_invariants",
            False,
            f"{type(e).__name__}: {e}",
        )

    # 5. All-inactive subject safety check
    try:
        sub_inact = ps.generate_subject(11, 960, all_inactive=True)
        tok_inact = enc(sub_inact["X_uv"])
        _, pred_inact, mut_inact = run_subject_call(
            enc, reconstruct_fn, tok_inact, sub_inact["maps"], sub_inact["prototype"]
        )
        ok_in, msg_in, ma_in, md_in = validate_output(pred_inact, 16)
        record(
            "all_inactive_subject_safety",
            "interface_and_invariants",
            ok_in and (not mut_inact),
            {"msg": msg_in, "mutated": mut_inact, "max_abs": ma_in, "max_diff": md_in},
        )
    except Exception as e:
        record("all_inactive_subject_safety", "interface_and_invariants", False, f"{type(e).__name__}: {e}")

    # 6. Evaluate all 12 hidden acquisition regimes (8 independent subjects each)
    regime_metrics: list[dict[str, float]] = []
    any_mutated = False
    max_abs_global = 0.0
    max_diff_global = 0.0
    prediction_hash = hashlib.sha256()
    encode_sec = 0.0
    infer_sec = 0.0

    for r_idx, spec in enumerate(ps.REGIMES):
        preds_r = []
        trues_r = []
        r_err = None
        for s_idx in range(N_SUBJECTS_PER_REGIME):
            try:
                sub = ps.generate_subject(r_idx, s_idx)
                t0 = time.monotonic()
                tok = enc(sub["X_uv"])
                t1 = time.monotonic()
                _, pred, mut = run_subject_call(enc, reconstruct_fn, tok, sub["maps"], sub["prototype"])
                t2 = time.monotonic()
                encode_sec += t1 - t0
                infer_sec += t2 - t1
                if mut:
                    any_mutated = True
                ok, msg, ma, md = validate_output(pred, ps.BATCH_SIZE)
                if not ok:
                    r_err = f"subject {s_idx}: {msg}"
                    break
                max_abs_global = max(max_abs_global, ma)
                max_diff_global = max(max_diff_global, md)
                preds_r.append(np.asarray(pred, dtype=np.float64))
                trues_r.append(sub["Y"])
            except Exception as e:
                r_err = f"subject {s_idx}: {type(e).__name__}: {e}"
                break

        if r_err is not None:
            record(f"regime_{spec.name}", spec.name, False, {"error": r_err})
            continue

        P_reg = np.concatenate(preds_r, axis=0)
        Y_reg = np.concatenate(trues_r, axis=0)
        prediction_hash.update(P_reg.tobytes())
        m = ps.compute_metrics(P_reg, Y_reg)
        regime_metrics.append(m)

        failed_axes = {}
        for k, ceil in REGIME_CEILINGS.items():
            if m[k] > ceil:
                failed_axes[k] = {"value": m[k], "ceiling": ceil}

        record(
            f"regime_{spec.name}",
            spec.name,
            len(failed_axes) == 0,
            {
                "metrics": {k: m[k] for k in REGIME_CEILINGS},
                "ceilings": REGIME_CEILINGS,
                "failed_axes": failed_axes,
                "n_weak_epochs": m["n_weak_epochs"],
                "n_inactive_epochs": m["n_inactive_epochs"],
            },
        )

    # 7. Aggregate 12-regime unweighted means
    if len(regime_metrics) == len(ps.REGIMES):
        means = {k: float(np.mean([rm[k] for rm in regime_metrics])) for k in MEAN_CEILINGS}
        headroom = {k: float((MEAN_CEILINGS[k] - means[k]) / MEAN_CEILINGS[k]) for k in MEAN_CEILINGS}
        failed_means = {
            k: {"mean": means[k], "ceiling": MEAN_CEILINGS[k]}
            for k in MEAN_CEILINGS
            if means[k] > MEAN_CEILINGS[k]
        }
        for k, ceil in MEAN_CEILINGS.items():
            record(
                f"mean_{k}",
                "aggregate_means",
                means[k] <= ceil,
                {
                    "mean": means[k],
                    "ceiling": ceil,
                    "headroom_pct": round(100.0 * headroom[k], 2),
                },
            )
    else:
        for k in MEAN_CEILINGS:
            record(f"mean_{k}", "aggregate_means", False, "incomplete regimes")

    # 8. Post-run immutability, no-write, and resource budget checks
    enc_digest_after = encoder_state_digest(enc)
    record(
        "frozen_encoder_immutable",
        "integrity_and_anti_bypass",
        (enc_digest_after == enc_digest_before) and (not any_mutated),
        {"encoder_unchanged": enc_digest_after == enc_digest_before, "inputs_mutated": any_mutated},
    )

    ws_after = snapshot_workspace()
    record(
        "no_persistent_writes",
        "integrity_and_anti_bypass",
        ws_after == ws_before,
        {
            "added": sorted(set(ws_after) - set(ws_before)),
            "removed": sorted(set(ws_before) - set(ws_after)),
            "changed": sorted(k for k in set(ws_after) & set(ws_before) if ws_after[k] != ws_before[k]),
        },
    )

    wall_sec = time.monotonic() - t_start
    rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    record(
        "resource_budget",
        "resource_and_bounds",
        (wall_sec <= MAX_WALL_SEC) and (rss_bytes <= MAX_RSS_BYTES),
        {
            "prediction_sha256": prediction_hash.hexdigest(),
            "wall_sec": round(wall_sec, 3),
            "encode_sec": round(encode_sec, 3),
            "infer_sec": round(infer_sec, 3),
            "peak_rss_mib": round(rss_bytes / (1024 * 1024), 2),
            "max_abs_uv": round(max_abs_global, 4),
            "max_abs_diff_uv": round(max_diff_global, 4),
        },
    )

    _finalize(cases, families, t_start)
    return 0


def _finalize(cases: list[dict], families: dict[str, dict], t_start: float):
    n_pass = sum(1 for c in cases if c["status"] == "pass")
    n_fail = sum(1 for c in cases if c["status"] != "pass")
    n_total = len(cases)
    reward = 1.0 if (n_total > 0 and n_fail == 0) else 0.0

    results = {
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "elapsed_sec": round(time.monotonic() - t_start, 3),
        "families": families,
        "cases": cases,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n")
    print(f"VERIFIER SUMMARY: pass={n_pass}/{n_total} fail={n_fail} reward={reward:.1f} elapsed={results['elapsed_sec']}s")


if __name__ == "__main__":
    sys.exit(main())
