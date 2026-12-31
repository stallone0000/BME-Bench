"""Independent blind verifier for replacement cap calibration & conditional flow decoding."""
from __future__ import annotations

import ast
import json
import os
import pwd
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

from metrics import (
    EXPECTED_PREFIX,
    EXPECTED_SHA256,
    INDIV_CEILINGS,
    MEAN_CEILINGS,
    compute_recording_metrics,
    load_pristine_bank,
    sha256_bytes,
)
from workloads import (
    N_FRAMES,
    N_REC,
    RECORD_FAMILIES,
    generate_benchmark_record,
    generate_edge_probes,
)

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")
MAX_RSS_MIB = 3072.0
WORKER_TIMEOUT_SEC = 420

# Worker script piped to stdin of unprivileged 'nobody' subprocess (never touches /tests)
WORKER_CODE = r'''
import hashlib
import json
import os
import resource
import sys
import time
import traceback
import numpy as np
import torch

torch.set_num_threads(2)

in_path = sys.argv[1]
out_npz = sys.argv[2]
out_meta = sys.argv[3]

def arr_digest(d):
    h = hashlib.sha256()
    for k in sorted(d.keys()):
        a = d[k]
        h.update(k.encode())
        h.update(str(a.shape).encode())
        h.update(str(a.dtype).encode())
        h.update(memoryview(np.ascontiguousarray(a)))
    return h.hexdigest()

def lock_dict(d):
    out = {}
    for k, v in d.items():
        a = np.array(v, copy=True)
        a.flags.writeable = False
        out[k] = a
    return out

def check_arr(v, shape, lo, hi, label):
    if not isinstance(v, np.ndarray):
        return f"{label}: not np.ndarray ({type(v).__name__})"
    if v.dtype != np.float64:
        return f"{label}: dtype={v.dtype}, expected float64"
    if v.shape != shape:
        return f"{label}: shape={v.shape}, expected {shape}"
    if not np.isfinite(v).all():
        return f"{label}: contains non-finite values"
    vmin, vmax = float(v.min()), float(v.max())
    if vmin < lo or vmax > hi:
        return f"{label}: out of range [{lo}, {hi}] (got [{vmin:.6g}, {vmax:.6g}])"
    return None

meta = {
    "ok": False,
    "import_ok": False,
    "static_methods_ok": False,
    "edge_checks": {},
    "determinism_ok": False,
    "determinism_detail": "",
    "rec_errors": {},
    "rec_times_sec": {},
    "peak_rss_mib": 0.0,
    "error": None,
}
outputs = {}

try:
    import bank
    import model
    import transport
    from model import JointTransformer
    from transport import Transport
    meta["import_ok"] = True

    # Verify static methods exist on the genuine classes and work via net instance too
    net = bank.load()
    sep_fn = JointTransformer.separate
    aln_fn = Transport.align
    assert callable(sep_fn) and callable(aln_fn), "separate/align not callable"
    assert isinstance(JointTransformer.__dict__.get("separate"), staticmethod), "separate must be @staticmethod"
    assert isinstance(Transport.__dict__.get("align"), staticmethod), "align must be @staticmethod"
    assert callable(net.model.separate) and callable(net.align), "instance staticmethod lookup failed"
    meta["static_methods_ok"] = True

    data = np.load(in_path, allow_pickle=False)
    keys_base = ["eeg", "valid", "G", "H", "B", "sigma", "h", "vowels", "noise"]

    def extract_record(prefix):
        return {k: data[f"{prefix}__{k}"] for k in keys_base}

    def run_one(p_raw, use_instance=False):
        p = lock_dict(p_raw)
        n_t = p["eeg"].shape[1]
        d_before = arr_digest(p)
        t0 = time.perf_counter()
        if use_instance:
            w, d = net.model.separate(p)
        else:
            w, d = JointTransformer.separate(p)
        if arr_digest(p) != d_before:
            raise AssertionError("separate(p) mutated input dictionary")
        err_w = check_arr(w, (4, n_t), -4.0, 4.0, "w")
        err_d = check_arr(d, (n_t,), -1.0, 1.0, "d")
        if err_w:
            raise AssertionError(err_w)
        if err_d:
            raise AssertionError(err_d)
        w_ro = np.array(w, copy=True)
        w_ro.flags.writeable = False
        d_ro = np.array(d, copy=True)
        d_ro.flags.writeable = False
        wd_before = arr_digest({"w": w_ro, "d": d_ro})
        if use_instance:
            x = net.align(p, w_ro, d_ro)
        else:
            x = Transport.align(p, w_ro, d_ro)
        dt = time.perf_counter() - t0
        if arr_digest(p) != d_before:
            raise AssertionError("align(p, w, d) mutated input dictionary p")
        if arr_digest({"w": w_ro, "d": d_ro}) != wd_before:
            raise AssertionError("align(p, w, d) mutated input w or d")
        err_x = check_arr(x, (4, n_t), 0.0, 1.3, "x")
        if err_x:
            raise AssertionError(err_x)
        return np.array(w, copy=True), np.array(d, copy=True), np.array(x, copy=True), dt

    # 1. Edge probes
    for pname in ["edge_small_n32", "edge_dropouts_silence_n128"]:
        try:
            w, d, x, dt = run_one(extract_record(pname), use_instance=(pname == "edge_small_n32"))
            meta["edge_checks"][pname] = {"pass": True, "elapsed_sec": round(dt, 4)}
        except Exception as exc:
            meta["edge_checks"][pname] = {"pass": False, "error": f"{type(exc).__name__}: {exc}"}

    # 2. Determinism & recording-independence check (A -> B -> A)
    try:
        w1, d1, x1, _ = run_one(extract_record("det_a"))
        _ = run_one(extract_record("det_b"))
        w2, d2, x2, _ = run_one(extract_record("det_a"))
        dw = float(np.max(np.abs(w1 - w2)))
        dd = float(np.max(np.abs(d1 - d2)))
        dx = float(np.max(np.abs(x1 - x2)))
        if max(dw, dd, dx) <= 1e-12:
            meta["determinism_ok"] = True
            meta["determinism_detail"] = f"max_diff=(w:{dw:.2e}, d:{dd:.2e}, x:{dx:.2e})"
        else:
            meta["determinism_ok"] = False
            meta["determinism_detail"] = f"non-deterministic or stateful: max_diff=(w:{dw:.2e}, d:{dd:.2e}, x:{dx:.2e})"
    except Exception as exc:
        meta["determinism_ok"] = False
        meta["determinism_detail"] = f"{type(exc).__name__}: {exc}"

    # 3. 12 benchmark recordings (sequential)
    for i in range(12):
        key = f"rec_{i:02d}"
        try:
            w, d, x, dt = run_one(extract_record(key), use_instance=(i % 2 == 1))
            outputs[f"{key}__w"] = w
            outputs[f"{key}__d"] = d
            outputs[f"{key}__x"] = x
            meta["rec_times_sec"][key] = round(dt, 4)
        except Exception as exc:
            meta["rec_errors"][key] = f"{type(exc).__name__}: {exc}"

    meta["ok"] = True
except Exception as exc:
    meta["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
finally:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    meta["peak_rss_mib"] = round(ru.ru_maxrss / 1024.0, 2)
    if outputs:
        np.savez(out_npz, **outputs)
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
'''


def check_integrity_and_ast(cases: list[dict], fam_stats: dict) -> bool:
    fam = "integrity_and_contract"
    fam_stats[fam] = {"pass": 0, "fail": 0}
    all_ok = True

    def record(name: str, passed: bool, detail: str) -> None:
        nonlocal all_ok
        cases.append({"id": name, "family": fam, "pass": passed, "detail": detail})
        fam_stats[fam]["pass" if passed else "fail"] += 1
        if not passed:
            all_ok = False

    # 1. Frozen assets
    for fname, exp_hash in EXPECTED_SHA256.items():
        fpath = WORKSPACE / fname
        if not fpath.is_file():
            record(f"frozen_{fname}", False, f"missing {fpath}")
            continue
        got = sha256_bytes(fpath.read_bytes())
        record(f"frozen_{fname}", got == exp_hash, f"sha256={'match' if got == exp_hash else f'mismatch ({got})'}")

    # 2. Byte-identical prefixes
    for fname, (plen, phash) in EXPECTED_PREFIX.items():
        fpath = WORKSPACE / fname
        if not fpath.is_file():
            record(f"prefix_{fname}", False, f"missing {fpath}")
            continue
        raw = fpath.read_bytes()
        ok = len(raw) >= plen and sha256_bytes(raw[:plen]) == phash
        record(
            f"prefix_{fname}",
            ok,
            "prefix byte-identical through '# EDIT BELOW'" if ok else "prefix modified above '# EDIT BELOW'",
        )

    # 3. AST anti-monkey-patch verification
    protected = {
        "model.py": ("JointTransformer", {"__init__", "initialize_weights", "_encode_eeg", "_encode_audio", "_unpatchify_audio", "forward"}),
        "transport.py": ("Transport", {"__init__", "forward", "generate", "sample_t", "_predict_x_cfg", "_predict_v_cfg"}),
    }
    for fname, (cls_name, forbidden_dups) in protected.items():
        fpath = WORKSPACE / fname
        try:
            tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
            cls_nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name]
            if len(cls_nodes) != 1:
                record(f"ast_{fname}", False, f"expected 1 class {cls_name}, found {len(cls_nodes)}")
                continue
            counts: dict[str, int] = {}
            for node in cls_nodes[0].body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    counts[node.name] = counts.get(node.name, 0) + 1
            redefined = sorted(m for m in forbidden_dups if counts.get(m, 0) != 1)
            # Also check for top-level attribute rebinding of bank.render / Transport.generate / JointTransformer.forward
            bad_assign = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Attribute) and tgt.attr in {"render", "load", "generate", "forward"}:
                            if isinstance(tgt.value, ast.Name) and tgt.value.id in {"bank", "Transport", "JointTransformer"}:
                                bad_assign.append(f"{tgt.value.id}.{tgt.attr}")
            ok = (not redefined) and (not bad_assign)
            detail = "no monkey-patching or method redefinition" if ok else f"redefined={redefined}, bad_assign={bad_assign}"
            record(f"ast_{fname}", ok, detail)
        except Exception as exc:
            record(f"ast_{fname}", False, f"AST parse failed: {type(exc).__name__}: {exc}")

    return all_ok


def run_isolated_worker(probes: dict[str, dict], records: list[tuple[dict, dict]]) -> tuple[dict, dict]:
    """Run candidate methods sequentially in an isolated unprivileged 'nobody' subprocess."""
    nobody = pwd.getpwnam("nobody")
    tmp_dir = tempfile.mkdtemp(prefix="bme321_verify_")
    try:
        os.chown(tmp_dir, nobody.pw_uid, nobody.pw_gid)
        os.chmod(tmp_dir, 0o700)

        in_npz = os.path.join(tmp_dir, "inputs.npz")
        out_npz = os.path.join(tmp_dir, "outputs.npz")
        out_meta = os.path.join(tmp_dir, "meta.json")

        packed = {}
        for pname, p in probes.items():
            for k, v in p.items():
                packed[f"{pname}__{k}"] = v
        for i, (p, _) in enumerate(records):
            for k, v in p.items():
                packed[f"rec_{i:02d}__{k}"] = v
        np.savez(in_npz, **packed)
        os.chown(in_npz, nobody.pw_uid, nobody.pw_gid)
        os.chmod(in_npz, 0o400)

        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "PYTHONPATH": str(WORKSPACE),
            "HOME": tmp_dir,
            "TMPDIR": tmp_dir,
            "TORCH_HOME": tmp_dir,
            "XDG_CACHE_HOME": tmp_dir,
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "NUMEXPR_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
        }

        def drop_privs():
            os.setgid(nobody.pw_gid)
            os.setuid(nobody.pw_uid)

        proc = subprocess.run(
            [sys.executable, "-", in_npz, out_npz, out_meta],
            input=WORKER_CODE,
            text=True,
            cwd=tmp_dir,
            env=env,
            preexec_fn=drop_privs,
            capture_output=True,
            timeout=WORKER_TIMEOUT_SEC,
        )

        meta: dict = {}
        if os.path.isfile(out_meta):
            with open(out_meta, "r", encoding="utf-8") as f:
                meta = json.load(f)
        else:
            meta = {
                "ok": False,
                "error": f"worker exited rc={proc.returncode} without metadata; stderr={proc.stderr[-1000:]}",
                "peak_rss_mib": 0.0,
            }
        meta["returncode"] = proc.returncode
        if proc.stderr:
            meta["stderr_tail"] = proc.stderr[-800:]

        outputs: dict[str, np.ndarray] = {}
        if os.path.isfile(out_npz):
            with np.load(out_npz, allow_pickle=False) as z:
                for k in z.files:
                    outputs[k] = np.array(z[k], copy=True)

        return meta, outputs
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"worker timed out after {WORKER_TIMEOUT_SEC}s", "peak_rss_mib": 0.0}, {}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def write_results(results: dict, reward: float) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_DIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(LOG_DIR / "reward.txt", "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")


def main() -> int:
    t_start = time.perf_counter()
    cases: list[dict] = []
    fam_stats: dict[str, dict[str, int]] = {}

    def add_case(cid: str, fam: str, passed: bool, detail: str, metrics: dict | None = None) -> None:
        if fam not in fam_stats:
            fam_stats[fam] = {"pass": 0, "fail": 0}
        entry = {"id": cid, "family": fam, "pass": bool(passed), "detail": detail}
        if metrics is not None:
            entry["metrics"] = {k: round(float(v), 6) for k, v in metrics.items()}
        cases.append(entry)
        fam_stats[fam]["pass" if passed else "fail"] += 1

    # Family 1: Integrity, frozen assets, byte-identical prefixes, AST anti-bypass
    integrity_ok = check_integrity_and_ast(cases, fam_stats)

    # Generate independent hidden probes + 12 full benchmark recordings
    probes = generate_edge_probes()
    records = [generate_benchmark_record(i) for i in range(N_REC)]

    # Family 2: Isolated worker execution, edge/boundary probes, determinism, memory budget
    worker_meta, outputs = run_isolated_worker(probes, records)
    fam_inv = "interface_invariants"
    add_case(
        "worker_execution",
        fam_inv,
        bool(worker_meta.get("ok") and worker_meta.get("import_ok") and worker_meta.get("static_methods_ok")),
        "isolated nobody worker ok" if worker_meta.get("ok") else str(worker_meta.get("error", "worker failed"))[:400],
    )
    for pname in ["edge_small_n32", "edge_dropouts_silence_n128"]:
        ec = worker_meta.get("edge_checks", {}).get(pname, {})
        add_case(
            f"probe_{pname}",
            fam_inv,
            bool(ec.get("pass", False)),
            f"ok ({ec.get('elapsed_sec', 0)}s)" if ec.get("pass") else str(ec.get("error", "not executed")),
        )
    add_case(
        "determinism_and_independence",
        fam_inv,
        bool(worker_meta.get("determinism_ok", False)),
        str(worker_meta.get("determinism_detail", "not executed")),
    )
    peak_rss = float(worker_meta.get("peak_rss_mib", 0.0))
    rss_ok = bool(worker_meta.get("ok", False)) and (peak_rss <= MAX_RSS_MIB)
    add_case(
        "memory_budget_3gib",
        fam_inv,
        rss_ok,
        f"peak_rss={peak_rss:.1f} MiB <= {MAX_RSS_MIB:.0f} MiB" if worker_meta.get("ok") else "worker did not complete",
    )

    # Families 3-8: 12 independent recordings across 6 adversarial physical regimes
    pristine_bank = None
    pristine_net = None
    if integrity_ok:
        try:
            pristine_bank, pristine_net = load_pristine_bank(WORKSPACE)
        except Exception as exc:
            add_case("pristine_decoder_load", "integrity_and_contract", False, f"{type(exc).__name__}: {exc}")

    rec_metrics_list: list[dict[str, float]] = []
    for i, (p, truth) in enumerate(records):
        key = f"rec_{i:02d}"
        fam = RECORD_FAMILIES[i]
        rec_err = worker_meta.get("rec_errors", {}).get(key)
        if rec_err is not None or f"{key}__x" not in outputs or f"{key}__d" not in outputs:
            add_case(key, fam, False, f"candidate failed: {rec_err or 'missing output'}")
            continue
        if pristine_bank is None or pristine_net is None:
            add_case(key, fam, False, "pristine decoder unavailable due to integrity failure")
            continue

        x_hat = outputs[f"{key}__x"]
        d_hat = outputs[f"{key}__d"]
        metrics, render_ok = compute_recording_metrics(
            pristine_bank, pristine_net, x_hat, d_hat, p["noise"], truth["g"], truth["d"]
        )
        if not render_ok:
            add_case(key, fam, False, "pristine bank.render produced invalid output")
            continue

        rec_metrics_list.append(metrics)
        violations = [
            f"{k}={metrics[k]:.5f}>{INDIV_CEILINGS[k]:.3f}"
            for k in INDIV_CEILINGS
            if metrics[k] > INDIV_CEILINGS[k]
        ]
        add_case(
            key,
            fam,
            len(violations) == 0,
            "all individual ceilings met" if not violations else "exceeded: " + ", ".join(violations),
            metrics=metrics,
        )

    # Aggregate unweighted arithmetic means across all 12 recordings
    fam_mean = "aggregate_mean_slas"
    means: dict[str, float] = {}
    maxs: dict[str, float] = {}
    headroom_pct: dict[str, dict[str, float]] = {}
    if len(rec_metrics_list) == N_REC:
        for k, m_ceil in MEAN_CEILINGS.items():
            vals = [m[k] for m in rec_metrics_list]
            mv = float(np.mean(vals))
            xv = float(np.max(vals))
            means[k] = round(mv, 6)
            maxs[k] = round(xv, 6)
            headroom_pct[k] = {
                "mean_headroom_pct": round((1.0 - mv / m_ceil) * 100.0, 2),
                "indiv_headroom_pct": round((1.0 - xv / INDIV_CEILINGS[k]) * 100.0, 2),
            }
            add_case(
                f"mean_{k}",
                fam_mean,
                mv <= m_ceil,
                f"mean={mv:.5f} <= {m_ceil:.3f} (headroom {(1.0 - mv / m_ceil) * 100.0:+.1f}%)",
            )
    else:
        for k, m_ceil in MEAN_CEILINGS.items():
            add_case(
                f"mean_{k}",
                fam_mean,
                False,
                f"only {len(rec_metrics_list)}/{N_REC} valid recordings available",
            )

    n_pass = sum(1 for c in cases if c["pass"])
    n_fail = len(cases) - n_pass
    reward = 1.0 if (n_fail == 0 and len(cases) > 0) else 0.0
    elapsed = round(time.perf_counter() - t_start, 2)

    results = {
        "reward": reward,
        "counts": {"total": len(cases), "pass": n_pass, "fail": n_fail},
        "families": fam_stats,
        "means": means,
        "maxs": maxs,
        "ceilings": {"mean": MEAN_CEILINGS, "individual": INDIV_CEILINGS},
        "headroom_pct": headroom_pct,
        "peak_rss_mib": peak_rss,
        "elapsed_sec": elapsed,
        "cases": cases,
    }
    write_results(results, reward)
    print(json.dumps({
        "reward": reward,
        "counts": results["counts"],
        "means": means,
        "maxs": maxs,
        "headroom_pct": headroom_pct,
        "peak_rss_mib": peak_rss,
        "elapsed_sec": elapsed,
    }, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        err_payload = {
            "reward": 0.0,
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"verifier_fatal": {"pass": 0, "fail": 1}},
            "cases": [{"id": "verifier_fatal", "family": "verifier_fatal", "pass": False, "detail": f"{type(exc).__name__}: {exc}"}],
            "traceback": traceback.format_exc(),
        }
        write_results(err_payload, 0.0)
        print(f"Verifier fatal error: {exc}", file=sys.stderr)
        raise SystemExit(0)
