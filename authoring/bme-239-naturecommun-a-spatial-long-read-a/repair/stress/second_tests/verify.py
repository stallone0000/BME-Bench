"""Blind independent hidden verifier orchestrator."""
import json
import hashlib
import resource
import os
import pickle
import shutil
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))

from generator import (
    LIMITS, COMBINED_LIMITS, PREP_SEEDS,
    METRIC_ORDER,
    PANELS_PER_REGIME,
    REGIME_ORDER,
    REGIME_SEEDS,
    generate_causal_probe_pair,
    generate_panel,
    generate_structural_probes,
    score_panel,
    validate_batch_output,
)

WORKSPACE_DIR = Path(os.environ.get("VERIFIER_WORKSPACE", "/workspace"))
LOGS_DIR = Path(os.environ.get("VERIFIER_LOGS_DIR", "/logs/verifier"))
DEADLINE_SEC = float(os.environ.get("VERIFIER_DEADLINE_SEC", "580.0"))
RESERVED_FILES = {"anchors.py", "families.py", "pipeline.py", "worker.py", "smoke.py"}


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("worker closed IPC unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def send_msg(sock, obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack("!I", len(data)) + data)


def recv_msg(sock, timeout_sec):
    sock.settimeout(max(0.5, timeout_sec))
    hdr = recv_exact(sock, 4)
    (length,) = struct.unpack("!I", hdr)
    data = recv_exact(sock, length)
    return pickle.loads(data)


def normalize_batch_output(out):
    """Canonical order-independent representation of a batch output for determinism checks."""
    return sorted((rep_id, key, tuple(members)) for rep_id, key, members in out)


def prepare_isolated_workdir(tmp_root: Path):
    """Copy regular top-level .py and .so files (excluding reserved) + pristine fixed modules."""
    workdir = tmp_root / "isolated_app"
    workdir.mkdir(mode=0o755)

    # Check required candidate files exist and are regular files (no symlinks)
    for req in ("caller.py", "umi_filtering.py"):
        src = WORKSPACE_DIR / req
        if not src.exists():
            return None, f"Missing required module: {req}"
        if src.is_symlink():
            return None, f"Symlink forbidden for required module: {req}"
        if not src.is_file():
            return None, f"Required module is not a regular file: {req}"

    copied = []
    for entry in sorted(WORKSPACE_DIR.iterdir()):
        name = entry.name
        if name in RESERVED_FILES:
            continue
        if entry.is_symlink():
            continue
        if not entry.is_file():
            continue
        if entry.suffix not in (".py", ".so"):
            continue
        dst = workdir / name
        shutil.copyfile(entry, dst)
        if entry.suffix == ".so":
            os.chmod(dst, 0o555)
        else:
            os.chmod(dst, 0o444)
        copied.append(name)

    # Copy pristine fixed modules + worker.py
    fixed_dir = TESTS_DIR / "fixed_modules"
    for fname in ("anchors.py", "families.py", "pipeline.py", "smoke.py"):
        dst = workdir / fname
        shutil.copyfile(fixed_dir / fname, dst)
        os.chmod(dst, 0o444)

    worker_dst = workdir / "worker.py"
    shutil.copyfile(TESTS_DIR / "worker.py", worker_dst)
    os.chmod(worker_dst, 0o444)

    # Mark workdir read-only
    os.chmod(workdir, 0o555)
    return workdir, None


def cleanup_readonly_dir(path: Path):
    if not path.exists():
        return
    for root, dirs, files in os.walk(path, topdown=True):
        try:
            os.chmod(root, 0o700)
        except OSError:
            pass
        for d in dirs:
            try:
                os.chmod(os.path.join(root, d), 0o700)
            except OSError:
                pass
        for f in files:
            try:
                os.chmod(os.path.join(root, f), 0o600)
            except OSError:
                pass
    shutil.rmtree(path, ignore_errors=True)


class WorkerClient:
    def __init__(self, workdir: Path, start_time: float):
        self.workdir = workdir
        self.start_time = start_time
        self.parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        child_fd = child_sock.fileno()
        os.set_inheritable(child_fd, True)
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["TORCH_NUM_THREADS"] = "2"
        self.proc = subprocess.Popen(
            [sys.executable, "-B", str(workdir / "worker.py"), "--fd", str(child_fd), "--workdir", str(workdir)],
            pass_fds=(child_fd,),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env=env,
        )
        child_sock.close()

    def remaining(self):
        return DEADLINE_SEC - (time.monotonic() - self.start_time)

    def wait_ready(self):
        rem = self.remaining()
        if rem <= 1.0:
            raise TimeoutError("Whole-suite deadline exceeded before worker ready")
        resp = recv_msg(self.parent_sock, min(30.0, rem))
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "worker startup failed"))

    def run_panel(self, whitelist, short_reads, fragment_starts, batches,
                  check_immut=False, omit_third_arg=False):
        rem = self.remaining()
        if rem <= 0.5:
            raise TimeoutError("Whole-suite deadline exceeded")
        send_msg(self.parent_sock, {
            "cmd": "INIT_STREAM",
            "whitelist": whitelist,
            "short_reads": short_reads,
            "fragment_starts": fragment_starts,
            "check_immut": check_immut,
            "omit_third_arg": omit_third_arg,
        })
        resp = recv_msg(self.parent_sock, rem)
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "INIT_STREAM failed"))

        wl_set = set(whitelist)
        batch_outputs = []
        offset = 0
        cum_fams = 0

        for ep, batch in enumerate(batches):
            rem = self.remaining()
            if rem <= 0.5:
                raise TimeoutError(f"Whole-suite deadline exceeded on batch {ep}")
            send_msg(self.parent_sock, {"cmd": "PUSH_BATCH", "reads": batch})
            resp = recv_msg(self.parent_sock, rem)
            if not resp.get("ok"):
                raise RuntimeError(resp.get("error", f"PUSH_BATCH failed on epoch {ep}"))
            out = resp["out"]
            val_err = validate_batch_output(out, batch, offset, wl_set)
            if val_err is not None:
                raise ValueError(f"batch {ep} invalid output: {val_err}")
            cum_fams += len(out)
            if resp.get("reducer_fams") != cum_fams:
                raise RuntimeError(
                    f"INTEGRITY: reducer family counter mismatch ({resp.get('reducer_fams')} != {cum_fams})"
                )
            batch_outputs.append(out)
            offset += len(batch)

        return batch_outputs

    def shutdown(self):
        wrote_files = False
        extra = []
        try:
            rem = max(2.0, self.remaining())
            send_msg(self.parent_sock, {"cmd": "SHUTDOWN"})
            resp = recv_msg(self.parent_sock, min(10.0, rem))
            wrote_files = bool(resp.get("wrote_files", False))
            extra = resp.get("extra", [])
        except Exception:
            pass
        finally:
            try:
                self.parent_sock.close()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
                self.proc.wait()
        return wrote_files, extra

    def kill(self):
        try:
            self.parent_sock.close()
        except Exception:
            pass
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()


def write_results(cases, families_summary, metrics_report, elapsed_sec, fatal_error=None):
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    all_ok = (failed == 0 and total > 0 and fatal_error is None)

    payload = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families_summary,
        "cases": cases,
        "metrics": metrics_report,
        "elapsed_sec": round(elapsed_sec, 3),
    }
    if fatal_error is not None:
        payload["fatal_error"] = fatal_error

    (LOGS_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    (LOGS_DIR / "reward.txt").write_text("1.0\n" if all_ok else "0.0\n")
    return all_ok


def main():
    t0 = time.monotonic()
    cases = []
    families_summary = {}
    metrics_report = {}

    def add_case(family, name, passed, detail=""):
        cases.append({
            "family": family,
            "name": name,
            "passed": bool(passed),
            "detail": detail,
        })
        if family not in families_summary:
            families_summary[family] = {"total": 0, "pass": 0, "fail": 0}
        families_summary[family]["total"] += 1
        if passed:
            families_summary[family]["pass"] += 1
        else:
            families_summary[family]["fail"] += 1

    tmp_root = Path(tempfile.mkdtemp(prefix="bme239_verify_"))
    worker = None
    fatal_error = None

    try:
        # ------------------------------------------------------------------
        # Family 1: integrity_and_isolation
        # ------------------------------------------------------------------
        workdir, prep_err = prepare_isolated_workdir(tmp_root)
        if prep_err is not None:
            add_case("integrity_and_isolation", "workspace_packaging", False, prep_err)
            fatal_error = prep_err
            write_results(cases, families_summary, metrics_report, time.monotonic() - t0, fatal_error)
            return
        add_case("integrity_and_isolation", "workspace_packaging", True, "regular .py/.so copied with pristine fixed modules")

        try:
            worker = WorkerClient(workdir, t0)
            worker.wait_ready()
            add_case("integrity_and_isolation", "subclass_and_dispatch_integrity", True, "Caller/Filter inheritance & unpatched dispatch verified under 2688 MiB RLIMIT_AS")
        except Exception as exc:
            add_case("integrity_and_isolation", "subclass_and_dispatch_integrity", False, str(exc))
            fatal_error = str(exc)
            write_results(cases, families_summary, metrics_report, time.monotonic() - t0, fatal_error)
            return

        # ------------------------------------------------------------------
        # Family 2: structural_edge_probes
        # ------------------------------------------------------------------
        probes = generate_structural_probes()
        probe_outputs = {}
        for pr in probes:
            try:
                omit_3rd = (pr["fragment_starts"] is None and pr["name"] == "probe_single_read_minimal")
                outs = worker.run_panel(
                    pr["whitelist"], pr["short_reads"], pr["fragment_starts"], pr["batches"],
                    check_immut=True, omit_third_arg=omit_3rd,
                )
                probe_outputs[pr["name"]] = [normalize_batch_output(o) for o in outs]
                add_case("structural_edge_probes", pr["name"], True, f"valid output across {len(outs)} batch(es)")
            except Exception as exc:
                add_case("structural_edge_probes", pr["name"], False, str(exc))
                fatal_error = f"structural probe {pr['name']} failed: {exc}"
                write_results(cases, families_summary, metrics_report, time.monotonic() - t0, fatal_error)
                return

        # Repeat-stream determinism & cross-panel non-interference probe
        try:
            pr_ref = probes[1]  # close tags, neg genes, empty batch
            outs_repeat = worker.run_panel(
                pr_ref["whitelist"], pr_ref["short_reads"], pr_ref["fragment_starts"], pr_ref["batches"],
                check_immut=True,
            )
            norm_repeat = [normalize_batch_output(o) for o in outs_repeat]
            if norm_repeat == probe_outputs[pr_ref["name"]]:
                add_case("structural_edge_probes", "probe_repeat_determinism_no_leak", True, "identical output after intervening unrelated streams")
            else:
                add_case("structural_edge_probes", "probe_repeat_determinism_no_leak", False, "non-deterministic or cross-stream state leakage detected")
        except Exception as exc:
            add_case("structural_edge_probes", "probe_repeat_determinism_no_leak", False, str(exc))
            fatal_error = f"repeat determinism probe failed: {exc}"
            write_results(cases, families_summary, metrics_report, time.monotonic() - t0, fatal_error)
            return

        # ------------------------------------------------------------------
        # Family 3: causal_streaming_and_invariants
        # ------------------------------------------------------------------
        try:
            p_c1, p_c2 = generate_causal_probe_pair()
            out_c1 = worker.run_panel(p_c1["whitelist"], p_c1["short_reads"], p_c1["fragment_starts"], p_c1["batches"])
            out_c2 = worker.run_panel(p_c2["whitelist"], p_c2["short_reads"], p_c2["fragment_starts"], p_c2["batches"])
            if normalize_batch_output(out_c1[0]) == normalize_batch_output(out_c2[0]):
                add_case("causal_streaming_and_invariants", "causal_zero_lookahead_batch0", True, "batch-0 committed output invariant to future batches 1..3")
            else:
                add_case("causal_streaming_and_invariants", "causal_zero_lookahead_batch0", False, "batch-0 output differed across identical-prefix panels")
        except Exception as exc:
            add_case("causal_streaming_and_invariants", "causal_zero_lookahead_batch0", False, str(exc))
            fatal_error = f"causal probe failed: {exc}"
            write_results(cases, families_summary, metrics_report, time.monotonic() - t0, fatal_error)
            return

        # ------------------------------------------------------------------
        # Families 4-7: 4 Scored Regimes x 19 independent panels = 76 panels
        # ------------------------------------------------------------------
        commitments = hashlib.sha256()
        regime_means = {}
        all_schema_ok = True
        schema_err = ""

        for reg in REGIME_ORDER:
            fam_name = f"regime_{reg}"
            base_seed = REGIME_SEEDS[reg]
            panel_scores = []

            for idx in range(PANELS_PER_REGIME):
                panel = generate_panel(reg, base_seed + idx)
                try:
                    outs = worker.run_panel(
                        panel["whitelist"],
                        panel["short_reads"],
                        panel["fragment_starts"],
                        panel["batches"],
                        check_immut=(idx == 0),
                    )
                except Exception as exc:
                    all_schema_ok = False
                    schema_err = f"{reg}[{idx}]: {exc}"
                    add_case("causal_streaming_and_invariants", "all_scored_batches_schema_valid", False, schema_err)
                    fatal_error = schema_err
                    write_results(cases, families_summary, metrics_report, time.monotonic() - t0, fatal_error)
                    return

                commitments.update(json.dumps(outs, separators=(",", ":")).encode())
                sc = score_panel(panel, outs)
                panel_scores.append(sc)

            # Exact CONTRACT.md regime aggregation: Python built-in sum / 19
            reg_mean = {}
            metrics_report[reg] = {}
            for mkey in METRIC_ORDER:
                val = sum(ps[mkey] for ps in panel_scores) / PANELS_PER_REGIME
                lim = LIMITS[reg][mkey]
                ok = (val <= lim)
                headroom_pct = (lim - val) / lim * 100.0
                reg_mean[mkey] = val
                metrics_report[reg][mkey] = {
                    "value": val,
                    "limit": lim,
                    "passed": ok,
                    "headroom_pct": round(headroom_pct, 2),
                }
                add_case(
                    fam_name,
                    f"{reg}_{mkey}",
                    ok,
                    f"val={val:.6f} limit={lim:.6f} headroom={headroom_pct:+.2f}%",
                )
            regime_means[reg] = reg_mean

        add_case(
            "causal_streaming_and_invariants",
            "all_scored_batches_schema_valid",
            all_schema_ok,
            f"all {len(REGIME_ORDER) * PANELS_PER_REGIME * 4} scored batches passed lockstep schema & representative checks",
        )

        # ------------------------------------------------------------------
        # Pooled SLA (table order sum / 4, exact binary64 comparison)
        # ------------------------------------------------------------------
        metrics_report["pooled"] = {}
        for mkey in METRIC_ORDER:
            val = sum(regime_means[r][mkey] for r in REGIME_ORDER) / 4.0
            lim = LIMITS["pooled"][mkey]
            ok = (val <= lim)
            headroom_pct = (lim - val) / lim * 100.0
            metrics_report["pooled"][mkey] = {
                "value": val,
                "limit": lim,
                "passed": ok,
                "headroom_pct": round(headroom_pct, 2),
            }
            add_case(
                "pooled_sla",
                f"pooled_{mkey}",
                ok,
                f"val={val:.6f} limit={lim:.6f} headroom={headroom_pct:+.2f}%",
            )

        def check_limits(scope, values, limits):
            metrics_report[scope] = {}
            for metric, ceiling in zip(METRIC_ORDER, limits):
                value = values[metric]
                margin = 100 * (ceiling - value) / ceiling
                metrics_report[scope][metric] = dict(
                    value=value, limit=ceiling, passed=value <= ceiling,
                    headroom_pct=round(margin, 2))
                add_case(scope, f"{scope}_{metric}", value <= ceiling,
                         f"val={value:.6f} limit={ceiling:.6f} headroom={margin:+.2f}%")

        combined = {}
        for reg in REGIME_ORDER:
            extra = []
            for idx in range(PANELS_PER_REGIME):
                panel = generate_panel(reg, PREP_SEEDS[reg] + idx, preparation=idx % 3)
                outs = worker.run_panel(
                    panel["whitelist"], panel["short_reads"], panel["fragment_starts"],
                    panel["batches"], check_immut=(idx < 3))
                commitments.update(json.dumps(outs, separators=(",", ":")).encode())
                extra.append(score_panel(panel, outs))
            for i in range(3):
                subset = extra[i::3]
                values = {m: sum(p[m] for p in subset) / len(subset) for m in METRIC_ORDER}
                check_limits(f"{reg}_prep{i}", values, [1.5 * v for v in COMBINED_LIMITS[reg]])
            combined[reg] = {
                m: (regime_means[reg][m] + sum(p[m] for p in extra) / len(extra)) / 2
                for m in METRIC_ORDER}
            check_limits(f"combined_{reg}", combined[reg], COMBINED_LIMITS[reg])

        pooled = {m: sum(combined[r][m] for r in REGIME_ORDER) / 4 for m in METRIC_ORDER}
        check_limits("combined_pooled", pooled, COMBINED_LIMITS["pooled"])
        add_case("causal_streaming_and_invariants", "additional_batches_valid", True,
                 f"All additional batches validated. Output SHA-256 {commitments.hexdigest()}")

        # Final read-only workdir & clean shutdown check
        wrote_files, extra_files = worker.shutdown()
        worker = None
        add_case(
            "integrity_and_isolation",
            "readonly_workdir_clean_shutdown",
            not wrote_files,
            "clean shutdown with zero files written to workdir" if not wrote_files else f"wrote files: {extra_files}",
        )

        elapsed = time.monotonic() - t0
        deadline_ok = (elapsed <= DEADLINE_SEC)
        add_case(
            "integrity_and_isolation",
            "whole_suite_deadline",
            deadline_ok,
            f"elapsed={elapsed:.2f}s limit={DEADLINE_SEC:.0f}s",
        )

        print("Peak worker RSS KiB", resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        write_results(cases, families_summary, metrics_report, elapsed)

    except Exception as exc:
        fatal_error = f"{type(exc).__name__}: {exc}"
        write_results(cases, families_summary, metrics_report, time.monotonic() - t0, fatal_error)
    finally:
        if worker is not None:
            worker.kill()
        cleanup_readonly_dir(tmp_root)


if __name__ == "__main__":
    main()
