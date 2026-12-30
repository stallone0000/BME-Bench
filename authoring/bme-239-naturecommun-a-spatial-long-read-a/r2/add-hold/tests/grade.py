"""Independent hidden verifier for spatial long-read molecule calling."""
from __future__ import annotations

import json
import hashlib
from concurrent.futures import ThreadPoolExecutor
import os
import pickle
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Tuple

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TESTS_DIR)
import sim

RESERVED_FILES = {"anchors.py", "families.py", "pipeline.py", "worker.py", "smoke.py"}
VALID_BASES = set("ACGT")
VALID_NON_T = set("ACG")
DEADLINE_SEC = 580.0


def _valid_umi(u: str) -> bool:
    if type(u) is not str or len(u) != 9:
        return False
    return all(c in VALID_BASES for c in u[:7]) and all(c in VALID_NON_T for c in u[7:])


def _read_exact(rfile, n: int):
    chunks = []
    rem = n
    while rem > 0:
        chunk = rfile.read(rem)
        if not chunk:
            return None
        chunks.append(chunk)
        rem -= len(chunk)
    return b"".join(chunks)


def _send_msg(wfile, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    buf = struct.pack("!I", len(payload)) + payload
    mv = memoryview(buf)
    sent = 0
    while sent < len(buf):
        n = wfile.write(mv[sent:])
        if n is None or n == 0:
            raise BrokenPipeError("short write on IPC pipe")
        sent += n
    wfile.flush()


def _recv_msg(rfile):
    hdr = _read_exact(rfile, 4)
    if hdr is None:
        return None
    (length,) = struct.unpack("!I", hdr)
    data = _read_exact(rfile, length)
    if data is None:
        return None
    return pickle.loads(data)


def _stage_clean_dir(workspace_dir: str) -> str:
    """Copy ONLY regular top-level .py/.so files (excluding reserved & symlinks) + canonical fixed modules."""
    clean_dir = tempfile.mkdtemp(prefix="bme_clean_")
    for entry in os.scandir(workspace_dir):
        if entry.is_symlink():
            continue
        if not entry.is_file(follow_symlinks=False):
            continue
        name = entry.name
        if name in RESERVED_FILES:
            continue
        if name.endswith(".py") or name.endswith(".so"):
            shutil.copy2(entry.path, os.path.join(clean_dir, name))

    fixed_dir = os.path.join(TESTS_DIR, "fixed")
    for fname in ("anchors.py", "families.py", "pipeline.py"):
        shutil.copy2(os.path.join(fixed_dir, fname), os.path.join(clean_dir, fname))

    # Make staged files and directory read-only to enforce read-only workspace contract
    for root, dirs, files in os.walk(clean_dir):
        for fn in files:
            p = os.path.join(root, fn)
            os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    os.chmod(clean_dir, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    return clean_dir


def _cleanup_dir(path: str):
    if not path or not os.path.exists(path):
        return
    try:
        os.chmod(path, 0o700)
        for root, dirs, files in os.walk(path):
            for d in dirs:
                os.chmod(os.path.join(root, d), 0o700)
            for fn in files:
                os.chmod(os.path.join(root, fn), 0o600)
        shutil.rmtree(path, ignore_errors=True)
    except Exception:
        pass


class WorkerClient:
    def __init__(self, clean_dir: str):
        self.clean_dir = clean_dir
        self.p2c_r, self.p2c_w = os.pipe()
        self.c2p_r, self.c2p_w = os.pipe()
        os.set_inheritable(self.p2c_r, True)
        os.set_inheritable(self.c2p_w, True)

        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
        }
        worker_script = os.path.join(TESTS_DIR, "worker.py")
        self.proc = subprocess.Popen(
            [sys.executable, "-I", worker_script, clean_dir, str(self.p2c_r), str(self.c2p_w)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            pass_fds=(self.p2c_r, self.c2p_w),
            env=env,
        )
        os.close(self.p2c_r)
        os.close(self.c2p_w)
        self.wfile = os.fdopen(self.p2c_w, "wb", buffering=0)
        self.rfile = os.fdopen(self.c2p_r, "rb", buffering=0)
        self.peak_rss_kb = 0

    def call(self, msg):
        _send_msg(self.wfile, msg)
        resp = _recv_msg(self.rfile)
        if resp is None:
            rc = self.proc.poll()
            err_tail = ""
            try:
                err_tail = self.proc.stderr.read().decode("utf-8", errors="replace")[-600:]
            except Exception:
                pass
            raise RuntimeError(f"Worker died unexpectedly (rc={rc}): {err_tail}")
        if resp[0] != "ok":
            raise RuntimeError(f"Worker error: {resp[1]}")
        if len(resp) >= 3 and isinstance(resp[2], int):
            self.peak_rss_kb = max(self.peak_rss_kb, resp[2])
        return resp[1]

    def close(self):
        try:
            _send_msg(self.wfile, ("shutdown",))
            _recv_msg(self.rfile)
        except Exception:
            pass
        for f in (self.wfile, self.rfile):
            try:
                f.close()
            except Exception:
                pass
        try:
            self.proc.wait(timeout=3)
        except Exception:
            try:
                self.proc.kill()
                self.proc.wait(timeout=3)
            except Exception:
                pass


def validate_and_run_panel(
    worker: WorkerClient,
    whitelist: List[str],
    short_reads: dict,
    batches: List[List[Tuple]],
    starts=None,
) -> Tuple[List[List[Tuple[int, Tuple[str, str], List[int]]]], str | None]:
    """Run one stream batch-by-batch (causal zero-lookahead) and strictly validate all CONTRACT.md invariants."""
    wl_set = set(whitelist)
    worker.call(("new_stream", whitelist, short_reads, starts))

    seen_reads_global = set()
    batch_outputs = []
    offset = 0

    for b_idx, batch in enumerate(batches):
        out = worker.call(("push", batch))
        b_len = len(batch)
        seen_reads_batch = set()
        seen_keys_batch = set()

        for rep_id, (tag, umi), members in out:
            if tag not in wl_set:
                return [], f"batch {b_idx}: tag not in whitelist"
            if not _valid_umi(umi):
                return [], f"batch {b_idx}: invalid UMI format {umi!r}"
            if not members:
                return [], f"batch {b_idx}: empty family members"

            prev_rid = -1
            fam_gene = None
            best_rank = None
            expected_rep = None

            for rid in members:
                if type(rid) is not int or rid < offset or rid >= offset + b_len:
                    return [], f"batch {b_idx}: read_id {rid} outside batch range [{offset}, {offset + b_len})"
                if rid <= prev_rid:
                    return [], f"batch {b_idx}: member_ids not strictly increasing"
                prev_rid = rid
                if rid in seen_reads_batch or rid in seen_reads_global:
                    return [], f"batch {b_idx}: duplicate read_id {rid}"
                seen_reads_batch.add(rid)
                seen_reads_global.add(rid)

                local_idx = rid - offset
                g_i, blks_i, _, _ = batch[local_idx]
                if fam_gene is None:
                    fam_gene = g_i
                elif g_i != fam_gene:
                    return [], f"batch {b_idx}: family mixes genes {fam_gene} and {g_i}"

                rk = (len(blks_i), blks_i[-1][1] - blks_i[0][0], -rid)
                if best_rank is None or rk > best_rank:
                    best_rank = rk
                    expected_rep = rid

            if rep_id != expected_rep:
                return [], f"batch {b_idx}: rep_id {rep_id} != expected {expected_rep}"

            bkey = (fam_gene, tag, umi)
            if bkey in seen_keys_batch:
                return [], f"batch {b_idx}: duplicate key {bkey} within same batch"
            seen_keys_batch.add(bkey)

        batch_outputs.append(out)
        offset += b_len

    return batch_outputs, None


def _canonicalize_outputs(batches, batch_outputs):
    """Order-independent canonical representation of stream outputs for determinism check."""
    res = []
    offset = 0
    for batch, out in zip(batches, batch_outputs):
        b_map = {}
        for rep_id, (tag, umi), members in out:
            g = batch[members[0] - offset][0]
            b_map[(g, tag, umi)] = (rep_id, tuple(members))
        res.append(b_map)
        offset += len(batch)
    return res


def main():
    workspace_dir = sys.argv[1] if len(sys.argv) > 1 else "/workspace"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "/logs/verifier"
    os.makedirs(out_dir, exist_ok=True)

    t0 = time.perf_counter()
    clean_dir = None
    worker = None
    producer = None

    cases = []
    families = {}
    metrics_summary = {}
    commitments = hashlib.sha256()
    fatal_error = None

    def add_case(family: str, name: str, passed: bool, detail: str = "", extra: dict | None = None):
        rec = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if extra:
            rec.update(extra)
        cases.append(rec)
        f = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        f["total"] += 1
        if passed:
            f["pass"] += 1
        else:
            f["fail"] += 1

    try:
        clean_dir = _stage_clean_dir(workspace_dir)
        worker = WorkerClient(clean_dir)

        # 1. Anti-bypass & integrity check
        try:
            worker.call(("check_integrity",))
            add_case("structural", "struct_anti_bypass", True, "Canonical inheritance and fixed modules verified")
        except Exception as exc:
            add_case("structural", "struct_anti_bypass", False, str(exc))
            fatal_error = f"Integrity check failed: {exc}"

        # 2. Structural & determinism probes
        if fatal_error is None:
            probes = sim.generate_structural_probes()
            probe_first_outputs = {}
            for pr in probes:
                if time.perf_counter() - t0 > DEADLINE_SEC:
                    fatal_error = "Deadline exceeded during structural probes"
                    break
                try:
                    outs, err = validate_and_run_panel(worker, pr["whitelist"], pr["short_reads"], pr["batches"])
                    if err:
                        add_case("structural", pr["name"], False, err)
                    else:
                        add_case("structural", pr["name"], True, f"Valid output ({sum(len(o) for o in outs)} batch families)")
                        if pr["name"] == "struct_close_tags":
                            probe_first_outputs["struct_close_tags"] = (pr, _canonicalize_outputs(pr["batches"], outs))
                except Exception as exc:
                    add_case("structural", pr["name"], False, str(exc))

            # Repeat struct_close_tags after intervening probes in the SAME interpreter to verify determinism & zero cross-panel leakage
            if "struct_close_tags" in probe_first_outputs and fatal_error is None:
                pr, first_canon = probe_first_outputs["struct_close_tags"]
                try:
                    outs2, err2 = validate_and_run_panel(worker, pr["whitelist"], pr["short_reads"], pr["batches"])
                    if err2:
                        add_case("structural", "struct_determinism_and_no_leak", False, err2)
                    else:
                        second_canon = _canonicalize_outputs(pr["batches"], outs2)
                        if first_canon == second_canon:
                            add_case("structural", "struct_determinism_and_no_leak", True, "Identical output after intervening panels in same worker")
                        else:
                            add_case("structural", "struct_determinism_and_no_leak", False, "Output differed on repeat stream (non-determinism or cross-panel leak)")
                except Exception as exc:
                    add_case("structural", "struct_determinism_and_no_leak", False, str(exc))
            else:
                add_case("structural", "struct_determinism_and_no_leak", False, "Skipped due to prior failure")

        # 3. Independent causal streams
        regime_panel_metrics: Dict[str, List[Dict[str, float]]] = {r: [] for r in sim.REGIME_ORDER}
        if fatal_error is None:
            # Generate the next independent panel on the parent side only.
            # The inference process still receives one committed batch at a time.
            producer = ThreadPoolExecutor(max_workers=1)
            jobs = iter((r,i) for r in sim.REGIME_ORDER for i in range(sim.PANELS))
            future = producer.submit(sim.generate_panel, *next(jobs))
            for reg in sim.REGIME_ORDER:
                for pidx in range(sim.PANELS):
                    if time.perf_counter() - t0 > DEADLINE_SEC:
                        fatal_error = f"Deadline exceeded before {reg}[{pidx}]"
                        break
                    panel = future.result()
                    assert (panel["regime"],panel["panel_idx"]) == (reg,pidx)
                    next_job = next(jobs,None)
                    if next_job is not None:
                        future = producer.submit(sim.generate_panel,*next_job)
                    try:
                        outs, err = validate_and_run_panel(
                            worker, panel["whitelist"], panel["short_reads"], panel["batches"], panel["starts"]
                        )
                        if err:
                            add_case(reg, f"{reg}_panel_{pidx}", False, err)
                            fatal_error = f"Invalid output on {reg}_panel_{pidx}: {err}"
                            break
                        m = sim.score_panel(panel["truth_by_read"], panel["blocks_by_read"], outs)
                        regime_panel_metrics[reg].append(m)
                        for out in outs:
                            commitments.update(json.dumps(sorted(out), separators=(",", ":")).encode("ascii"))
                        add_case(reg, f"{reg}_panel_{pidx}", True, "Scored", {"metrics": m})
                    except Exception as exc:
                        add_case(reg, f"{reg}_panel_{pidx}", False, str(exc))
                        fatal_error = f"Crash on {reg}_panel_{pidx}: {exc}"
                        break
                if fatal_error is not None:
                    break

        # 4. Compute regime means, pooled means, and check all exact binary64 limits
        if fatal_error is None:
            reg_means: Dict[str, Dict[str, float]] = {}
            for reg in sim.REGIME_ORDER:
                plist = regime_panel_metrics[reg]
                reg_means[reg] = {
                    k: sum(x[k] for x in plist) / len(plist) for k in sim.METRIC_ORDER
                }
            pooled = {
                k: sum(reg_means[r][k] for r in sim.REGIME_ORDER) / len(sim.REGIME_ORDER)
                for k in sim.METRIC_ORDER
            }
            reg_means["pooled"] = pooled
            metrics_summary = reg_means

            for scope in sim.REGIME_ORDER + ["pooled"]:
                fam_name = f"sla_{scope}"
                for k in sim.METRIC_ORDER:
                    val = reg_means[scope][k]
                    lim = sim.LIMITS[scope][k]
                    ok = (val <= lim)
                    headroom = (lim - val) / lim * 100.0
                    add_case(
                        fam_name,
                        f"limit_{scope}_{k}",
                        ok,
                        f"val={val:.6f} lim={lim:.6f} headroom={headroom:+.2f}%",
                        {"value": val, "limit": lim, "headroom_pct": headroom},
                    )
        else:
            # Record failed SLA placeholders so fail counts reflect incomplete run
            for scope in sim.REGIME_ORDER + ["pooled"]:
                fam_name = f"sla_{scope}"
                for k in sim.METRIC_ORDER:
                    add_case(fam_name, f"limit_{scope}_{k}", False, f"Aborted: {fatal_error}")

    except Exception as exc:
        fatal_error = f"Grader internal error: {type(exc).__name__}: {exc}"
        add_case("structural", "grader_execution", False, fatal_error)
    finally:
        peak_rss_mb = (worker.peak_rss_kb / 1024.0) if worker is not None else 0.0
        if worker is not None:
            worker.close()
        if producer is not None:
            producer.shutdown(wait=True)
        if clean_dir is not None:
            _cleanup_dir(clean_dir)

    runtime_sec = time.perf_counter() - t0
    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    all_ok = (failed == 0 and total > 0 and fatal_error is None)
    reward = 1.0 if all_ok else 0.0

    results = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "runtime_sec": round(runtime_sec, 3),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "fatal_error": fatal_error,
        "families": families,
        "metrics": metrics_summary,
        "commitment_sha256": commitments.hexdigest(),
        "cases": cases,
    }

    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(out_dir, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{reward}\n")

    print(f"Verification complete: reward={reward} pass={passed}/{total} fail={failed} time={runtime_sec:.1f}s peak_rss={peak_rss_mb:.1f}MB")


if __name__ == "__main__":
    main()
