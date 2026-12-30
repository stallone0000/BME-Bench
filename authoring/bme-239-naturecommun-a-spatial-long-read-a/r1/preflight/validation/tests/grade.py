"""Causal verification of spatial molecule calls."""
import json
import os
import pickle
import select
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
import numpy as np

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TESTS_DIR)

import sim
import metrics

WORKSPACE_DIR = os.environ.get("VERIFIER_WORKSPACE", "/workspace")
LOGS_DIR = os.environ.get("VERIFIER_LOGS_DIR", "/logs/verifier")
DEADLINE_SEC = float(os.environ.get("VERIFIER_DEADLINE_SEC", "580.0"))
RESERVED_FILES = {"anchors.py", "families.py", "pipeline.py", "worker.py", "smoke.py"}


def read_exact_timeout(fd: int, n: int, deadline: float) -> bytes:
    chunks = []
    rem = n
    while rem > 0:
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("Whole-suite verification deadline exceeded")
        rlist, _, _ = select.select([fd], [], [], min(left, 1.0))
        if not rlist:
            continue
        b = os.read(fd, rem)
        if not b:
            raise EOFError("Worker exited unexpectedly")
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def recv_msg_timeout(fd: int, deadline: float):
    hdr = read_exact_timeout(fd, 8, deadline)
    (length,) = struct.unpack("!Q", hdr)
    payload = read_exact_timeout(fd, length, deadline)
    return pickle.loads(payload)


def send_msg_timeout(fd: int, obj, deadline: float) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    data = struct.pack("!Q", len(payload)) + payload
    view = memoryview(data)
    sent = 0
    total = len(view)
    while sent < total:
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("Whole-suite verification deadline exceeded during send")
        _, wlist, _ = select.select([], [fd], [], min(left, 1.0))
        if not wlist:
            continue
        n = os.write(fd, view[sent:])
        sent += n


def stage_clean_workspace(workspace_dir: str, clean_dir: str) -> tuple[bool, str]:
    """Copy regular top-level .py and .so files (excluding reserved) + fixed modules, then chmod a-w."""
    if not os.path.isdir(workspace_dir):
        return False, f"Workspace directory not found: {workspace_dir}"

    copied = set()
    for name in sorted(os.listdir(workspace_dir)):
        if name in RESERVED_FILES:
            continue
        if not (name.endswith(".py") or name.endswith(".so")):
            continue
        src = os.path.join(workspace_dir, name)
        st = os.lstat(src)
        if stat.S_ISLNK(st.st_mode):
            return False, f"Symlink forbidden by CONTRACT.md: {name}"
        if not stat.S_ISREG(st.st_mode):
            continue
        dst = os.path.join(clean_dir, name)
        shutil.copy2(src, dst)
        copied.add(name)

    for req in ("caller.py", "umi_filtering.py"):
        if req not in copied:
            return False, f"Required regular file missing in workspace: {req}"

    # Supply immutable original fixed modules
    fixed_dir = os.path.join(TESTS_DIR, "fixed_modules")
    for mod in ("anchors.py", "families.py", "pipeline.py"):
        shutil.copy2(os.path.join(fixed_dir, mod), os.path.join(clean_dir, mod))

    # Make clean_dir read-only (preserve execute bit on .so and directory)
    for name in os.listdir(clean_dir):
        p = os.path.join(clean_dir, name)
        mode = os.stat(p).st_mode
        os.chmod(p, mode & ~0o222)
    os.chmod(clean_dir, 0o555)
    return True, "ok"


def make_edge_panels():
    """Build boundary/invariant panels strictly within CONTRACT.md limits."""
    def make_clean_read(gene_id: int, tag: str, umi: str, blocks: list[tuple[int, int]],
                        rng: np.random.Generator, rc: bool = False):
        raw_tag = sim.PRIMER + tag[:8] + sim.LINKER + tag[8:] + umi + sim.TAIL
        obs_tag, obs_q = raw_tag, [18]*len(raw_tag)
        ins_len = sum(e - s for s, e in blocks)
        obs_ins = sim.random_dna(rng, ins_len)
        full_s = obs_tag + obs_ins
        full_q = obs_q + [15] * ins_len
        if rc:
            full_s = sim.revcomp(full_s)
            full_q = full_q[::-1]
        return (gene_id, blocks, full_s[:120] + full_s[-120:], full_q[:120] + full_q[-120:])

    # 1. Minimal 1 tag, 1 gene, 1 read
    rng1 = np.random.default_rng(99001)
    t1 = "ATCCTAGTGGTACA"
    u1 = "ACATTAGGC"
    r1 = [make_clean_read(0, t1, u1, [(20, 200), (400, 600)], rng1, rc=False)]
    p_min = ([t1], r1, [(0, t1, u1)])

    # 2. Hamming-1 tag pair, arbitrary gene ID 999, mixed orientation
    rng2 = np.random.default_rng(99002)
    t2a = "GCTAGCTAGCTAAC"
    t2b = "GCTAGCTAGCTAAG"
    u2a = "TTGCAACCA"
    u2b = "CCATGGAAC"
    r2 = [
        make_clean_read(999, t2a, u2a, [(50, 250), (500, 750)], rng2, rc=False),
        make_clean_read(999, t2a, u2a, [(52, 250), (500, 748)], rng2, rc=True),
        make_clean_read(999, t2b, u2b, [(100, 320), (600, 880), (1100, 1300)], rng2, rc=True),
        make_clean_read(999, t2b, u2b, [(100, 320), (600, 880)], rng2, rc=False),
    ]
    p_h1 = ([t2a, t2b], r2, [(999, t2a, u2a), (999, t2a, u2a), (999, t2b, u2b), (999, t2b, u2b)])

    # 3. Arbitrary non-contiguous / negative gene IDs
    rng3 = np.random.default_rng(99003)
    wl3 = [sim.random_dna(rng3,14) for _ in range(8)]
    r3, tr3 = [], []
    for gid in (-5, 1000003, 0):
        for k in range(4):
            t = wl3[k]
            u = sim.random_dna(rng3,7)+"CA"
            for rep in range(2):
                r3.append(make_clean_read(gid, t, u, [(40 + rep * 2, 240), (500, 720)], rng3, rc=(rep == 1)))
                tr3.append((gid, t, u))
    p_arb_gene = (wl3, r3, tr3)

    # 4. Max whitelist W=128 small panel
    rng4 = np.random.default_rng(99004)
    wl4 = [sim.random_dna(rng4,14) for _ in range(128)]
    r4, tr4 = [], []
    for k in range(12):
        gid = k % 4
        t = wl4[k * 7 % 128]
        u = sim.random_dna(rng4,7)+"CA"
        for rep in range(3):
            r4.append(make_clean_read(gid, t, u, [(60 + rep, 280), (520, 760)], rng4, rc=(rep % 2 == 1)))
            tr4.append((gid, t, u))
    p_max_wl = (wl4, r4, tr4)

    return p_min, p_h1, p_arb_gene, p_max_wl


def write_results(results: dict, reward: float) -> None:
    os.makedirs(LOGS_DIR, exist_ok=True)
    with open(os.path.join(LOGS_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, sort_keys=True)
    with open(os.path.join(LOGS_DIR, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")


def main():
    t_start = time.monotonic()
    deadline = t_start + DEADLINE_SEC
    cases = []
    families_summary = {}

    def record_case(cid: str, family: str, passed: bool, detail: str = "", extra: dict | None = None):
        entry = {"id": cid, "family": family, "passed": bool(passed), "detail": detail}
        if extra:
            entry.update(extra)
        cases.append(entry)
        fam = families_summary.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    clean_dir = tempfile.mkdtemp(prefix="bme239_eval_")
    proc = None
    req_w = None
    resp_r = None
    agg = {}
    regime_records = []
    try:
        # Step 1: Stage clean read-only workspace
        ok_stage, stage_msg = stage_clean_workspace(WORKSPACE_DIR, clean_dir)
        record_case("stage_workspace", "structural_invariants", ok_stage, stage_msg)
        if not ok_stage:
            raise RuntimeError(f"Workspace staging failed: {stage_msg}")

        # Step 2: Spawn persistent isolated worker
        req_r, req_w = os.pipe()
        resp_r, resp_w = os.pipe()
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
        }
        proc = subprocess.Popen(
            [sys.executable, "-I", os.path.join(TESTS_DIR, "worker.py"), clean_dir, str(req_r), str(resp_w)],
            pass_fds=(req_r, resp_w),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
            close_fds=True,
        )
        os.close(req_r)
        os.close(resp_w)

        init_resp = recv_msg_timeout(resp_r, deadline)
        if init_resp.get("status") != "ready":
            err = init_resp.get("error", "unknown init error")
            record_case("anti_bypass_and_init", "structural_invariants", False, err)
            raise RuntimeError(f"Worker init failed: {err}")
        record_case("anti_bypass_and_init", "structural_invariants", True, "inheritance and fixed hooks verified")

        def run_panel(wl, reads=None, *, catalog=None, waves=None):
            if waves is None:
                waves = [reads]
            calls = []
            for epoch, wave in enumerate(waves):
                req = {"cmd":"next", "reads":wave}
                if not epoch:
                    req.update(cmd="begin", whitelist=wl, catalog=catalog or {})
                send_msg_timeout(req_w, req, deadline)
                resp = recv_msg_timeout(resp_r, deadline)
                if resp.get("status") != "ok":
                    raise RuntimeError(resp.get("error", "worker error"))
                calls.append(resp["output"])
            return metrics.merge(wl, waves, calls)

        # Step 3: Suite A - Edge cases & determinism
        p_min, p_h1, p_arb_gene, p_max_wl = make_edge_panels()
        for cname, (wl, reads, truth) in [
            ("edge_minimal_1x1x1", p_min),
            ("edge_hamming1_pair", p_h1),
            ("edge_arbitrary_gene_ids", p_arb_gene),
            ("edge_max_whitelist_128", p_max_wl),
        ]:
            try:
                out = run_panel(wl, reads)
                metrics.score_panel(wl, reads, truth, out)
                record_case(cname, "structural_invariants", True, f"N={len(reads)} valid contract output")
            except Exception as e:
                record_case(cname, "structural_invariants", False, str(e))

        # Determinism check (same panel run twice in persistent worker)
        try:
            out_a = run_panel(p_h1[0], p_h1[1])
            out_b = run_panel(p_h1[0], p_h1[1])
            # Compare canonically sorted by (key, rep_id, member_ids) since dict order does not affect scores
            norm_a = sorted(out_a, key=lambda x: (x[1], x[0], x[2]))
            norm_b = sorted(out_b, key=lambda x: (x[1], x[0], x[2]))
            det_ok = (norm_a == norm_b)
            record_case("edge_determinism", "structural_invariants", det_ok,
                        "deterministic output" if det_ok else "non-deterministic output across repeated calls")
        except Exception as e:
            record_case("edge_determinism", "structural_invariants", False, str(e))

        # Split a gene across nonadjacent epochs. Exercise missing catalog
        # genes, skipped epochs, partial overlap and repeated construction.
        try:
            tags, reads, truth = p_h1
            extra = (12, *reads[1][1:])
            waves = [reads[:2], [extra], reads[2:3], reads[3:]]
            target = truth[:2] + [(12, *truth[1][1:])] + truth[2:]
            catalog = {999: ((*truth[0][1:], 2),)}
            runs = [run_panel(tags, catalog=catalog, waves=waves) for _ in range(2)]
            for output in runs:
                metrics.score_panel(tags, sum(waves, []), target, output)
            record_case("stream_restart", "structural_invariants",
                        sorted(runs[0]) == sorted(runs[1]), "repeat four epochs")
        except Exception as e:
            record_case("stream_restart", "structural_invariants", False, str(e))

        # Each batch is sent only after the preceding one has been committed.
        regime_records = []
        regime_means = []
        all_panels_valid = True

        for r_idx, cfg in enumerate(sim.REGIMES):
            rname = cfg[0]
            panel_scores = []
            panel_errors = []
            for p_idx in range(sim.PANELS):
                seed = 479400972 + r_idx * 100 + p_idx
                wl, short, waves, truth = sim.generate_panel(cfg, seed)
                reads = sum(waves, [])
                try:
                    out = run_panel(wl, catalog=short, waves=waves)
                    sc = metrics.score_panel(wl, reads, truth, out)
                    panel_scores.append(sc)
                except Exception as e:
                    panel_errors.append(f"p{p_idx}:{e}")
                    all_panels_valid = False
                    break

            if panel_errors:
                record_case(f"regime_{rname}", rname, False, "; ".join(panel_errors))
                regime_records.append({"name": rname, "error": "; ".join(panel_errors)})
                # Still record placeholder so we can abort cleanly
                continue

            rm = {
                k: sum(ps[k] for ps in panel_scores) / sim.PANELS
                for k in ("spatial", "identity", "family", "phantom", "lost_rep")
            }
            regime_means.append(rm)
            reg_fails = []
            for k, reg_lim in metrics.LIMITS[rname].items():
                if rm[k] > reg_lim:
                    reg_fails.append(f"{k}={rm[k]:.6f}>{reg_lim}")
            reg_ok = (len(reg_fails) == 0)
            record_case(
                f"regime_{rname}",
                rname,
                reg_ok,
                "all 5 regime limits met" if reg_ok else ", ".join(reg_fails),
                extra={"metrics": rm, "panels": panel_scores},
            )
            regime_records.append({"name": rname, "metrics": rm, "passed": reg_ok, "failures": reg_fails})

        agg = {}
        if all_panels_valid and len(regime_means) == len(sim.REGIMES):
            agg = metrics.aggregate_regimes(regime_means)
            for k, agg_lim in metrics.LIMITS["pooled"].items():
                ok_k = (agg[k] <= agg_lim)
                headroom_pct = 100.0 * (agg_lim - agg[k]) / agg_lim
                record_case(
                    f"aggregate_{k}",
                    "aggregates",
                    ok_k,
                    f"{k}={agg[k]:.6f} <= {agg_lim} (headroom {headroom_pct:.1f}%)",
                    extra={"value": agg[k], "limit": agg_lim, "headroom_pct": headroom_pct},
                )
        else:
            record_case("aggregates_incomplete", "aggregates", False, "Not all regimes completed validly")

        # Send clean quit
        try:
            send_msg_timeout(req_w, {"cmd": "quit"}, time.monotonic() + 2.0)
        except Exception:
            pass

    except Exception as e:
        record_case("grader_runtime", "structural_invariants", False, f"{type(e).__name__}: {e}")
    finally:
        if req_w is not None:
            try:
                os.close(req_w)
            except OSError:
                pass
        if resp_r is not None:
            try:
                os.close(resp_r)
            except OSError:
                pass
        if proc is not None:
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        # Clean up read-only temp dir
        if os.path.isdir(clean_dir):
            try:
                os.chmod(clean_dir, 0o700)
                for fn in os.listdir(clean_dir):
                    os.chmod(os.path.join(clean_dir, fn), 0o600)
                shutil.rmtree(clean_dir, ignore_errors=True)
            except Exception:
                pass

    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0
    runtime_sec = time.monotonic() - t_start

    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "runtime_sec": round(runtime_sec, 3),
        "families": families_summary,
        "aggregates": agg,
        "regimes": regime_records,
        "cases": cases,
    }
    write_results(results, reward)
    print(f"Verification complete: pass={n_pass}/{total}, reward={reward:.1f}, time={runtime_sec:.2f}s")


if __name__ == "__main__":
    main()
