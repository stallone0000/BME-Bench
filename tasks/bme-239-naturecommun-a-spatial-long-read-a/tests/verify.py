"""Independent verifier, strict validator, exact binary64 scorer, and report writer.

Strictly enforces CONTRACT.md:
- Clean isolated read-only execution directory with pristine fixed modules
- Persistent worker subprocess under RLIMIT_AS = 2688 MiB and 580s whole-suite deadline
- Online batch-by-batch RPC (future batches never visible before prior commit)
- Structural/boundary/malformed/determinism/immutability/anti-bypass checks
- Primary 4 regimes x 19 panels + Additional 4 regimes x 19 panels (3 prep conditions)
- Exact binary64 accumulation and unrounded limit checks
"""
from __future__ import annotations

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
from typing import Dict, List, Optional, Set, Tuple

from generator import REGIMES, build_structural_probes, generate_panel

METRICS = ("spatial", "family", "phantom", "lost_rep", "escape")
RESERVED_FILES = {"anchors.py", "families.py", "pipeline.py", "worker.py", "smoke.py"}
VALID_BASES = set("ACGT")
VALID_LAST2 = set("ACG")
PANELS_PER_REGIME = 19
DEADLINE_SEC = 580.0
MEM_LIMIT_MB = 2688

PRIMARY_LIMITS = {
    "wash":   (0.041292, 0.050731, 0.15389,  0.111781, 0.242333),
    "burst":  (0.049437, 0.080865, 0.186274, 0.129025, 0.270502),
    "crowd":  (0.056416, 0.098453, 0.246057, 0.175956, 0.364335),
    "reload": (0.054879, 0.071918, 0.197225, 0.137014, 0.293798),
    "pooled": (0.049825, 0.074474, 0.193221, 0.136578, 0.288795),
}

COMBINED_LIMITS = {
    "wash":   (0.022211, 0.049863, 0.030554, 0.069998, 0.154519),
    "burst":  (0.025051, 0.064112, 0.053481, 0.085910, 0.182569),
    "crowd":  (0.030309, 0.098437, 0.067676, 0.131243, 0.288435),
    "reload": (0.027607, 0.066193, 0.063099, 0.093804, 0.194836),
    "pooled": (0.025273, 0.065064, 0.049892, 0.089308, 0.190587),
}


def _is_valid_umi(umi: str) -> bool:
    return (
        type(umi) is str
        and len(umi) == 9
        and all(c in VALID_BASES for c in umi)
        and umi[7] in VALID_LAST2
        and umi[8] in VALID_LAST2
    )


class WorkerClient:
    def __init__(self, work_dir: str, worker_script: str, deadline_ts: float):
        self.work_dir = work_dir
        self.deadline_ts = deadline_ts
        self.p2w_r, self.p2w_w = os.pipe()
        self.w2p_r, self.w2p_w = os.pipe()
        self.stderr_file = tempfile.TemporaryFile(mode="w+b")

        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
        }
        self.proc = subprocess.Popen(
            [
                sys.executable, "-I", worker_script,
                "--work-dir", work_dir,
                "--in-fd", str(self.p2w_r),
                "--out-fd", str(self.w2p_w),
                "--mem-limit-mb", str(MEM_LIMIT_MB),
            ],
            pass_fds=(self.p2w_r, self.w2p_w),
            stdin=subprocess.DEVNULL,
            stdout=self.stderr_file,
            stderr=self.stderr_file,
            env=env,
            close_fds=True,
        )
        os.close(self.p2w_r)
        os.close(self.w2p_w)
        self.p2w_r = -1
        self.w2p_w = -1

        init_resp = self._recv()
        if not init_resp.get("ok"):
            raise RuntimeError(init_resp.get("error", "Worker failed to initialize"))

    def _remaining(self) -> float:
        rem = self.deadline_ts - time.monotonic()
        if rem <= 0:
            raise TimeoutError("Whole-suite verification deadline exceeded")
        return rem

    def _read_exact(self, n: int) -> bytes:
        chunks = []
        rem_bytes = n
        while rem_bytes > 0:
            timeout = self._remaining()
            rlist, _, _ = select.select([self.w2p_r], [], [], timeout)
            if not rlist:
                raise TimeoutError("Worker timed out waiting for response")
            data = os.read(self.w2p_r, rem_bytes)
            if not data:
                rc = self.proc.poll()
                raise RuntimeError(f"Worker exited unexpectedly (returncode={rc})")
            chunks.append(data)
            rem_bytes -= len(data)
        return b"".join(chunks)

    def _send(self, obj) -> None:
        payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        buf = struct.pack("!Q", len(payload)) + payload
        view = memoryview(buf)
        total = 0
        while total < len(buf):
            timeout = self._remaining()
            _, wlist, _ = select.select([], [self.p2w_w], [], timeout)
            if not wlist:
                raise TimeoutError("Worker timed out waiting to send command")
            n = os.write(self.p2w_w, view[total:])
            if n <= 0:
                raise BrokenPipeError("Worker pipe closed")
            total += n

    def _recv(self):
        hdr = self._read_exact(8)
        (length,) = struct.unpack("!Q", hdr)
        payload = self._read_exact(length)
        return pickle.loads(payload)

    def call(self, msg: dict) -> dict:
        self._send(msg)
        resp = self._recv()
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "Worker call failed"))
        return resp

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                try:
                    self._send({"op": "shutdown"})
                    self.proc.wait(timeout=2.0)
                except Exception:
                    self.proc.kill()
                    self.proc.wait(timeout=2.0)
        finally:
            for fd in (self.p2w_w, self.w2p_r, self.p2w_r, self.w2p_w):
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            try:
                self.stderr_file.close()
            except Exception:
                pass


def prepare_clean_workspace(workspace_dir: str, fixed_dir: str, tmp_root: str) -> str:
    """Copy allowed regular top-level .py/.so files and pristine fixed modules into read-only dir."""
    clean_dir = os.path.join(tmp_root, "clean_ws")
    os.makedirs(clean_dir, exist_ok=False)

    # Check required candidate files exist and are not symlinks
    for req in ("caller.py", "umi_filtering.py"):
        src = os.path.join(workspace_dir, req)
        if os.path.islink(src):
            raise RuntimeError(f"Symlink prohibited: {req}")
        if not os.path.isfile(src):
            raise RuntimeError(f"Required module missing: {req}")

    for entry in os.listdir(workspace_dir):
        full = os.path.join(workspace_dir, entry)
        if os.path.islink(full):
            if entry.endswith((".py", ".so")):
                raise RuntimeError(f"Top-level symlink prohibited: {entry}")
            continue
        if not os.path.isfile(full):
            continue
        if entry in RESERVED_FILES:
            continue
        if entry.endswith(".py") or entry.endswith(".so"):
            dst = os.path.join(clean_dir, entry)
            shutil.copy2(full, dst)

    # Copy pristine fixed modules
    for mod in ("anchors.py", "families.py", "pipeline.py"):
        shutil.copy2(os.path.join(fixed_dir, mod), os.path.join(clean_dir, mod))

    # Enforce read-only directory and files (.so needs execute bit for dlopen)
    for entry in os.listdir(clean_dir):
        p = os.path.join(clean_dir, entry)
        if entry.endswith(".so"):
            os.chmod(p, 0o555)
        else:
            os.chmod(p, 0o444)
    os.chmod(clean_dir, 0o555)
    return clean_dir


def restore_and_cleanup(tmp_root: str) -> None:
    if not os.path.isdir(tmp_root):
        return
    for root, dirs, files in os.walk(tmp_root, topdown=True):
        try:
            os.chmod(root, 0o755)
        except OSError:
            pass
        for d in dirs:
            try:
                os.chmod(os.path.join(root, d), 0o755)
            except OSError:
                pass
        for f in files:
            try:
                os.chmod(os.path.join(root, f), 0o644)
            except OSError:
                pass
    shutil.rmtree(tmp_root, ignore_errors=True)


def run_panel_on_worker(
    client: WorkerClient,
    whitelist: List[str],
    short_reads: dict,
    fragment_starts: Optional[dict],
    batches: List[list],
    check_immutability: bool = False,
) -> Tuple[Dict[Tuple[int, str, str], List[int]], Dict[Tuple[int, str, str], int]]:
    """Execute one panel batch-by-batch, strictly validating every batch output.

    Returns:
        global_families: dict (gene, tag, umi) -> list of reported read_ids across batches
        global_reps: dict (gene, tag, umi) -> best representative read_id across batch reps
    """
    wl_set = set(whitelist)
    client.call({
        "op": "init_stream",
        "whitelist": whitelist,
        "short_reads": short_reads,
        "fragment_starts": fragment_starts,
        "check_immutability": check_immutability,
    })

    global_families: Dict[Tuple[int, str, str], List[int]] = {}
    batch_reps: Dict[Tuple[int, str, str], List[int]] = {}
    read_meta: Dict[int, Tuple[int, int, int]] = {}  # read_id -> (gene, num_exons, span)

    offset = 0
    for batch_idx, batch in enumerate(batches):
        batch_end = offset + len(batch)
        batch_genes: Dict[int, int] = {}
        for idx, (gene, blocks, _seq, _q) in enumerate(batch, offset):
            span = blocks[-1][1] - blocks[0][0]
            read_meta[idx] = (gene, len(blocks), span)
            batch_genes[idx] = gene

        resp = client.call({
            "op": "push_batch",
            "reads": batch,
            "check_immutability": check_immutability,
        })
        out = resp["out"]

        seen_reads_in_batch: Set[int] = set()
        seen_gene_keys_in_batch: Set[Tuple[int, str, str]] = set()

        for rep_id, (tag, umi), member_ids in out:
            if tag not in wl_set:
                raise ValueError(f"Batch {batch_idx}: tag {tag!r} not in whitelist")
            if not _is_valid_umi(umi):
                raise ValueError(f"Batch {batch_idx}: invalid UMI format {umi!r}")
            if not member_ids:
                raise ValueError(f"Batch {batch_idx}: empty family membership")
            for a, b in zip(member_ids, member_ids[1:]):
                if a >= b:
                    raise ValueError(f"Batch {batch_idx}: member_ids not strictly increasing")

            first_rid = member_ids[0]
            if first_rid not in batch_genes:
                raise ValueError(f"Batch {batch_idx}: read_id {first_rid} not in current batch [{offset}, {batch_end})")
            gene = batch_genes[first_rid]

            for rid in member_ids:
                if rid not in batch_genes:
                    raise ValueError(f"Batch {batch_idx}: read_id {rid} not in current batch")
                if batch_genes[rid] != gene:
                    raise ValueError(f"Batch {batch_idx}: cross-gene family membership for read {rid}")
                if rid in seen_reads_in_batch:
                    raise ValueError(f"Batch {batch_idx}: duplicate read_id {rid} across families")
                seen_reads_in_batch.add(rid)

            gkey = (gene, tag, umi)
            if gkey in seen_gene_keys_in_batch:
                raise ValueError(f"Batch {batch_idx}: duplicate key {gkey} in same batch")
            seen_gene_keys_in_batch.add(gkey)

            # Verify batch representative matches fixed reducer ranking
            expected_rep = max(member_ids, key=lambda r: (read_meta[r][1], read_meta[r][2], -r))
            if rep_id != expected_rep:
                raise ValueError(f"Batch {batch_idx}: rep_id {rep_id} != expected {expected_rep}")

            global_families.setdefault(gkey, []).extend(member_ids)
            batch_reps.setdefault(gkey, []).append(rep_id)

        offset = batch_end

    global_reps: Dict[Tuple[int, str, str], int] = {}
    for gkey, reps in batch_reps.items():
        global_reps[gkey] = max(reps, key=lambda r: (read_meta[r][1], read_meta[r][2], -r))

    return global_families, global_reps


def score_panel(
    truth: dict,
    pred_families: Dict[Tuple[int, str, str], List[int]],
    pred_reps: Dict[Tuple[int, str, str], int],
) -> Tuple[float, float, float, float, float]:
    """Compute exact (spatial, family, phantom, lost_rep, escape) losses in binary64."""
    authentic_reads: Dict[int, Tuple[int, str, str]] = truth["authentic_reads"]
    recombinant_reads: Set[int] = truth["recombinant_reads"]
    true_families: Dict[Tuple[int, str, str], List[int]] = truth["true_families"]
    true_reps: Dict[Tuple[int, str, str], int] = truth["true_reps"]

    N = len(authentic_reads)
    C = len(recombinant_reads)
    T = set(true_families.keys())
    H = set(pred_families.keys())
    M = len(T)

    # Map each reported read_id -> predicted key and family set
    pred_key_by_read: Dict[int, Tuple[int, str, str]] = {}
    pred_set_by_key: Dict[Tuple[int, str, str], Set[int]] = {}
    for gkey, rids in pred_families.items():
        rset = set(rids)
        pred_set_by_key[gkey] = rset
        for rid in rids:
            pred_key_by_read[rid] = gkey

    true_set_by_key: Dict[Tuple[int, str, str], Set[int]] = {
        gkey: set(rids) for gkey, rids in true_families.items()
    }

    # Spatial & Family losses over authentic reads in increasing ID order
    wrong_tag_or_omitted = 0
    j_acc = 0.0
    for rid in sorted(authentic_reads.keys()):
        t_key = authentic_reads[rid]
        p_key = pred_key_by_read.get(rid)
        if p_key is None or p_key[1] != t_key[1]:
            wrong_tag_or_omitted += 1
        if p_key is not None:
            a_set = true_set_by_key[t_key]
            b_set = pred_set_by_key[p_key]
            inter = len(a_set & b_set)
            union = len(a_set | b_set)
            j_acc += inter / union
        else:
            j_acc += 0.0

    spatial_loss = wrong_tag_or_omitted / N
    family_loss = 1.0 - (j_acc / N)
    phantom_loss = len(H - T) / M

    R = {(gkey, rep) for gkey, rep in true_reps.items()}
    S = {(gkey, rep) for gkey, rep in pred_reps.items()}
    lost_rep_loss = len(R - S) / M

    escaped = sum(1 for rid in recombinant_reads if rid in pred_key_by_read)
    escape_loss = escaped / C

    return (spatial_loss, family_loss, phantom_loss, lost_rep_loss, escape_loss)


def main() -> int:
    t_start = time.monotonic()
    deadline_ts = t_start + DEADLINE_SEC

    workspace_dir = os.environ.get("BME_WORKSPACE", "/workspace")
    tests_dir = os.path.dirname(os.path.abspath(__file__))
    fixed_dir = os.path.join(tests_dir, "fixed_modules")
    worker_script = os.path.join(tests_dir, "worker.py")
    out_dir = os.environ.get("BME_VERIFIER_LOG_DIR", "/logs/verifier")
    os.makedirs(out_dir, exist_ok=True)

    cases: List[dict] = []
    families_summary: Dict[str, dict] = {}
    metrics_report: dict = {}
    fatal_error: Optional[str] = None

    def record_case(family: str, name: str, passed: bool, detail: dict) -> None:
        cases.append({
            "family": family,
            "name": name,
            "passed": bool(passed),
            "detail": detail,
        })
        fam = families_summary.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    tmp_root = tempfile.mkdtemp(prefix="bme239_verify_")
    client: Optional[WorkerClient] = None

    try:
        clean_dir = prepare_clean_workspace(workspace_dir, fixed_dir, tmp_root)
        client = WorkerClient(clean_dir, worker_script, deadline_ts)

        # ------------------------------------------------------------------
        # Family 1: structural_invariants (7 checks)
        # ------------------------------------------------------------------
        probes = build_structural_probes()
        probe_outputs = {}
        for probe in probes:
            pname = probe["name"]
            try:
                fams, reps = run_panel_on_worker(
                    client,
                    probe["whitelist"],
                    probe["short_reads"],
                    probe["fragment_starts"],
                    probe["batches"],
                    check_immutability=True,
                )
                probe_outputs[pname] = (
                    {k: sorted(v) for k, v in fams.items()},
                    dict(reps),
                )
                record_case("structural_invariants", pname, True, {"reported_families": len(fams)})
            except Exception as exc:
                record_case("structural_invariants", pname, False, {"error": str(exc)})
                raise

        # Determinism & no-leakage across panels in same persistent interpreter
        try:
            p_a = probes[1]  # close_tags_mixed_orientation_empty_batch
            fams_a2, reps_a2 = run_panel_on_worker(
                client,
                p_a["whitelist"],
                p_a["short_reads"],
                p_a["fragment_starts"],
                p_a["batches"],
                check_immutability=True,
            )
            norm_a2 = ({k: sorted(v) for k, v in fams_a2.items()}, dict(reps_a2))
            ok_det = (norm_a2 == probe_outputs[p_a["name"]])
            record_case(
                "structural_invariants",
                "determinism_and_no_panel_leakage",
                ok_det,
                {"match": ok_det},
            )
        except Exception as exc:
            record_case("structural_invariants", "determinism_and_no_panel_leakage", False, {"error": str(exc)})
            raise

        # Immutability + anti-bypass verified on all probes above (record explicit summary check)
        record_case(
            "structural_invariants",
            "anti_bypass_and_immutability",
            True,
            {"verified_probes": len(probes) + 1},
        )

        # Causal zero-lookahead check: identical batch 0 followed by diverging batches 1-3
        try:
            p_c1 = generate_panel("wash", 0, is_additional=False)
            p_c2 = generate_panel("reload", 0, is_additional=False)
            # Run batch 0 of p_c1 alone, then full p_c1 with normal batches 1-3 vs empty batches 1-3
            fams_b0_only, reps_b0_only = run_panel_on_worker(
                client,
                p_c1["whitelist"],
                p_c1["short_reads"],
                p_c1["fragment_starts"],
                [p_c1["batches"][0]],
                check_immutability=False,
            )
            fams_b0_plus_empty, reps_b0_plus_empty = run_panel_on_worker(
                client,
                p_c1["whitelist"],
                p_c1["short_reads"],
                p_c1["fragment_starts"],
                [p_c1["batches"][0], [], [], []],
                check_immutability=False,
            )
            ok_causal = (
                {k: sorted(v) for k, v in fams_b0_only.items()}
                == {k: sorted(v) for k, v in fams_b0_plus_empty.items()}
                and dict(reps_b0_only) == dict(reps_b0_plus_empty)
            )
            # Also verify no state leaks from p_c2 back into p_c1 batch 0
            run_panel_on_worker(
                client,
                p_c2["whitelist"],
                p_c2["short_reads"],
                p_c2["fragment_starts"],
                [p_c2["batches"][0]],
                check_immutability=False,
            )
            fams_b0_after, reps_b0_after = run_panel_on_worker(
                client,
                p_c1["whitelist"],
                p_c1["short_reads"],
                p_c1["fragment_starts"],
                [p_c1["batches"][0]],
                check_immutability=False,
            )
            ok_causal = ok_causal and (
                {k: sorted(v) for k, v in fams_b0_only.items()}
                == {k: sorted(v) for k, v in fams_b0_after.items()}
                and dict(reps_b0_only) == dict(reps_b0_after)
            )
            record_case(
                "structural_invariants",
                "causal_zero_lookahead_and_isolation",
                ok_causal,
                {"match": ok_causal},
            )
        except Exception as exc:
            record_case(
                "structural_invariants",
                "causal_zero_lookahead_and_isolation",
                False,
                {"error": str(exc)},
            )
            raise

        # ------------------------------------------------------------------
        # Families 2-5: primary_{wash,burst,crowd,reload} (19 panels each)
        # ------------------------------------------------------------------
        primary_regime_means: Dict[str, List[float]] = {}
        for regime in REGIMES:
            panel_scores = [[0.0] * PANELS_PER_REGIME for _ in range(5)]
            for idx in range(PANELS_PER_REGIME):
                panel = generate_panel(regime, idx, is_additional=False)
                fams, reps = run_panel_on_worker(
                    client,
                    panel["whitelist"],
                    panel["short_reads"],
                    panel["fragment_starts"],
                    panel["batches"],
                    check_immutability=(idx == 0),
                )
                losses = score_panel(panel["truth"], fams, reps)
                for m_i in range(5):
                    panel_scores[m_i][idx] = losses[m_i]

            means = [sum(panel_scores[m_i]) / PANELS_PER_REGIME for m_i in range(5)]
            primary_regime_means[regime] = means
            limits = PRIMARY_LIMITS[regime]
            fam_name = f"primary_{regime}"
            for m_i, m_name in enumerate(METRICS):
                val = means[m_i]
                lim = limits[m_i]
                record_case(
                    fam_name,
                    f"primary_{regime}_{m_name}",
                    val <= lim,
                    {"value": val, "limit": lim, "headroom": (lim - val) / lim if lim > 0 else 0.0},
                )

        # ------------------------------------------------------------------
        # Family 6: primary_pooled
        # ------------------------------------------------------------------
        primary_pooled = [
            sum(primary_regime_means[r][m_i] for r in REGIMES) / 4.0
            for m_i in range(5)
        ]
        for m_i, m_name in enumerate(METRICS):
            val = primary_pooled[m_i]
            lim = PRIMARY_LIMITS["pooled"][m_i]
            record_case(
                "primary_pooled",
                f"primary_pooled_{m_name}",
                val <= lim,
                {"value": val, "limit": lim, "headroom": (lim - val) / lim if lim > 0 else 0.0},
            )

        # ------------------------------------------------------------------
        # Family 7: robustness_prep_conditions (19 additional panels/regime)
        # ------------------------------------------------------------------
        additional_regime_means: Dict[str, List[float]] = {}
        combined_regime_means: Dict[str, List[float]] = {}
        cond_means_report: Dict[str, Dict[str, List[float]]] = {}

        for regime in REGIMES:
            panel_scores = [[0.0] * PANELS_PER_REGIME for _ in range(5)]
            for idx in range(PANELS_PER_REGIME):
                panel = generate_panel(regime, idx, is_additional=True)
                fams, reps = run_panel_on_worker(
                    client,
                    panel["whitelist"],
                    panel["short_reads"],
                    panel["fragment_starts"],
                    panel["batches"],
                    check_immutability=False,
                )
                losses = score_panel(panel["truth"], fams, reps)
                for m_i in range(5):
                    panel_scores[m_i][idx] = losses[m_i]

            comb_limits = COMBINED_LIMITS[regime]
            cond_means_report[regime] = {}

            # 3 preparation conditions: indices 0,3,6... (7); 1,4,7... (6); 2,5,8... (6)
            for cond in range(3):
                c_indices = [i for i in range(PANELS_PER_REGIME) if i % 3 == cond]
                c_means = [
                    sum(panel_scores[m_i][i] for i in c_indices) / len(c_indices)
                    for m_i in range(5)
                ]
                cond_means_report[regime][f"cond_{cond}"] = c_means
                for m_i, m_name in enumerate(METRICS):
                    val = c_means[m_i]
                    lim = 1.6 * comb_limits[m_i]
                    record_case(
                        "robustness_prep_conditions",
                        f"prep_{regime}_cond{cond}_{m_name}",
                        val <= lim,
                        {"value": val, "limit": lim, "headroom": (lim - val) / lim if lim > 0 else 0.0},
                    )

            add_means = [sum(panel_scores[m_i]) / PANELS_PER_REGIME for m_i in range(5)]
            additional_regime_means[regime] = add_means
            comb_means = [
                (primary_regime_means[regime][m_i] + add_means[m_i]) / 2.0
                for m_i in range(5)
            ]
            combined_regime_means[regime] = comb_means

            for m_i, m_name in enumerate(METRICS):
                val = comb_means[m_i]
                lim = comb_limits[m_i]
                record_case(
                    "robustness_prep_conditions",
                    f"combined_{regime}_{m_name}",
                    val <= lim,
                    {"value": val, "limit": lim, "headroom": (lim - val) / lim if lim > 0 else 0.0},
                )

        combined_pooled = [
            sum(combined_regime_means[r][m_i] for r in REGIMES) / 4.0
            for m_i in range(5)
        ]
        for m_i, m_name in enumerate(METRICS):
            val = combined_pooled[m_i]
            lim = COMBINED_LIMITS["pooled"][m_i]
            record_case(
                "robustness_prep_conditions",
                f"combined_pooled_{m_name}",
                val <= lim,
                {"value": val, "limit": lim, "headroom": (lim - val) / lim if lim > 0 else 0.0},
            )

        metrics_report = {
            "primary": {r: dict(zip(METRICS, primary_regime_means[r])) for r in REGIMES},
            "primary_pooled": dict(zip(METRICS, primary_pooled)),
            "additional": {r: dict(zip(METRICS, additional_regime_means[r])) for r in REGIMES},
            "combined": {r: dict(zip(METRICS, combined_regime_means[r])) for r in REGIMES},
            "combined_pooled": dict(zip(METRICS, combined_pooled)),
            "prep_conditions": {
                r: {c: dict(zip(METRICS, vals)) for c, vals in cdict.items()}
                for r, cdict in cond_means_report.items()
            },
        }

    except Exception as exc:
        fatal_error = f"{type(exc).__name__}: {exc}"
        record_case("execution", "verifier_runtime", False, {"error": fatal_error})
    finally:
        if client is not None:
            client.close()
        restore_and_cleanup(tmp_root)

    elapsed = time.monotonic() - t_start
    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    all_pass = (fatal_error is None) and (total > 0) and (failed == 0)
    reward = 1.0 if all_pass else 0.0

    results = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families_summary,
        "cases": cases,
        "metrics": metrics_report,
        "elapsed_sec": round(elapsed, 3),
        "fatal_error": fatal_error,
        "reward": reward,
    }

    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(out_dir, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{reward}\n")

    print(
        f"VERIFIER DONE: reward={reward} pass={passed}/{total} fail={failed} elapsed={elapsed:.2f}s"
        + (f" fatal={fatal_error}" if fatal_error else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
