#!/usr/bin/env python3
"""Exact Contract S7.1 quantitative evaluator and S7.2 Dual-Lock checker."""

import ctypes
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from sim_bench import RegimeTruth, rc


# Contract S7.2 Dual-Lock Thresholds
LOCK1_THRESHOLDS = {
    "err_per_10kbp": ("le", 5.40),
    "indel_per_10kbp": ("le", 5.25),
    "hap_site_err": ("le", 0.0036),
    "switch_err": ("le", 0.0019),
    "info_f1": ("ge", 0.9770),
    "base_recall": ("ge", 0.9900),
    "split_exact": ("ge", 0.9800),
}

LOCK2_CEILINGS = {
    "max_err_per_10kbp": ("le", 20.50),
    "max_indel_per_10kbp": ("le", 20.30),
    "max_hap_site_err": ("le", 0.0230),
    "max_switch_err": ("le", 0.0080),
    "min_info_f1": ("ge", 0.9550),
    "min_base_recall": ("ge", 0.9800),
    "min_split_exact": ("ge", 0.9000),
}


class BandAligner:
    """Fast C banded Levenshtein global aligner loaded via ctypes."""

    def __init__(self, build_dir: Path):
        c_src = Path(__file__).resolve().parent / "band_align.c"
        so_path = build_dir / "libband_align.so"
        subprocess.run(
            ["gcc", "-O3", "-shared", "-fPIC", str(c_src), "-o", str(so_path)],
            check=True,
        )
        self._lib = ctypes.CDLL(str(so_path))
        self._lib.banded_levenshtein.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._lib.banded_levenshtein.restype = ctypes.c_int

    def align(self, ref: str, qry: str) -> Tuple[int, int, int, int, np.ndarray, np.ndarray]:
        n = len(ref)
        m = len(qry)
        ref_b = ref.encode("ascii")
        qry_b = qry.encode("ascii")
        stats = np.zeros(4, dtype=np.int32)
        ref_qs = np.zeros(max(1, n), dtype=np.int32)
        ref_qe = np.zeros(max(1, n), dtype=np.int32)

        diff = abs(n - m)
        for extra in (180, 520, 1200, max(2400, diff + 600)):
            band = diff + extra
            rc_code = self._lib.banded_levenshtein(
                ref_b,
                n,
                qry_b,
                m,
                band,
                stats.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ref_qs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ref_qe.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
            if rc_code == 0:
                return (
                    int(stats[0]),
                    int(stats[1]),
                    int(stats[2]),
                    int(stats[3]),
                    ref_qs,
                    ref_qe,
                )
        raise RuntimeError(f"Banded alignment failed for len(ref)={n}, len(qry)={m}")


def parse_fasta_fragments(path: Path) -> Tuple[Dict[str, List[Tuple[int, str]]], List[str]]:
    """Parse FASTA into {base_read_id: [(frag_idx, seq), ...]} and raw header IDs."""
    raw_seqs: Dict[str, str] = {}
    order: List[str] = []
    cur_name: Optional[str] = None
    chunks: List[str] = []

    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_name is not None:
                    raw_seqs[cur_name] = "".join(chunks)
                cur_name = line[1:].split()[0]
                order.append(cur_name)
                chunks = []
            else:
                chunks.append(line)
        if cur_name is not None:
            raw_seqs[cur_name] = "".join(chunks)

    grouped: Dict[str, List[Tuple[int, str]]] = {}
    for hdr, seq in raw_seqs.items():
        if ":" in hdr:
            base_id, suf = hdr.rsplit(":", 1)
            if suf.isdigit():
                grouped.setdefault(base_id, []).append((int(suf), seq))
                continue
        grouped.setdefault(hdr, []).append((-1, seq))

    for bid in grouped:
        grouped[bid].sort(key=lambda x: x[0])
    return grouped, order


def evaluate_regime(
    truth: RegimeTruth,
    fasta_path: Path,
    info_path: Path,
    aligner: BandAligner,
) -> Dict:
    """Evaluate one regime against exact ground truth, returning raw counts and rates."""
    if not fasta_path.is_file() or not info_path.is_file():
        return {"crashed": True, "error": "Missing output FASTA or info TSV"}

    grouped, raw_ids = parse_fasta_fragments(fasta_path)
    core_id_set = set(truth.core_reads.keys())

    # Check schema: no neighbor reads emitted, only ACGT uppercase
    leaked_neighbors = []
    invalid_bases = []
    for hdr_id in raw_ids:
        base_id = hdr_id.rsplit(":", 1)[0] if (":" in hdr_id and hdr_id.rsplit(":", 1)[1].isdigit()) else hdr_id
        if base_id not in core_id_set:
            leaked_neighbors.append(hdr_id)
    for bid, frags in grouped.items():
        for _, seq in frags:
            if not set(seq) <= {"A", "C", "G", "T"}:
                invalid_bases.append(bid)
                break

    total_mismatches = 0
    total_insertions = 0
    total_deletions = 0
    aligned_ref_bp = 0
    expected_valid_ref_bp = 0

    checked_var_sites = 0
    mismatched_var_sites = 0
    switch_events = 0
    switch_pairs = 0

    n_core_evaluated = 0
    n_split_exact = 0

    for rid, ctruth in truth.core_reads.items():
        exp_runs = ctruth.expected_runs
        if not exp_runs:
            continue
        n_core_evaluated += 1
        hap_seq = truth.hap_seqs[ctruth.hap]

        for _ws, _we, hrs, hre in exp_runs:
            expected_valid_ref_bp += hre - hrs

        emitted = grouped.get(rid, [])
        # Exact split check:
        # 1 fragment -> header must be `>rid` (idx == -1)
        # M>=2 fragments -> headers must be `>rid:0 .. >rid:(M-1)`
        split_ok = False
        if len(emitted) == len(exp_runs):
            if len(exp_runs) == 1:
                hdr_ok = emitted[0][0] == -1
            else:
                hdr_ok = [idx for idx, _ in emitted] == list(range(len(exp_runs)))
            if hdr_ok:
                len_ok = True
                for (_, seq), (_ws, _we, hrs, hre) in zip(emitted, exp_runs):
                    exp_len = hre - hrs
                    tol = max(120, int(0.05 * exp_len))
                    if abs(len(seq) - exp_len) > tol:
                        len_ok = False
                        break
                split_ok = len_ok
        if split_ok:
            n_split_exact += 1

        # Pair emitted fragments in order with expected fragments
        n_pair = min(len(emitted), len(exp_runs))
        for k in range(n_pair):
            _, raw_seq = emitted[k]
            _ws, _we, hrs, hre = exp_runs[k]
            if not raw_seq:
                continue
            qry_seq = rc(raw_seq) if ctruth.genomic_strand == "-" else raw_seq
            ref_frag = hap_seq[hrs:hre]

            _ed, mm, ins, dels, ref_qs, ref_qe = aligner.align(ref_frag, qry_seq)
            total_mismatches += mm
            total_insertions += ins
            total_deletions += dels
            aligned_ref_bp += len(ref_frag)

            # Variant site & intra-read switch error evaluation (S7.1.3 & S7.1.4)
            if truth.k_haps >= 2:
                unique_hap_calls: List[int] = []
                for v in truth.variants:
                    hs, he = v.hap_spans[ctruth.hap]
                    if hs < hrs + 20 or he > hre - 20:
                        continue
                    a = (hs - 2) - hrs
                    b = (he + 2) - hrs
                    if a < 0 or b > len(ref_frag):
                        continue
                    q0 = int(ref_qs[a])
                    q1 = int(ref_qe[b - 1])
                    obs_flanked = qry_seq[q0:q1]
                    true_flanked = v.flank_l + v.alleles[ctruth.hap] + v.flank_r
                    checked_var_sites += 1
                    if obs_flanked != true_flanked:
                        mismatched_var_sites += 1

                    # Unique haplotype match for switch_err
                    matched_haps = [
                        hh
                        for hh in range(truth.k_haps)
                        if obs_flanked == (v.flank_l + v.alleles[hh] + v.flank_r)
                    ]
                    if len(matched_haps) == 1:
                        unique_hap_calls.append(matched_haps[0])

                if len(unique_hap_calls) >= 2:
                    switch_pairs += len(unique_hap_calls) - 1
                    for j in range(len(unique_hap_calls) - 1):
                        if unique_hap_calls[j] != unique_hap_calls[j + 1]:
                            switch_events += 1

    # ---- Informative-Site F1 (Contract S7.1.5) ----
    W = truth.window_size
    # Build expected set E = {(read_id, wid, vid)} for variants >= 12 bp interior to valid windows
    expected_E: Set[Tuple[str, int, int]] = set()
    # Also track boundary variants (within 12bp of window edge) so valid calls on them aren't penalized as FP
    boundary_V: Set[Tuple[str, int, int]] = set()

    # Build quick lookup from locus_col -> list of (vid, kind) for matching
    # Variant spans: SNP -> [ls, le), indel/hp_var -> [ls - 1, le]
    col_to_vars: Dict[int, List[int]] = {}
    for v in truth.variants:
        if v.kind == "snp":
            lo, hi = v.locus_start, v.locus_end - 1
        else:
            lo, hi = v.locus_start - 1, v.locus_end
        for c in range(lo, hi + 1):
            col_to_vars.setdefault(c, []).append(v.vid)

    for rid, ctruth in truth.core_reads.items():
        L = ctruth.read_len
        for wid in ctruth.valid_windows:
            ws = wid * W
            we = min((wid + 1) * W, L)
            if we - ws <= 24:
                continue
            # Full window MSA span vs interior (>= 12bp from window ends) MSA span
            m_all = ctruth.read_pos_to_msa[ws:we]
            m_int = ctruth.read_pos_to_msa[ws + 12 : we - 12]
            all_lo, all_hi = min(m_all), max(m_all)
            int_lo, int_hi = min(m_int), max(m_int)
            for v in truth.variants:
                if v.locus_start >= int_lo and (v.locus_end - 1) <= int_hi:
                    expected_E.add((rid, wid, v.vid))
                elif v.locus_start >= all_lo and (v.locus_end - 1) <= all_hi:
                    boundary_V.add((rid, wid, v.vid))

    matched_tp: Set[Tuple[str, int, int]] = set()
    fp_keys: Set[Tuple[str, int, int]] = set()
    tsv_schema_ok = True
    n_info_rows = 0

    with open(info_path, "r", encoding="utf-8") as fh:
        header = fh.readline().rstrip("\r\n")
        if header != "read_id\twindow_id\ttpos\tins\tinfo_prob\tpred_base":
            tsv_schema_ok = False
        for line in fh:
            line = line.rstrip("\r\n")
            if not line:
                continue
            n_info_rows += 1
            parts = line.split("\t")
            if len(parts) != 6:
                tsv_schema_ok = False
                continue
            rid = parts[0]
            wid = int(parts[1])
            tpos = int(parts[2])
            ins = int(parts[3])
            prob = float(parts[4])
            pbase = parts[5]
            if not (0.0 <= prob <= 1.0) or pbase not in ("A", "C", "G", "T", "*"):
                tsv_schema_ok = False
            if rid not in truth.core_reads:
                tsv_schema_ok = False
                continue
            if prob < 0.5:
                continue

            ctruth = truth.core_reads[rid]
            if wid not in ctruth.valid_windows:
                continue
            gpos = wid * W + tpos
            if gpos < 0 or gpos >= ctruth.read_len:
                continue
            c = ctruth.read_pos_to_msa[gpos]

            cand_vids: Set[int] = set()
            if ins == 0:
                for vid in col_to_vars.get(c, ()):
                    cand_vids.add(vid)
            else:
                for cc in (c - 1, c, c + 1):
                    for vid in col_to_vars.get(cc, ()):
                        cand_vids.add(vid)

            hit_any = False
            for vid in cand_vids:
                key = (rid, wid, vid)
                if key in expected_E:
                    matched_tp.add(key)
                    hit_any = True
                elif key in boundary_V:
                    hit_any = True
            if not hit_any:
                fp_keys.add((rid, wid, c // 2))

    tp = len(matched_tp)
    fp = len(fp_keys)
    fn = len(expected_E) - tp

    err_per_10kbp = 10000.0 * (total_mismatches + total_insertions + total_deletions) / max(1, aligned_ref_bp)
    indel_per_10kbp = 10000.0 * (total_insertions + total_deletions) / max(1, aligned_ref_bp)
    hap_site_err = (mismatched_var_sites / checked_var_sites) if checked_var_sites > 0 else 0.0
    switch_err = (switch_events / switch_pairs) if switch_pairs > 0 else 0.0
    if len(expected_E) > 0:
        denom = 2 * tp + fp + fn
        info_f1 = (2.0 * tp / denom) if denom > 0 else 0.0
    else:
        # K=1 monomorphic regime: F1 is undefined when |E|==0; record None for Lock 2 min_info_f1,
        # while fp still contributes to pooled Lock 1 info_f1!
        info_f1 = None
    base_recall = aligned_ref_bp / max(1, expected_valid_ref_bp)
    split_exact = n_split_exact / max(1, n_core_evaluated)
    fp_per_10kbp = 10000.0 * fp / max(1, expected_valid_ref_bp)

    return {
        "crashed": False,
        "name": truth.name,
        "k_haps": truth.k_haps,
        "schema_ok": (not leaked_neighbors) and (not invalid_bases) and tsv_schema_ok,
        "leaked_neighbors": len(leaked_neighbors),
        "invalid_bases": len(invalid_bases),
        "tsv_schema_ok": tsv_schema_ok,
        "counts": {
            "mismatches": total_mismatches,
            "insertions": total_insertions,
            "deletions": total_deletions,
            "aligned_ref_bp": aligned_ref_bp,
            "expected_valid_ref_bp": expected_valid_ref_bp,
            "checked_var_sites": checked_var_sites,
            "mismatched_var_sites": mismatched_var_sites,
            "switch_events": switch_events,
            "switch_pairs": switch_pairs,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "expected_info_sites": len(expected_E),
            "n_core_evaluated": n_core_evaluated,
            "n_split_exact": n_split_exact,
        },
        "metrics": {
            "err_per_10kbp": round(err_per_10kbp, 4),
            "indel_per_10kbp": round(indel_per_10kbp, 4),
            "hap_site_err": round(hap_site_err, 6),
            "switch_err": round(switch_err, 6),
            "info_f1": round(info_f1, 6) if info_f1 is not None else None,
            "fp_per_10kbp": round(fp_per_10kbp, 4),
            "base_recall": round(base_recall, 6),
            "split_exact": round(split_exact, 6),
        },
    }


def aggregate_and_check_locks(regime_results: List[Dict]) -> Dict:
    """Compute Lock 1 pooled micro-averaged metrics and Lock 2 worst-case ceilings."""
    crashed = [r["name"] for r in regime_results if r.get("crashed")]
    schema_fails = [r["name"] for r in regime_results if not r.get("crashed") and not r.get("schema_ok")]

    tot = {
        "mismatches": 0,
        "insertions": 0,
        "deletions": 0,
        "aligned_ref_bp": 0,
        "expected_valid_ref_bp": 0,
        "checked_var_sites": 0,
        "mismatched_var_sites": 0,
        "switch_events": 0,
        "switch_pairs": 0,
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "n_core_evaluated": 0,
        "n_split_exact": 0,
    }
    for r in regime_results:
        if r.get("crashed"):
            continue
        c = r["counts"]
        for k in tot:
            tot[k] += c[k]

    pooled = {
        "err_per_10kbp": round(
            10000.0 * (tot["mismatches"] + tot["insertions"] + tot["deletions"]) / max(1, tot["aligned_ref_bp"]), 4
        ),
        "indel_per_10kbp": round(
            10000.0 * (tot["insertions"] + tot["deletions"]) / max(1, tot["aligned_ref_bp"]), 4
        ),
        "hap_site_err": round(tot["mismatched_var_sites"] / max(1, tot["checked_var_sites"]), 6),
        "switch_err": round(tot["switch_events"] / max(1, tot["switch_pairs"]), 6),
        "info_f1": round(2.0 * tot["tp"] / max(1, 2 * tot["tp"] + tot["fp"] + tot["fn"]), 6),
        "base_recall": round(tot["aligned_ref_bp"] / max(1, tot["expected_valid_ref_bp"]), 6),
        "split_exact": round(tot["n_split_exact"] / max(1, tot["n_core_evaluated"]), 6),
    }

    valid_res = [r for r in regime_results if not r.get("crashed")]
    if valid_res:
        f1_vals = [r["metrics"]["info_f1"] for r in valid_res if r["metrics"]["info_f1"] is not None]
        hap_vals = [r["metrics"]["hap_site_err"] for r in valid_res if r["counts"]["checked_var_sites"] > 0]
        sw_vals = [r["metrics"]["switch_err"] for r in valid_res if r["counts"]["switch_pairs"] > 0]
        worst = {
            "max_err_per_10kbp": max(r["metrics"]["err_per_10kbp"] for r in valid_res),
            "max_indel_per_10kbp": max(r["metrics"]["indel_per_10kbp"] for r in valid_res),
            "max_hap_site_err": max(hap_vals) if hap_vals else 0.0,
            "max_switch_err": max(sw_vals) if sw_vals else 0.0,
            "min_info_f1": min(f1_vals) if f1_vals else 0.0,
            "min_base_recall": min(r["metrics"]["base_recall"] for r in valid_res),
            "min_split_exact": min(r["metrics"]["split_exact"] for r in valid_res),
        }
    else:
        worst = {
            "max_err_per_10kbp": 9999.0,
            "max_indel_per_10kbp": 9999.0,
            "max_hap_site_err": 1.0,
            "max_switch_err": 1.0,
            "min_info_f1": 0.0,
            "min_base_recall": 0.0,
            "min_split_exact": 0.0,
        }

    lock1_checks = {}
    for metric, (op, thr) in LOCK1_THRESHOLDS.items():
        val = pooled[metric]
        passed = (val <= thr) if op == "le" else (val >= thr)
        lock1_checks[metric] = {"value": val, "op": op, "threshold": thr, "pass": passed}

    lock2_checks = {}
    for metric, (op, thr) in LOCK2_CEILINGS.items():
        val = worst[metric]
        passed = (val <= thr) if op == "le" else (val >= thr)
        lock2_checks[metric] = {"value": val, "op": op, "threshold": thr, "pass": passed}

    # For K=1 monomorphic regimes, verify low FP rate (fp_per_10kbp <= 2.0)
    k1_fp_checks = {}
    for r in valid_res:
        if r["k_haps"] == 1:
            fp_rate = r["metrics"]["fp_per_10kbp"]
            k1_fp_checks[r["name"]] = {
                "fp": r["counts"]["fp"],
                "fp_per_10kbp": fp_rate,
                "threshold": 2.0,
                "pass": fp_rate <= 2.0,
            }

    lock1_pass = (not crashed) and (not schema_fails) and all(v["pass"] for v in lock1_checks.values())
    lock2_pass = (
        (not crashed)
        and (not schema_fails)
        and all(v["pass"] for v in lock2_checks.values())
        and all(v["pass"] for v in k1_fp_checks.values())
    )

    return {
        "crashed_regimes": crashed,
        "schema_failed_regimes": schema_fails,
        "pooled": pooled,
        "worst": worst,
        "lock1_checks": lock1_checks,
        "lock2_checks": lock2_checks,
        "k1_fp_checks": k1_fp_checks,
        "lock1_pass": lock1_pass,
        "lock2_pass": lock2_pass,
    }
