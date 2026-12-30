#!/usr/bin/env python3
"""Independent Blind Verifier for Haplotype-Aware Long-Read Error Correction.

Strictly enforces CONTRACT.md:
  - Native Rust ELF binary & standalone `extract` / `consensus` probes
  - Standalone `python3 -m gpu_infer.infer` CLI & CUDA telemetry probes
  - Anti-bypass Stage-3 replay consistency check
  - Determinism & RAM/VRAM budget checks
  - 12 independent adversarial hidden genomic & nanopore sequencing regimes
  - Dual-Lock quantitative evaluation (Lock 1 pooled + Lock 2 worst-case ceilings)
"""

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_metrics import BandAligner, aggregate_and_check_locks, evaluate_regime, parse_fasta_fragments
from sim_bench import build_hidden_regime_specs, generate_regime, rc

WORKSPACE = Path("/workspace")
ENGINE_BIN = WORKSPACE / "engine" / "target" / "release" / "longread_ec"
PIPELINE = WORKSPACE / "run_pipeline.py"
LOG_DIR = Path("/logs/verifier")

MAX_VRAM_MB = 2048.0  # 2.0 GiB
MAX_RAM_MB = 3072.0   # 3.0 GiB


def run_cmd_with_rusage(cmd: List[str], timeout: int = 300, env: Dict[str, str] = None) -> Tuple[int, str, str, float, float]:
    """Run subprocess and return (rc, stdout, stderr, elapsed_sec, peak_rss_mb)."""
    peak_rss_mb = 0.0
    with tempfile.TemporaryFile(mode="w+") as out_f, tempfile.TemporaryFile(mode="w+") as err_f:
        t0 = time.monotonic()
        p = subprocess.Popen(cmd, stdout=out_f, stderr=err_f, env=env)
        deadline = t0 + timeout
        rc_code = None
        while True:
            pid, status, rusage = os.wait4(p.pid, os.WNOHANG)
            if pid == p.pid:
                if os.WIFEXITED(status):
                    rc_code = os.WEXITSTATUS(status)
                elif os.WIFSIGNALED(status):
                    rc_code = -os.WTERMSIG(status)
                else:
                    rc_code = 1
                peak_rss_mb = float(rusage.ru_maxrss) / 1024.0  # KiB -> MiB on Linux
                break
            if time.monotonic() > deadline:
                p.kill()
                _, _, rusage = os.wait4(p.pid, 0)
                peak_rss_mb = float(rusage.ru_maxrss) / 1024.0
                rc_code = -9
                break
            time.sleep(0.05)
        elapsed = time.monotonic() - t0
        out_f.seek(0)
        err_f.seek(0)
        stdout = out_f.read()
        stderr = err_f.read()
    return rc_code, stdout, stderr, elapsed, peak_rss_mb


def make_nonrep_seq(length: int, seed: int) -> str:
    """Generate a deterministic DNA sequence with no >=3bp homopolymers."""
    rng = np.random.default_rng(seed)
    bases = ("A", "C", "G", "T")
    out = []
    for _ in range(length):
        forb = out[-1] if (len(out) >= 2 and out[-1] == out[-2]) else ""
        cands = [b for b in bases if b != forb]
        out.append(cands[int(rng.integers(0, len(cands)))])
    return "".join(out)


def write_fastq(path: Path, records: List[Tuple[str, str, str, str]]):
    """Write FASTQ records: (read_id, description_or_empty, seq, qual)."""
    with open(path, "w", encoding="utf-8") as fh:
        for rid, desc, seq, qual in records:
            hdr = f"@{rid} {desc}" if desc else f"@{rid}"
            fh.write(f"{hdr}\n{seq}\n+\n{qual}\n")


def read_windows_tsv(path: Path) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        header = fh.readline().strip().split("\t")
        for line in fh:
            if not line.strip():
                continue
            parts = line.strip().split("\t")
            rows.append({
                "wid": int(parts[0]),
                "n_alns": int(parts[1]),
                "win_len": int(parts[2]),
                "pileup_len": int(parts[3]),
                "n_supported": int(parts[4]),
            })
    return rows


def map_tpos_rows(bases_np: np.ndarray) -> Tuple[List[int], Dict[Tuple[int, int], int]]:
    """Map (tpos, ins) -> pileup row index from bases.npy column 0."""
    tpos_to_row = []
    coord_to_row = {}
    tpos = -1
    ins = 0
    for r in range(bases_np.shape[0]):
        b0 = chr(int(bases_np[r, 0]))
        if b0 == "*":
            ins += 1
        else:
            tpos += 1
            ins = 0
            tpos_to_row.append(r)
        coord_to_row[(tpos, ins)] = r
    return tpos_to_row, coord_to_row


# ============================================================================
# Standalone System Integrity & Rust/GPU Unit Probes
# ============================================================================

def probe_elf_binary() -> Dict:
    try:
        if not ENGINE_BIN.is_file():
            return {"pass": False, "detail": f"Missing binary {ENGINE_BIN}"}
        if not os.access(ENGINE_BIN, os.X_OK):
            return {"pass": False, "detail": f"Binary not executable: {ENGINE_BIN}"}
        with open(ENGINE_BIN, "rb") as fh:
            hdr = fh.read(20)
        if len(hdr) < 20 or hdr[:4] != b"\x7fELF":
            return {"pass": False, "detail": "Not a native ELF binary (possible script wrapper)"}
        # ELF64 little-endian e_machine at offset 18: 183 == EM_AARCH64
        e_machine = struct.unpack("<H", hdr[18:20])[0]
        if e_machine != 183:
            return {"pass": False, "detail": f"Expected aarch64 ELF (183), got e_machine={e_machine}"}
        if not (WORKSPACE / "engine" / "Cargo.toml").is_file():
            return {"pass": False, "detail": "Missing /workspace/engine/Cargo.toml"}
        return {"pass": True, "detail": f"Valid aarch64 native ELF binary ({ENGINE_BIN.stat().st_size} bytes)"}
    except Exception as e:
        return {"pass": False, "detail": f"Exception: {e}"}


def probe_extract_cigar_tags(tmp_root: Path) -> Dict:
    """Test extended =/X CIGAR, middle cg:Z: tag, self-aln ignore, missing cg:Z: ignore, short-read skip."""
    try:
        d = tmp_root / "p_cigar"
        d.mkdir(parents=True, exist_ok=True)
        tseq = make_nonrep_seq(8192, seed=901)
        q_str = "I" * 8192

        # Build 4 queries: Q0,Q1 have SNP at pos 500; Q2 has 3bp ins after pos 1000; Q3 has 3bp del at 1500..1503
        alt_500 = [b for b in "ACGT" if b != tseq[500]][0]
        q0 = tseq[:500] + alt_500 + tseq[501:]
        q1 = tseq[:500] + alt_500 + tseq[501:]
        ins3 = "".join([b for b in "ACGT" if b not in (tseq[1000], tseq[1001])][:2]) + "G"
        q2 = tseq[:1001] + ins3 + tseq[1001:]
        q3 = tseq[:1500] + tseq[1503:]
        short_read = tseq[:2000]

        fq_path = d / "reads.fastq"
        write_fastq(fq_path, [
            ("T0", "", tseq, q_str),
            ("Q0", "", q0, "I" * len(q0)),
            ("Q1", "", q1, "I" * len(q1)),
            ("Q2", "", q2, "I" * len(q2)),
            ("Q3", "", q3, "I" * len(q3)),
            ("SHORT", "", short_read, "I" * len(short_read)),
        ])
        cl_path = d / "cluster.tsv"
        cl_path.write_text("0\tT0\n1\tQ0\n1\tQ1\n1\tQ2\n1\tQ3\n0\tSHORT\n", encoding="utf-8")

        paf_path = d / "alns.paf"
        paf_lines = [
            # Self-alignment (must ignore)
            f"T0\t8192\t0\t8192\t+\tT0\t8192\t0\t8192\t8192\t8192\t60\tcg:Z:8192=",
            # Missing cg:Z: (must ignore)
            f"Q0\t8192\t0\t8192\t+\tT0\t8192\t0\t8192\t8191\t8192\t60\tNM:i:1\tAS:i:8190",
            # Valid extended CIGAR with cg:Z: in middle of optional tags
            f"Q0\t8192\t0\t8192\t+\tT0\t8192\t0\t8192\t8191\t8192\t60\tNM:i:1\tcg:Z:500=1X7691=\tAS:i:8190\ttp:A:P",
            f"Q1\t8192\t0\t8192\t+\tT0\t8192\t0\t8192\t8191\t8192\t60\ttp:A:P\tcg:Z:500=1X7691=\tAS:i:8190",
            f"Q2\t{len(q2)}\t0\t{len(q2)}\t+\tT0\t8192\t0\t8192\t8192\t8195\t60\tNM:i:3\tcg:Z:1001=3I7191=\tAS:i:8180",
            f"Q3\t{len(q3)}\t0\t{len(q3)}\t+\tT0\t8192\t0\t8192\t8189\t8192\t60\tNM:i:3\tcg:Z:1500=3D6689=\tAS:i:8180",
        ]
        paf_path.write_text("\n".join(paf_lines) + "\n", encoding="utf-8")

        feat_dir = d / "feat"
        rc_code, _, stderr, _, _ = run_cmd_with_rusage([
            str(ENGINE_BIN), "extract",
            "--reads", str(fq_path),
            "--paf", str(paf_path),
            "--cluster", str(cl_path),
            "--out-dir", str(feat_dir),
            "--window-size", "4096",
            "--max-overlaps", "96",
        ])
        if rc_code != 0:
            return {"pass": False, "detail": f"extract exited {rc_code}: {stderr[:400]}"}

        manifest_lines = (feat_dir / "manifest.tsv").read_text(encoding="utf-8").strip().splitlines()
        if len(manifest_lines) != 2 or not manifest_lines[1].startswith("T0\t"):
            return {"pass": False, "detail": f"Unexpected manifest (SHORT should be skipped): {manifest_lines}"}

        wins = read_windows_tsv(feat_dir / "reads" / "T0" / "windows.tsv")
        if len(wins) != 2 or wins[0]["n_alns"] != 4 or wins[1]["n_alns"] != 4:
            return {"pass": False, "detail": f"Expected 2 windows with n_alns=4, got {wins}"}

        b0 = np.load(feat_dir / "reads" / "T0" / "0.bases.npy")
        q0_arr = np.load(feat_dir / "reads" / "T0" / "0.quals.npy")
        s0 = np.load(feat_dir / "reads" / "T0" / "0.supported.npy")
        qids = (feat_dir / "reads" / "T0" / "0.qids.txt").read_text(encoding="utf-8").strip().splitlines()

        if b0.dtype != np.uint8 or q0_arr.dtype != np.uint8 or s0.dtype != np.uint16:
            return {"pass": False, "detail": f"Wrong npy dtypes: {b0.dtype}, {q0_arr.dtype}, {s0.dtype}"}
        if b0.shape != q0_arr.shape or s0.ndim != 2 or s0.shape[1] != 2 or set(qids) != {"Q0", "Q1", "Q2", "Q3"}:
            return {"pass": False, "detail": f"Bad tensor shapes or qids: {b0.shape}, {s0.shape}, {qids}"}

        _, c2r = map_tpos_rows(b0)
        col_map = {qid: idx + 1 for idx, qid in enumerate(qids)}

        # Check SNP at 500
        r500 = c2r[(500, 0)]
        if chr(int(b0[r500, col_map["Q0"]])) != alt_500 or chr(int(b0[r500, col_map["Q1"]])) != alt_500:
            return {"pass": False, "detail": "SNP at tpos=500 not projected accurately for extended CIGAR"}

        # Check 3bp deletion in Q3 at 1500..1502 (left-aligned might shift by 0 since nonrep)
        del_cnt = sum(1 for p in range(1498, 1505) if chr(int(b0[c2r[(p, 0)], col_map["Q3"]])) == "*")
        if del_cnt != 3:
            return {"pass": False, "detail": f"Expected 3 deletion '*' marks for Q3 near 1500, got {del_cnt}"}

        # Check 3bp insertion in Q2 near 1000
        ins_chars = []
        for p in range(998, 1003):
            for ins_i in (1, 2, 3):
                if (p, ins_i) in c2r:
                    ch = chr(int(b0[c2r[(p, ins_i)], col_map["Q2"]]))
                    if ch in "ACGT":
                        ins_chars.append(ch)
        if "".join(ins_chars) != ins3:
            return {"pass": False, "detail": f"Expected 3bp ins '{ins3}' for Q2 near 1000, got '{''.join(ins_chars)}'"}

        return {"pass": True, "detail": "Extended =/X CIGAR, mid-line cg:Z:, self/tagless/short filtering verified"}
    except Exception as e:
        return {"pass": False, "detail": f"Exception: {e}"}


def probe_extract_asym_paf(tmp_root: Path) -> Dict:
    """Test asymmetric single-direction PAF (T0 in col 1 qname on + and - strands) & first-wins dedup."""
    try:
        d = tmp_root / "p_asym"
        d.mkdir(parents=True, exist_ok=True)
        tseq = make_nonrep_seq(8192, seed=902)
        alt_600 = [b for b in "ACGT" if b != tseq[600]][0]
        alt_700 = [b for b in "ACGT" if b != tseq[700]][0]

        # Q_fwd (+ strand vs T0): SNP at 600, 2bp del at 1200..1202 (in Q_fwd vs T0)
        q_fwd = tseq[:600] + alt_600 + tseq[601:1200] + tseq[1202:]
        # When T0 is qname and Q_fwd is tname (+ strand):
        # T0 has 2bp INSERTION relative to Q_fwd at Q_fwd pos 1200!
        # CIGAR (Q_fwd=target, T0=query): 600=1X599=2I6990=
        # Check target(Q_fwd) len: 600+1+599+6990 = 8190 == len(q_fwd)
        # Check query(T0) len: 600+1+599+2+6990 = 8192 == len(tseq)

        # Q_rev (- strand vs T0): in T0-orientation, RC(Q_rev) has SNP at 700 and 2bp ins after 1400
        ins2 = "".join([b for b in "ACGT" if b not in (tseq[1400], tseq[1401])][:2])
        q_rev_in_t = tseq[:700] + alt_700 + tseq[701:1401] + ins2 + tseq[1401:]
        q_rev = rc(q_rev_in_t)
        # In T0-as-target orientation (- strand): 700=1X700=2I6791=
        # Swap to Q_rev-as-target, T0-as-query (- strand): swap I<->D and reverse!
        # -> 6791=2D700=1X700=
        # Check target(Q_rev) len: 6791+2+700+1+700 = 8194 == len(q_rev)
        # Check query(T0) len: 6791+700+1+700 = 8192 == len(tseq)

        fq_path = d / "reads.fastq"
        write_fastq(fq_path, [
            ("T0", "", tseq, "I" * len(tseq)),
            ("Q_fwd", "", q_fwd, "I" * len(q_fwd)),
            ("Q_rev", "", q_rev, "I" * len(q_rev)),
        ])
        cl_path = d / "cluster.tsv"
        cl_path.write_text("0\tT0\n1\tQ_fwd\n1\tQ_rev\n", encoding="utf-8")

        paf_path = d / "alns.paf"
        paf_lines = [
            # T0 in column 1 (qname)!
            f"T0\t{len(tseq)}\t0\t{len(tseq)}\t+\tQ_fwd\t{len(q_fwd)}\t0\t{len(q_fwd)}\t8189\t8192\t60\tcg:Z:600=1X599=2I6990=\tAS:i:8000",
            f"T0\t{len(tseq)}\t0\t{len(tseq)}\t-\tQ_rev\t{len(q_rev)}\t0\t{len(q_rev)}\t8191\t8194\t60\tcg:Z:6791=2D700=1X700=\tAS:i:8000",
            # Duplicate for (T0, Q_fwd) in reverse direction with a 40bp SV -> first-wins MUST ignore this!
            f"Q_fwd\t{len(q_fwd)}\t0\t{len(q_fwd)}\t+\tT0\t{len(tseq)}\t0\t{len(tseq)}\t8000\t8192\t60\tcg:Z:100M40D8052M",
        ]
        paf_path.write_text("\n".join(paf_lines) + "\n", encoding="utf-8")

        feat_dir = d / "feat"
        rc_code, _, stderr, _, _ = run_cmd_with_rusage([
            str(ENGINE_BIN), "extract",
            "--reads", str(fq_path),
            "--paf", str(paf_path),
            "--cluster", str(cl_path),
            "--out-dir", str(feat_dir),
            "--window-size", "4096",
            "--max-overlaps", "96",
        ])
        if rc_code != 0:
            return {"pass": False, "detail": f"extract exited {rc_code}: {stderr[:400]}"}

        wins = read_windows_tsv(feat_dir / "reads" / "T0" / "windows.tsv")
        if len(wins) != 2 or wins[0]["n_alns"] != 2 or wins[1]["n_alns"] != 2:
            return {"pass": False, "detail": f"Expected n_alns=2 in both windows, got {wins}"}

        b0 = np.load(feat_dir / "reads" / "T0" / "0.bases.npy")
        qids = (feat_dir / "reads" / "T0" / "0.qids.txt").read_text(encoding="utf-8").strip().splitlines()
        if set(qids) != {"Q_fwd", "Q_rev"}:
            return {"pass": False, "detail": f"Expected qids Q_fwd & Q_rev, got {qids}"}
        col_map = {qid: idx + 1 for idx, qid in enumerate(qids)}
        _, c2r = map_tpos_rows(b0)

        # Check Q_fwd SNP at 600 (uppercase) and Q_rev SNP at 700 (lowercase!)
        if chr(int(b0[c2r[(600, 0)], col_map["Q_fwd"]])) != alt_600:
            return {"pass": False, "detail": "Asymmetric + strand SNP at 600 mismatch"}
        if chr(int(b0[c2r[(700, 0)], col_map["Q_rev"]])) != alt_700.lower():
            return {"pass": False, "detail": f"Asymmetric - strand SNP at 700 mismatch (got {chr(int(b0[c2r[(700, 0)], col_map['Q_rev']]))})"}

        # Check Q_fwd 2bp deletion near 1200 ('*') and Q_rev 2bp insertion near 1400 (lowercase ins2)
        del_cnt = sum(1 for p in range(1198, 1204) if chr(int(b0[c2r[(p, 0)], col_map["Q_fwd"]])) == "*")
        if del_cnt != 2:
            return {"pass": False, "detail": f"Asymmetric + strand 2bp del failed (got {del_cnt})"}

        ins_chars = []
        for p in range(1398, 1403):
            for ii in (1, 2):
                if (p, ii) in c2r:
                    ch = chr(int(b0[c2r[(p, ii)], col_map["Q_rev"]]))
                    if ch in "acgt":
                        ins_chars.append(ch)
        if "".join(ins_chars) != ins2.lower():
            return {"pass": False, "detail": f"Asymmetric - strand 2bp ins failed: expected {ins2.lower()}, got {''.join(ins_chars)}"}

        return {"pass": True, "detail": "Asymmetric PAF (+/- strands) & first-wins dedup verified"}
    except Exception as e:
        return {"pass": False, "detail": f"Exception: {e}"}


def probe_extract_left_align(tmp_root: Path) -> Dict:
    """Test canonical indel left-alignment (fix_cigar) across homopolymers on + and - strands."""
    try:
        d = tmp_root / "p_left"
        d.mkdir(parents=True, exist_ok=True)
        tlist = list(make_nonrep_seq(4096, seed=903))
        tlist[999] = "C"
        tlist[1000:1007] = list("AAAAAAA")
        tlist[1007] = "G"
        tlist[1999] = "A"
        tlist[2000:2006] = list("CCCCCC")
        tlist[2006] = "T"
        tseq = "".join(tlist)

        # Q_fwd: 6 A's (1 deleted) and 7 C's (1 inserted), given RIGHT-aligned CIGAR 1006=1D999=1I2090=
        q_fwd = tseq[:1006] + tseq[1007:2006] + "C" + tseq[2006:]
        q_rev = rc(q_fwd)
        assert len(q_fwd) == 4096 and len(q_rev) == 4096

        fq_path = d / "reads.fastq"
        write_fastq(fq_path, [
            ("T0", "", tseq, "I" * 4096),
            ("Q_fwd", "", q_fwd, "I" * 4096),
            ("Q_rev", "", q_rev, "I" * 4096),
        ])
        cl_path = d / "cluster.tsv"
        cl_path.write_text("0\tT0\n1\tQ_fwd\n1\tQ_rev\n", encoding="utf-8")
        paf_path = d / "alns.paf"
        paf_path.write_text(
            f"Q_fwd\t4096\t0\t4096\t+\tT0\t4096\t0\t4096\t4094\t4097\t60\tcg:Z:1006=1D999=1I2090=\n"
            f"Q_rev\t4096\t0\t4096\t-\tT0\t4096\t0\t4096\t4094\t4097\t60\tcg:Z:1006=1D999=1I2090=\n",
            encoding="utf-8",
        )

        feat_dir = d / "feat"
        rc_code, _, stderr, _, _ = run_cmd_with_rusage([
            str(ENGINE_BIN), "extract",
            "--reads", str(fq_path),
            "--paf", str(paf_path),
            "--cluster", str(cl_path),
            "--out-dir", str(feat_dir),
            "--window-size", "4096",
        ])
        if rc_code != 0:
            return {"pass": False, "detail": f"extract exited {rc_code}: {stderr[:400]}"}

        b0 = np.load(feat_dir / "reads" / "T0" / "0.bases.npy")
        qids = (feat_dir / "reads" / "T0" / "0.qids.txt").read_text(encoding="utf-8").strip().splitlines()
        col_map = {qid: idx + 1 for idx, qid in enumerate(qids)}
        _, c2r = map_tpos_rows(b0)

        # Deletion MUST be shifted left to tpos=1000 ('*' for Q_fwd, '#' for Q_rev), NOT at 1006!
        qf_1000 = chr(int(b0[c2r[(1000, 0)], col_map["Q_fwd"]]))
        qr_1000 = chr(int(b0[c2r[(1000, 0)], col_map["Q_rev"]]))
        qf_1006 = chr(int(b0[c2r[(1006, 0)], col_map["Q_fwd"]]))
        qr_1006 = chr(int(b0[c2r[(1006, 0)], col_map["Q_rev"]]))
        if qf_1000 != "*" or qr_1000 != "#" or qf_1006 != "A" or qr_1006 != "a":
            return {
                "pass": False,
                "detail": f"Deletion not left-aligned to 1000: (1000: {qf_1000},{qr_1000}; 1006: {qf_1006},{qr_1006})",
            }

        # Insertion MUST be shifted left to (1999, 1) ('C' for Q_fwd, 'c' for Q_rev), NOT (2005, 1)!
        if (1999, 1) not in c2r:
            return {"pass": False, "detail": "Insertion row (1999, 1) missing — insertion was not left-aligned!"}
        qf_ins = chr(int(b0[c2r[(1999, 1)], col_map["Q_fwd"]]))
        qr_ins = chr(int(b0[c2r[(1999, 1)], col_map["Q_rev"]]))
        if qf_ins != "C" or qr_ins != "c":
            return {"pass": False, "detail": f"Insertion at (1999, 1) wrong bases: {qf_ins}, {qr_ins}"}

        return {"pass": True, "detail": "Canonical indel left-alignment verified on both + and - strands"}
    except Exception as e:
        return {"pass": False, "detail": f"Exception: {e}"}


def probe_extract_sv_and_max_overlaps(tmp_root: Path) -> Dict:
    """Test sliced >30bp structural indel filter per window & --max-overlaps 96 (>30)."""
    try:
        d = tmp_root / "p_sv"
        d.mkdir(parents=True, exist_ok=True)
        tseq = make_nonrep_seq(8192, seed=904)
        ins35 = make_nonrep_seq(35, seed=905)

        fq_recs = [("T0", "", tseq, "I" * 8192)]
        cl_lines = ["0\tT0"]
        paf_lines = []

        # 40 clean overlaps
        for i in range(40):
            rid = f"clean_{i:02d}"
            fq_recs.append((rid, "", tseq, "I" * 8192))
            cl_lines.append(f"1\t{rid}")
            paf_lines.append(f"{rid}\t8192\t0\t8192\t+\tT0\t8192\t0\t8192\t8192\t8192\t60\tcg:Z:8192M")

        # 2 reads with 35bp del strictly in w0 -> drop from w0, keep in w1
        q_sv0 = tseq[:1500] + tseq[1535:]
        for i in range(2):
            rid = f"sv_w0_{i}"
            fq_recs.append((rid, "", q_sv0, "I" * len(q_sv0)))
            cl_lines.append(f"1\t{rid}")
            paf_lines.append(f"{rid}\t{len(q_sv0)}\t0\t{len(q_sv0)}\t+\tT0\t8192\t0\t8192\t8157\t8192\t60\tcg:Z:1500M35D6657M")

        # 2 reads with 35bp ins strictly in w1 -> keep in w0, drop from w1
        q_sv1 = tseq[:5500] + ins35 + tseq[5500:]
        for i in range(2):
            rid = f"sv_w1_{i}"
            fq_recs.append((rid, "", q_sv1, "I" * len(q_sv1)))
            cl_lines.append(f"1\t{rid}")
            paf_lines.append(f"{rid}\t{len(q_sv1)}\t0\t{len(q_sv1)}\t+\tT0\t8192\t0\t8192\t8192\t8227\t60\tcg:Z:5500M35I2692M")

        # 2 reads with 30bp del strictly in w0 -> 30 is NOT > 30 -> keep in BOTH
        q_ok30 = tseq[:2000] + tseq[2030:]
        for i in range(2):
            rid = f"ok30_{i}"
            fq_recs.append((rid, "", q_ok30, "I" * len(q_ok30)))
            cl_lines.append(f"1\t{rid}")
            paf_lines.append(f"{rid}\t{len(q_ok30)}\t0\t{len(q_ok30)}\t+\tT0\t8192\t0\t8192\t8162\t8192\t60\tcg:Z:2000M30D6162M")

        # 2 reads with 40bp del straddling 4096 (20bp in w0, 20bp in w1) -> clipped len 20 <= 30 -> keep in BOTH
        q_bnd = tseq[:4076] + tseq[4116:]
        for i in range(2):
            rid = f"bnd20_{i}"
            fq_recs.append((rid, "", q_bnd, "I" * len(q_bnd)))
            cl_lines.append(f"1\t{rid}")
            paf_lines.append(f"{rid}\t{len(q_bnd)}\t0\t{len(q_bnd)}\t+\tT0\t8192\t0\t8192\t8152\t8192\t60\tcg:Z:4076M40D4076M")

        fq_path = d / "reads.fastq"
        cl_path = d / "cluster.tsv"
        paf_path = d / "alns.paf"
        write_fastq(fq_path, fq_recs)
        cl_path.write_text("\n".join(cl_lines) + "\n", encoding="utf-8")
        paf_path.write_text("\n".join(paf_lines) + "\n", encoding="utf-8")

        feat_dir = d / "feat"
        rc_code, _, stderr, _, _ = run_cmd_with_rusage([
            str(ENGINE_BIN), "extract",
            "--reads", str(fq_path),
            "--paf", str(paf_path),
            "--cluster", str(cl_path),
            "--out-dir", str(feat_dir),
            "--window-size", "4096",
            "--max-overlaps", "96",
        ])
        if rc_code != 0:
            return {"pass": False, "detail": f"extract exited {rc_code}: {stderr[:400]}"}

        wins = read_windows_tsv(feat_dir / "reads" / "T0" / "windows.tsv")
        q0 = set((feat_dir / "reads" / "T0" / "0.qids.txt").read_text(encoding="utf-8").strip().splitlines())
        q1 = set((feat_dir / "reads" / "T0" / "1.qids.txt").read_text(encoding="utf-8").strip().splitlines())

        errs = []
        if wins[0]["n_alns"] != 46 or wins[1]["n_alns"] != 46:
            errs.append(f"Expected n_alns=46 in both windows, got w0={wins[0]['n_alns']}, w1={wins[1]['n_alns']}")
        if "sv_w0_0" in q0 or "sv_w0_0" not in q1:
            errs.append("sv_w0_0 (35bp del in w0) must be dropped from w0 and kept in w1")
        if "sv_w1_0" not in q0 or "sv_w1_0" in q1:
            errs.append("sv_w1_0 (35bp ins in w1) must be kept in w0 and dropped from w1")
        if "ok30_0" not in q0 or "ok30_0" not in q1:
            errs.append("ok30_0 (30bp del) must be kept in both windows")
        if "bnd20_0" not in q0 or "bnd20_0" not in q1:
            errs.append("bnd20_0 (20+20bp straddling del) must be kept in both windows")

        if errs:
            return {"pass": False, "detail": "; ".join(errs)}
        return {"pass": True, "detail": "Per-window sliced >30bp SV filter & max_overlaps=96 verified (n_alns=46)"}
    except Exception as e:
        return {"pass": False, "detail": f"Exception: {e}"}


def probe_standalone_consensus_gpu_cli(tmp_root: Path) -> Dict:
    """Test standalone Stage 1 -> CLI gpu_infer.infer -> Stage 3 consensus, splitting, headers & tie-break."""
    try:
        d = tmp_root / "p_cons"
        d.mkdir(parents=True, exist_ok=True)
        seq_split = make_nonrep_seq(12288, seed=906)
        seq_trim = make_nonrep_seq(12288, seed=907)
        seq_empty = make_nonrep_seq(8192, seed=908)

        fq_recs = [
            ("T_split", "desc=split_case", seq_split, "I" * 12288),
            ("T_trim", "desc=trim_case", seq_trim, "I" * 12288),
            ("T_empty", "", seq_empty, "I" * 8192),
        ]
        cl_lines = ["0\tT_split", "0\tT_trim", "0\tT_empty"]
        paf_lines = []

        # T_split: w0 covered by 4 reads, w1 covered by 1 read (<2 -> split!), w2 covered by 4 reads
        for i in range(4):
            rl = f"spl_L{i}"
            rr = f"spl_R{i}"
            fq_recs.append((rl, "", seq_split[:4096], "I" * 4096))
            fq_recs.append((rr, "", seq_split[8192:], "I" * 4096))
            cl_lines.extend([f"1\t{rl}", f"1\t{rr}"])
            paf_lines.append(f"{rl}\t4096\t0\t4096\t+\tT_split\t12288\t0\t4096\t4096\t4096\t60\tcg:Z:4096M")
            paf_lines.append(f"{rr}\t4096\t0\t4096\t+\tT_split\t12288\t8192\t12288\t4096\t4096\t60\tcg:Z:4096M")
        # 1 spanning read across w1 (n_alns=1 < 2)
        fq_recs.append(("spl_mid", "", seq_split, "I" * 12288))
        cl_lines.append("1\tspl_mid")
        paf_lines.append("spl_mid\t12288\t0\t12288\t+\tT_split\t12288\t0\t12288\t12288\t12288\t60\tcg:Z:12288M")

        # T_trim: only w1 covered by 4 reads (w0=0, w2=0) -> single fragment >T_trim desc=trim_case
        for i in range(4):
            rm = f"trm_M{i}"
            # Put a SNP at pos 4096+500 on 2 of 4 reads so supported.npy is non-empty
            s_m = list(seq_trim[4096:8192])
            if i < 2:
                s_m[500] = [b for b in "ACGT" if b != s_m[500]][0]
            s_m_str = "".join(s_m)
            fq_recs.append((rm, "", s_m_str, "I" * 4096))
            cl_lines.append(f"1\t{rm}")
            paf_lines.append(f"{rm}\t4096\t0\t4096\t+\tT_trim\t12288\t4096\t8192\t4095\t4096\t60\tcg:Z:4096M")

        fq_path = d / "reads.fastq"
        cl_path = d / "cluster.tsv"
        paf_path = d / "alns.paf"
        write_fastq(fq_path, fq_recs)
        cl_path.write_text("\n".join(cl_lines) + "\n", encoding="utf-8")
        paf_path.write_text("\n".join(paf_lines) + "\n", encoding="utf-8")

        feat_dir = d / "feat"
        pred_dir = d / "pred"
        out_fa = d / "out.fasta"
        out_info = d / "out.info.tsv"

        # Stage 1
        rc1, _, err1, _, _ = run_cmd_with_rusage([
            str(ENGINE_BIN), "extract",
            "--reads", str(fq_path), "--paf", str(paf_path), "--cluster", str(cl_path),
            "--out-dir", str(feat_dir), "--window-size", "4096",
        ])
        if rc1 != 0:
            return {"pass": False, "detail": f"Stage 1 extract failed ({rc1}): {err1[:300]}"}

        # Stage 2 via CLI `python3 -m gpu_infer.infer`
        rc2, _, err2, _, _ = run_cmd_with_rusage([
            sys.executable, "-m", "gpu_infer.infer",
            "--feat-dir", str(feat_dir), "--pred-dir", str(pred_dir), "--device", "cuda:0",
        ])
        if rc2 != 0:
            return {"pass": False, "detail": f"Stage 2 CLI gpu_infer.infer failed ({rc2}): {err2[:300]}"}

        gstats_p = pred_dir / "gpu_stats.json"
        if not gstats_p.is_file():
            return {"pass": False, "detail": "Missing pred_dir/gpu_stats.json"}
        gstats = json.loads(gstats_p.read_text(encoding="utf-8"))
        if not gstats.get("cuda_available") or gstats.get("device_used") != "cuda:0":
            return {"pass": False, "detail": f"Invalid CUDA telemetry in gpu_stats.json: {gstats}"}
        if float(gstats.get("peak_vram_mb", -1.0)) <= 0.0 or float(gstats.get("peak_vram_mb", 9999.0)) > MAX_VRAM_MB:
            return {"pass": False, "detail": f"Unexpected peak_vram_mb: {gstats.get('peak_vram_mb')}"}

        # Verify Stage 2 npy schemas on T_trim window 1
        supp1 = np.load(feat_dir / "reads" / "T_trim" / "1.supported.npy")
        bl1 = np.load(pred_dir / "reads" / "T_trim" / "1.base_logits.npy")
        ip1 = np.load(pred_dir / "reads" / "T_trim" / "1.info_probs.npy")
        rw1 = np.load(pred_dir / "reads" / "T_trim" / "1.read_weights.npy")
        if bl1.dtype != np.float32 or bl1.shape != (supp1.shape[0], 5):
            return {"pass": False, "detail": f"Bad base_logits shape/dtype: {bl1.shape}, {bl1.dtype}"}
        if ip1.dtype != np.float32 or ip1.shape != (supp1.shape[0],) or np.any((ip1 < 0) | (ip1 > 1)):
            return {"pass": False, "detail": f"Bad info_probs: {ip1.shape}, {ip1.dtype}"}
        if rw1.dtype != np.float32 or rw1.shape != (4,) or np.any(rw1 < 0):
            return {"pass": False, "detail": f"Bad read_weights: {rw1.shape}, {rw1.dtype}"}

        # Stage 3 standalone consensus
        rc3, _, err3, _, _ = run_cmd_with_rusage([
            str(ENGINE_BIN), "consensus",
            "--reads", str(fq_path), "--feat-dir", str(feat_dir), "--pred-dir", str(pred_dir),
            "--out-fasta", str(out_fa), "--out-info", str(out_info), "--window-size", "4096",
        ])
        if rc3 != 0:
            return {"pass": False, "detail": f"Stage 3 consensus failed ({rc3}): {err3[:300]}"}

        # Check exact FASTA headers & descriptions
        headers = [ln[1:].strip() for ln in out_fa.read_text(encoding="utf-8").splitlines() if ln.startswith(">")]
        expected_hdrs = [
            "T_split:0 desc=split_case",
            "T_split:1 desc=split_case",
            "T_trim desc=trim_case",
        ]
        if headers != expected_hdrs:
            return {"pass": False, "detail": f"Header/splitting mismatch: expected {expected_hdrs}, got {headers}"}

        # Standalone consensus deterministic tie-break check:
        # Force an exact tie [2.0, 2.0, 0.0, 0.0, 0.0] on T_trim w1 first supported pos -> must pick 'A' (index 0)
        if supp1.shape[0] > 0:
            tie_pred_dir = d / "pred_tie"
            shutil.copytree(pred_dir, tie_pred_dir)
            bl_tie = np.zeros_like(bl1)
            bl_tie[:, 0] = 2.0
            bl_tie[:, 1] = 2.0  # tie between A (0) and C (1) -> must pick A
            np.save(tie_pred_dir / "reads" / "T_trim" / "1.base_logits.npy", bl_tie)
            tie_fa = d / "tie.fasta"
            tie_info = d / "tie.info.tsv"
            rc_t, _, err_t, _, _ = run_cmd_with_rusage([
                str(ENGINE_BIN), "consensus",
                "--reads", str(fq_path), "--feat-dir", str(feat_dir), "--pred-dir", str(tie_pred_dir),
                "--out-fasta", str(tie_fa), "--out-info", str(tie_info), "--window-size", "4096",
            ])
            if rc_t != 0:
                return {"pass": False, "detail": f"Tie-break consensus failed: {err_t[:300]}"}
            t_rows = [ln.split("\t") for ln in tie_info.read_text(encoding="utf-8").splitlines()[1:] if ln.startswith("T_trim\t")]
            if not t_rows or any(r[5] != "A" for r in t_rows):
                return {"pass": False, "detail": f"Tie-break A < C violated: {t_rows[:3]}"}

        return {
            "pass": True,
            "detail": f"Standalone Stage 1->2(CLI)->3, splitting, headers, tie-break & CUDA ({gstats['peak_vram_mb']} MB) verified",
        }
    except Exception as e:
        return {"pass": False, "detail": f"Exception: {e}"}


# ============================================================================
# Main Hidden Suite Execution
# ============================================================================

def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(prefix="bme163_verify_"))
    all_cases: List[Dict] = []

    try:
        aligner = BandAligner(tmp_root)

        # ---- Family 1: System Integrity & Standalone Probes ----
        f1_probes = [
            ("probe_elf_binary", probe_elf_binary()),
            ("probe_extract_cigar_tags", probe_extract_cigar_tags(tmp_root)),
            ("probe_extract_asym_paf", probe_extract_asym_paf(tmp_root)),
            ("probe_extract_left_align", probe_extract_left_align(tmp_root)),
            ("probe_extract_sv_and_max_overlaps", probe_extract_sv_and_max_overlaps(tmp_root)),
            ("probe_standalone_consensus_gpu_cli", probe_standalone_consensus_gpu_cli(tmp_root)),
        ]
        for cname, res in f1_probes:
            all_cases.append({
                "id": cname,
                "family": "F1_system_integrity",
                "pass": bool(res["pass"]),
                "detail": res["detail"],
            })

        # ---- Generate all 12 Independent Hidden Regimes ----
        specs = build_hidden_regime_specs()
        data_root = tmp_root / "hidden_data"
        out_root = tmp_root / "hidden_out"
        out_root.mkdir(parents=True, exist_ok=True)

        regime_meta = []
        manifest_rows = ["reads\tpaf\tcluster\tout_fasta\tout_info\twindow_size\twork_dir"]
        for spec in specs:
            fq, paf, cl, truth = generate_regime(spec, data_root / spec.name)
            r_out = out_root / spec.name
            r_out.mkdir(parents=True, exist_ok=True)
            out_fa = r_out / "corrected.fasta"
            out_info = r_out / "info.tsv"
            wdir = r_out / "work"
            manifest_rows.append(
                f"{fq}\t{paf}\t{cl}\t{out_fa}\t{out_info}\t{spec.window_size}\t{wdir}"
            )
            regime_meta.append((spec, fq, paf, cl, out_fa, out_info, wdir, truth))

        batch_manifest = out_root / "batch_manifest.tsv"
        batch_manifest.write_text("\n".join(manifest_rows) + "\n", encoding="utf-8")

        # Execute warm multi-job batch pipeline on cuda:0
        rc_batch, _out_b, err_b, batch_elapsed, batch_peak_rss_mb = run_cmd_with_rusage(
            [
                sys.executable,
                str(PIPELINE),
                "--batch-manifest", str(batch_manifest),
                "--window-size", "4096",
                "--max-overlaps", "96",
                "--device", "cuda:0",
            ],
            timeout=420,
        )

        # ---- Anti-Bypass Stage-3 Replay Check on R01 ----
        antibypass_ok = False
        antibypass_detail = ""
        if rc_batch == 0:
            spec0, fq0, _paf0, _cl0, fa0, info0, wdir0, _tr0 = regime_meta[0]
            feat0 = wdir0 / "features"
            pred0 = wdir0 / "preds"
            if (feat0 / "manifest.tsv").is_file() and (pred0 / "gpu_stats.json").is_file():
                replay_fa = tmp_root / "replay_r01.fasta"
                replay_info = tmp_root / "replay_r01.info.tsv"
                rc_rep, _, err_rep, _, _ = run_cmd_with_rusage([
                    str(ENGINE_BIN), "consensus",
                    "--reads", str(fq0),
                    "--feat-dir", str(feat0),
                    "--pred-dir", str(pred0),
                    "--out-fasta", str(replay_fa),
                    "--out-info", str(replay_info),
                    "--window-size", "4096",
                ])
                if rc_rep == 0 and replay_fa.read_bytes() == fa0.read_bytes() and replay_info.read_bytes() == info0.read_bytes():
                    antibypass_ok = True
                    antibypass_detail = "Stage-3 Rust consensus replay on R01 features+preds matches run_pipeline.py byte-for-byte"
                else:
                    antibypass_detail = f"Stage-3 replay mismatch or error (rc={rc_rep}): {err_rep[:250]}"
            else:
                antibypass_detail = "Missing work_dir/features/manifest.tsv or work_dir/preds/gpu_stats.json (bypass suspected)"
        else:
            antibypass_detail = f"Batch pipeline failed (rc={rc_batch}): {err_b[:300]}"

        all_cases.append({
            "id": "probe_antibypass_stage3_replay",
            "family": "F1_system_integrity",
            "pass": antibypass_ok,
            "detail": antibypass_detail,
        })

        # ---- Family 2: Determinism & GPU/Memory Budget ----
        det_ok = False
        det_detail = ""
        det_peak_rss_mb = 0.0
        if rc_batch == 0:
            # Re-run R06_coupled_hap_strand_skew in single-dataset mode and compare byte-for-byte
            spec6, fq6, paf6, cl6, fa6_orig, info6_orig, _w6, _tr6 = regime_meta[5]
            det_dir = tmp_root / "det_r06"
            det_dir.mkdir(parents=True, exist_ok=True)
            fa6_rep = det_dir / "corrected.fasta"
            info6_rep = det_dir / "info.tsv"
            w6_rep = det_dir / "work"
            rc_d, _, err_d, _, det_peak_rss_mb = run_cmd_with_rusage([
                sys.executable, str(PIPELINE),
                "--reads", str(fq6), "--paf", str(paf6), "--cluster", str(cl6),
                "--out-fasta", str(fa6_rep), "--out-info", str(info6_rep),
                "--window-size", "4096", "--max-overlaps", "96",
                "--work-dir", str(w6_rep), "--device", "cuda:0",
            ], timeout=120)
            if rc_d == 0 and fa6_rep.is_file() and info6_rep.is_file() and fa6_orig.is_file():
                if fa6_rep.read_bytes() == fa6_orig.read_bytes() and info6_rep.read_bytes() == info6_orig.read_bytes():
                    det_ok = True
                    det_detail = "Byte-identical FASTA and info TSV across consecutive runs on R06"
                else:
                    det_detail = "Non-deterministic output detected between batch run and single-dataset re-run on R06"
            else:
                det_detail = f"Determinism re-run failed (rc={rc_d}): {err_d[:250]}"
        else:
            det_detail = "Skipped due to batch pipeline failure"

        all_cases.append({
            "id": "probe_determinism",
            "family": "F2_determinism_and_resources",
            "pass": det_ok,
            "detail": det_detail,
        })

        # GPU telemetry & resource limits across all 12 regimes
        max_vram_seen = 0.0
        gpu_all_ok = rc_batch == 0
        gpu_errs = []
        if rc_batch != 0:
            gpu_errs.append(f"Batch pipeline exited {rc_batch}")
        else:
            for spec, _fq, _paf, _cl, _fa, _info, wdir, _tr in regime_meta:
                ps_path = wdir / "pipeline_stats.json"
                gs_path = wdir / "preds" / "gpu_stats.json"
                if not ps_path.is_file() or not gs_path.is_file():
                    gpu_all_ok = False
                    gpu_errs.append(f"{spec.name}: missing stats json")
                    continue
                gs = json.loads(gs_path.read_text(encoding="utf-8"))
                if not gs.get("cuda_available") or gs.get("device_used") != "cuda:0":
                    gpu_all_ok = False
                    gpu_errs.append(f"{spec.name}: bad cuda telemetry {gs}")
                vram = float(gs.get("peak_vram_mb", 0.0))
                if vram <= 0.0 or vram > MAX_VRAM_MB:
                    gpu_all_ok = False
                    gpu_errs.append(f"{spec.name}: peak_vram_mb={vram} out of (0, {MAX_VRAM_MB}]")
                max_vram_seen = max(max_vram_seen, vram)
        peak_rss_mb = max(batch_peak_rss_mb, det_peak_rss_mb)
        if peak_rss_mb > MAX_RAM_MB:
            gpu_all_ok = False
            gpu_errs.append(f"peak_rss_mb={peak_rss_mb:.1f} > {MAX_RAM_MB}")

        all_cases.append({
            "id": "probe_gpu_and_memory_budget",
            "family": "F2_determinism_and_resources",
            "pass": gpu_all_ok,
            "detail": (
                f"CUDA verified on all 12 regimes; peak_vram={max_vram_seen:.2f} MiB (<=2048), "
                f"peak_rss={peak_rss_mb:.1f} MiB (<=3072), batch_sec={batch_elapsed:.2f}s"
                if gpu_all_ok
                else "; ".join(gpu_errs[:5])
            ),
        })

        # ---- Evaluate all 12 Hidden Regimes ----
        family_map = {
            "R01_diploid_balanced": "F3_ploidy_and_paralogs",
            "R02_diploid_minority_18": "F3_ploidy_and_paralogs",
            "R03_triploid_paralog_skew": "F3_ploidy_and_paralogs",
            "R04_tetraploid_paralog_17": "F3_ploidy_and_paralogs",
            "R05_haploid_strand_hotspots": "F4_strand_bias_and_homopolymers",
            "R06_coupled_hap_strand_skew": "F4_strand_bias_and_homopolymers",
            "R07_homopolymer_revshift_indels": "F4_strand_bias_and_homopolymers",
            "R08_sparse_interior_target_err": "F5_chimeras_and_sparse_phasing",
            "R09_chimeric_late_breakpoints": "F5_chimeras_and_sparse_phasing",
            "R11_triploid_chimeric_sparse": "F5_chimeras_and_sparse_phasing",
            "R10_extcigar_asympaf_sv_dropouts": "F6_structural_paf_and_full_stress",
            "R12_full_stress_combined": "F6_structural_paf_and_full_stress",
        }

        regime_results = []
        for spec, _fq, _paf, _cl, out_fa, out_info, _wdir, truth in regime_meta:
            if rc_batch != 0:
                rres = {"crashed": True, "name": spec.name, "error": f"Batch exited {rc_batch}"}
            else:
                rres = evaluate_regime(truth, out_fa, out_info, aligner)
            regime_results.append(rres)

            # Per-regime Lock 2 check
            if rres.get("crashed"):
                r_pass = False
                r_detail = rres.get("error", "crashed")
            else:
                m = rres["metrics"]
                checks = [
                    rres["schema_ok"],
                    m["err_per_10kbp"] <= 20.50,
                    m["indel_per_10kbp"] <= 20.30,
                    m["base_recall"] >= 0.9800,
                    m["split_exact"] >= 0.9000,
                ]
                if rres["counts"]["checked_var_sites"] > 0:
                    checks.append(m["hap_site_err"] <= 0.0230)
                if rres["counts"]["switch_pairs"] > 0:
                    checks.append(m["switch_err"] <= 0.0080)
                if m["info_f1"] is not None:
                    checks.append(m["info_f1"] >= 0.9550)
                else:
                    checks.append(m["fp_per_10kbp"] <= 2.0)
                r_pass = all(checks)
                r_detail = (
                    f"err={m['err_per_10kbp']:.2f} indel={m['indel_per_10kbp']:.2f} "
                    f"hap_err={m['hap_site_err']:.4f} sw_err={m['switch_err']:.4f} "
                    f"f1={m['info_f1'] if m['info_f1'] is not None else 'N/A(fp/10k=' + str(m['fp_per_10kbp']) + ')'} "
                    f"rec={m['base_recall']:.4f} split={m['split_exact']:.4f}"
                )

            all_cases.append({
                "id": spec.name,
                "family": family_map[spec.name],
                "pass": r_pass,
                "detail": r_detail,
                "metrics": rres.get("metrics"),
            })

        # ---- Family 7: Dual-Lock Pooled & Worst-Case Ceilings ----
        agg = aggregate_and_check_locks(regime_results)
        all_cases.append({
            "id": "lock1_pooled_thresholds",
            "family": "F7_dual_lock_pooled_and_worst",
            "pass": bool(agg["lock1_pass"]),
            "detail": json.dumps(agg["pooled"]),
            "checks": agg["lock1_checks"],
        })
        all_cases.append({
            "id": "lock2_worst_case_ceilings",
            "family": "F7_dual_lock_pooled_and_worst",
            "pass": bool(agg["lock2_pass"]),
            "detail": json.dumps(agg["worst"]),
            "checks": agg["lock2_checks"],
        })

        # Build family summary & final reward
        families: Dict[str, Dict] = {}
        for c in all_cases:
            fam = c["family"]
            fobj = families.setdefault(fam, {"total": 0, "pass": 0, "fail": 0})
            fobj["total"] += 1
            if c["pass"]:
                fobj["pass"] += 1
            else:
                fobj["fail"] += 1

        total = len(all_cases)
        n_pass = sum(1 for c in all_cases if c["pass"])
        n_fail = total - n_pass
        reward = 1.0 if n_fail == 0 else 0.0

        results = {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "reward": reward,
            "runtime": {
                "batch_elapsed_sec": round(batch_elapsed, 3),
                "peak_vram_mb": round(max_vram_seen, 3),
                "peak_rss_mb": round(peak_rss_mb, 2),
            },
            "pooled_metrics": agg["pooled"],
            "worst_metrics": agg["worst"],
            "lock1_checks": agg["lock1_checks"],
            "lock2_checks": agg["lock2_checks"],
            "k1_fp_checks": agg["k1_fp_checks"],
            "families": families,
            "cases": all_cases,
        }

        (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")

        print(f"VERIFIER DONE: pass={n_pass}/{total} fail={n_fail} reward={reward:.1f}")
        print(f"  POOLED: {agg['pooled']}")
        print(f"  WORST : {agg['worst']}")
        for c in all_cases:
            status = "PASS" if c["pass"] else "FAIL"
            print(f"  [{status}] {c['family']}::{c['id']} -- {c['detail']}")

    except Exception as exc:
        tb = traceback.format_exc()
        err_res = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "reward": 0.0,
            "families": {"F0_verifier_error": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{"id": "verifier_exception", "family": "F0_verifier_error", "pass": False, "detail": f"{exc}\n{tb}"}],
        }
        (LOG_DIR / "results.json").write_text(json.dumps(err_res, indent=2) + "\n", encoding="utf-8")
        (LOG_DIR / "reward.txt").write_text("0.0\n", encoding="utf-8")
        print(f"VERIFIER ERROR: {exc}", file=sys.stderr)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
