#!/usr/bin/env python3
"""Minimal public sanity check: verifies Rust binary, GPU execution, and output schema only."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

SMOKE_DIR = Path("/workspace/smoke")
ENGINE_BIN = Path("/workspace/engine/target/release/longread_ec")
PIPELINE = Path("/workspace/run_pipeline.py")


def parse_fasta(path: Path) -> dict:
    seqs = {}
    name = None
    chunks = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    seqs[name] = "".join(chunks)
                name = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
        if name is not None:
            seqs[name] = "".join(chunks)
    return seqs


def main():
    if not ENGINE_BIN.is_file():
        print(f"FAIL: missing compiled Rust engine binary: {ENGINE_BIN}", file=sys.stderr)
        sys.exit(1)

    with tempfile.TemporaryDirectory(prefix="smoke_lrec_") as tmp:
        tmp_path = Path(tmp)
        out_fasta = tmp_path / "corrected.fasta"
        out_info = tmp_path / "info.tsv"
        work_dir = tmp_path / "work"

        cmd = [
            sys.executable,
            str(PIPELINE),
            "--reads", str(SMOKE_DIR / "smoke_reads.fastq"),
            "--paf", str(SMOKE_DIR / "smoke_overlaps.paf"),
            "--cluster", str(SMOKE_DIR / "smoke_cluster.tsv"),
            "--out-fasta", str(out_fasta),
            "--out-info", str(out_info),
            "--window-size", "4096",
            "--work-dir", str(work_dir),
            "--device", "cuda:0",
        ]
        subprocess.run(cmd, check=True)

        assert out_fasta.is_file(), "Missing output FASTA"
        assert out_info.is_file(), "Missing output info TSV"

        stats_path = work_dir / "pipeline_stats.json"
        assert stats_path.is_file(), "Missing pipeline_stats.json"
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        assert stats["cuda_available"] is True, f"CUDA not available: {stats}"
        assert stats["device_used"].startswith("cuda"), f"Expected CUDA device: {stats}"

        seqs = parse_fasta(out_fasta)
        assert len(seqs) >= 2, f"Expected >=2 corrected core reads, got {len(seqs)}"
        for rid, seq in seqs.items():
            assert len(seq) >= 7500, f"Read {rid} unexpectedly short: {len(seq)}"
            assert set(seq) <= {"A", "C", "G", "T"}, f"Invalid bases in {rid}"

        lines = out_info.read_text(encoding="utf-8").splitlines()
        assert lines[0] == "read_id\twindow_id\ttpos\tins\tinfo_prob\tpred_base", f"Bad header: {lines[0]}"
        for ln in lines[1:]:
            parts = ln.split("\t")
            assert len(parts) == 6, f"Bad TSV row: {ln}"
            p = float(parts[4])
            assert 0.0 <= p <= 1.0, f"info_prob out of [0,1]: {p}"
            assert parts[5] in {"A", "C", "G", "T", "*"}, f"Invalid pred_base: {parts[5]}"

        print(
            f"SMOKE OK: {len(seqs)} corrected reads, {len(lines) - 1} supported rows, "
            f"device={stats['device_used']} ({stats['gpu_name']}), peak_vram={stats['peak_vram_mb']} MB"
        )


if __name__ == "__main__":
    main()
