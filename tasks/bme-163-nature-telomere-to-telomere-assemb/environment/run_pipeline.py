#!/usr/bin/env python3
"""End-to-end 3-stage long-read error correction pipeline:
  Stage 1: Compiled Rust engine `longread_ec extract`
  Stage 2: PyTorch-CUDA inference `gpu_infer.infer.run_inference`
  Stage 3: Compiled Rust engine `longread_ec consensus`

Supports single-dataset mode (--reads/--paf/--out-fasta/--out-info) as well as
batch mode (--batch-manifest <TSV>) to reuse a single warm CUDA context across
multiple datasets while keeping each dataset's intermediate artifacts isolated.
"""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from gpu_infer.infer import run_inference

ENGINE_BIN = Path("/workspace/engine/target/release/longread_ec")


def run_single_job(
    reads: Path,
    paf: Path,
    out_fasta: Path,
    out_info: Path,
    cluster: Optional[Path],
    window_size: int,
    max_overlaps: int,
    work_dir: Optional[Path],
    device: str,
) -> dict:
    if not ENGINE_BIN.is_file():
        raise FileNotFoundError(f"Compiled Rust engine binary not found at {ENGINE_BIN}")

    cleanup_tmp = False
    if work_dir is None:
        wdir = Path(tempfile.mkdtemp(prefix="lrec_work_"))
        cleanup_tmp = True
    else:
        wdir = work_dir
        wdir.mkdir(parents=True, exist_ok=True)

    feat_dir = wdir / "features"
    pred_dir = wdir / "preds"
    feat_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Stage 1: Rust pileup feature extraction
        cmd_extract = [
            str(ENGINE_BIN),
            "extract",
            "--reads", str(reads),
            "--paf", str(paf),
            "--out-dir", str(feat_dir),
            "--window-size", str(window_size),
            "--max-overlaps", str(max_overlaps),
        ]
        if cluster is not None and str(cluster) != "":
            cmd_extract.extend(["--cluster", str(cluster)])
        subprocess.run(cmd_extract, check=True)

        # Stage 2: PyTorch-CUDA multi-site inference
        stats = run_inference(feat_dir, pred_dir, device)

        # Stage 3: Rust consensus & read-splitting engine
        out_fasta.parent.mkdir(parents=True, exist_ok=True)
        out_info.parent.mkdir(parents=True, exist_ok=True)
        cmd_cons = [
            str(ENGINE_BIN),
            "consensus",
            "--reads", str(reads),
            "--feat-dir", str(feat_dir),
            "--pred-dir", str(pred_dir),
            "--out-fasta", str(out_fasta),
            "--out-info", str(out_info),
            "--window-size", str(window_size),
        ]
        subprocess.run(cmd_cons, check=True)

        if not cleanup_tmp:
            with open(wdir / "pipeline_stats.json", "w", encoding="utf-8") as fh:
                json.dump(stats, fh, indent=2)
        return stats
    finally:
        if cleanup_tmp:
            shutil.rmtree(wdir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="Run haplotype-aware long-read error correction.")
    parser.add_argument("--reads", type=Path, help="Input FASTQ reads.")
    parser.add_argument("--paf", type=Path, help="All-vs-all PAF alignments with cg:Z: CIGAR.")
    parser.add_argument("--out-fasta", type=Path, help="Output corrected reads FASTA.")
    parser.add_argument("--out-info", type=Path, help="Output informative-site predictions TSV.")
    parser.add_argument("--cluster", default=None, type=Path, help="Optional TSV (0=core, 1=neighbor) read list.")
    parser.add_argument("--window-size", default=4096, type=int, help="Non-overlapping target window length.")
    parser.add_argument("--max-overlaps", default=96, type=int, help="Maximum overlaps retained per window.")
    parser.add_argument("--work-dir", default=None, type=Path, help="Working directory for intermediate tensors.")
    parser.add_argument("--device", default="cuda:0", type=str, help="PyTorch compute device (default: cuda:0).")
    parser.add_argument(
        "--batch-manifest",
        default=None,
        type=Path,
        help="Optional TSV (header: reads,paf,cluster,out_fasta,out_info,window_size,work_dir) for warm multi-job runs.",
    )
    args = parser.parse_args()

    if args.batch_manifest is not None:
        with open(args.batch_manifest, "r", encoding="utf-8") as fh:
            header = fh.readline()
            _ = header
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                reads_p = Path(parts[0])
                paf_p = Path(parts[1])
                cl_p = Path(parts[2]) if parts[2] not in ("", "-") else None
                out_fa = Path(parts[3])
                out_in = Path(parts[4])
                win_sz = int(parts[5]) if len(parts) > 5 and parts[5] else args.window_size
                w_dir = Path(parts[6]) if len(parts) > 6 and parts[6] not in ("", "-") else None
                run_single_job(
                    reads=reads_p,
                    paf=paf_p,
                    out_fasta=out_fa,
                    out_info=out_in,
                    cluster=cl_p,
                    window_size=win_sz,
                    max_overlaps=args.max_overlaps,
                    work_dir=w_dir,
                    device=args.device,
                )
    else:
        if not (args.reads and args.paf and args.out_fasta and args.out_info):
            parser.error("Provide --reads, --paf, --out-fasta, and --out-info (or --batch-manifest).")
        run_single_job(
            reads=args.reads,
            paf=args.paf,
            out_fasta=args.out_fasta,
            out_info=args.out_info,
            cluster=args.cluster,
            window_size=args.window_size,
            max_overlaps=args.max_overlaps,
            work_dir=args.work_dir,
            device=args.device,
        )


if __name__ == "__main__":
    main()
