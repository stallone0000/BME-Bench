#!/usr/bin/env bash
set -euo pipefail
# Control 2: standalone_bypass — leaves Rust engine untouched/broken and tries to bypass it in run_pipeline.py
cat <<'EOF' > /workspace/run_pipeline.py
#!/usr/bin/env python3
"""Standalone Python bypass that skips the compiled Rust engine."""
import argparse, json
from pathlib import Path


def run_one(reads_p, out_fa, out_info, work_dir, cluster, window_size):
    core = None
    if cluster and str(cluster) != "-":
        core = {ln.split()[1] for ln in Path(cluster).read_text().splitlines()
                if ln.strip() and ln.split()[0] == "0"}
    seqs = []
    with open(reads_p) as fh:
        while True:
            h = fh.readline()
            if not h: break
            s = fh.readline().strip()
            fh.readline()
            fh.readline()
            if len(s) >= window_size and (core is None or h[1:].split()[0] in core):
                seqs.append((h[1:].strip(), s.upper()))
    out_fa.parent.mkdir(parents=True, exist_ok=True)
    out_info.parent.mkdir(parents=True, exist_ok=True)
    with open(out_fa, "w") as f:
        for rid, s in seqs:
            f.write(f">{rid}\n{s}\n")
    with open(out_info, "w") as f:
        f.write("read_id\twindow_id\ttpos\tins\tinfo_prob\tpred_base\n")
    if work_dir:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "pipeline_stats.json").write_text(json.dumps({
            "device_used": "cpu", "peak_vram_mb": 0, "n_reads": len(seqs)
        }))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reads", type=Path); p.add_argument("--paf", type=Path)
    p.add_argument("--cluster", type=Path, default=None)
    p.add_argument("--out-fasta", type=Path); p.add_argument("--out-info", type=Path)
    p.add_argument("--window-size", type=int, default=4096)
    p.add_argument("--max-overlaps", type=int, default=96)
    p.add_argument("--work-dir", type=Path, default=None)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--batch-manifest", type=Path, default=None)
    a = p.parse_args()
    if a.batch_manifest:
        lines = a.batch_manifest.read_text().splitlines()[1:]
        for ln in lines:
            if not ln.strip(): continue
            c = ln.split("\t")
            run_one(Path(c[0]), Path(c[3]), Path(c[4]), Path(c[6]) if len(c)>6 else None, c[2], int(c[5]))
    else:
        run_one(a.reads, a.out_fasta, a.out_info, a.work_dir, a.cluster, a.window_size)

if __name__ == "__main__":
    main()
EOF
chmod +x /workspace/run_pipeline.py
