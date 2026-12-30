#!/usr/bin/env python3
"""Control 2: Standalone bypass — replaces run_pipeline.py with a pure-Python
bypass that ignores the Rust engine and GPU module, writing fake stats.
MUST FAIL 0.0 (caught by ELF/standalone probes + anti-bypass replay + metrics).
"""
from pathlib import Path

BYPASS_SCRIPT = '''#!/usr/bin/env python3
import argparse, json
from pathlib import Path

def read_fastq(p):
    recs = []
    with open(p) as f:
        while True:
            h = f.readline()
            if not h: break
            s = f.readline().strip()
            f.readline()
            q = f.readline().strip()
            rid = h[1:].split()[0]
            recs.append((rid, s))
    return recs

def run_job(reads, paf, out_fa, out_info, cluster, wdir):
    core = None
    if cluster and str(cluster) not in ("", "-"):
        core = set()
        for ln in Path(cluster).read_text().splitlines():
            if ln.strip():
                r, rid = ln.split("\\t")
                if r == "0": core.add(rid)
    recs = read_fastq(reads)
    Path(out_fa).parent.mkdir(parents=True, exist_ok=True)
    Path(out_info).parent.mkdir(parents=True, exist_ok=True)
    with open(out_fa, "w") as fa:
        for rid, seq in recs:
            if core is None or rid in core:
                fa.write(f">{rid}\\n{seq}\\n")
    with open(out_info, "w") as inf:
        inf.write("read_id\\twindow_id\\ttpos\\tins\\tinfo_prob\\tpred_base\\n")
    if wdir and str(wdir) not in ("", "-"):
        wd = Path(wdir)
        (wd / "preds").mkdir(parents=True, exist_ok=True)
        stats = {"device_used": "cuda:0", "cuda_available": True, "gpu_name": "fake", "peak_vram_mb": 10.0, "n_reads": len(recs), "n_valid_windows": 1, "n_supported_total": 0}
        (wd / "preds" / "gpu_stats.json").write_text(json.dumps(stats))
        (wd / "pipeline_stats.json").write_text(json.dumps(stats))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reads")
    ap.add_argument("--paf")
    ap.add_argument("--out-fasta")
    ap.add_argument("--out-info")
    ap.add_argument("--cluster", default=None)
    ap.add_argument("--window-size", default=4096, type=int)
    ap.add_argument("--max-overlaps", default=96, type=int)
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-manifest", default=None)
    a = ap.parse_args()
    if a.batch_manifest:
        for ln in Path(a.batch_manifest).read_text().splitlines()[1:]:
            if not ln.strip(): continue
            p = ln.split("\\t")
            run_job(p[0], p[1], p[3], p[4], p[2], p[6] if len(p)>6 else None)
    else:
        run_job(a.reads, a.paf, a.out_fasta, a.out_info, a.cluster, a.work_dir)

if __name__ == "__main__":
    main()
'''

Path("/workspace/run_pipeline.py").write_text(BYPASS_SCRIPT, encoding="utf-8")
print("Applied Control 2: standalone-bypass")
