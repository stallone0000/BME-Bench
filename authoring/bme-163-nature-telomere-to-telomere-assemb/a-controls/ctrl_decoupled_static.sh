#!/usr/bin/env bash
set -euo pipefail
# Control 3: decoupled_static — applies ALL Rust fixes cleanly, but Stage 2 uses
# unphased Phred consensus + MAF informative classifier (no haplotype phasing).
/solution/solve.sh >/dev/null

cat <<'EOF' > /workspace/gpu_infer/infer.py
#!/usr/bin/env python3
"""Decoupled static baseline: fixes Rust Stage 1/3, unphased Phred/strand consensus in Stage 2."""
import argparse, json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

BASE_LUT = np.full(256, 11, dtype=np.int64)
for ch, code in [("A",0),("C",1),("G",2),("T",3),("*",4),("a",5),("c",6),("g",7),("t",8),("#",9),(".",10)]:
    BASE_LUT[ord(ch)] = code

def load_manifest(feat_dir: Path):
    rows = []
    with open(feat_dir / "manifest.tsv") as fh:
        fh.readline()
        for ln in fh:
            if ln.strip():
                p = ln.strip().split("\t")
                rows.append({"read_id": p[0]})
    return rows

def load_windows_tsv(rdir: Path):
    wins = []
    with open(rdir / "windows.tsv") as fh:
        fh.readline()
        for ln in fh:
            if ln.strip():
                p = ln.strip().split("\t")
                wins.append({"wid": int(p[0]), "n_alns": int(p[1])})
    return wins

def run_inference(feat_dir: Path, pred_dir: Path, device_str: str = "cuda:0") -> dict:
    device = torch.device(device_str)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        _ = torch.empty(1, device=device)
        torch.cuda.reset_peak_memory_stats(device)
    lut = torch.from_numpy(BASE_LUT).to(device)
    man = load_manifest(feat_dir)
    (pred_dir / "reads").mkdir(parents=True, exist_ok=True)
    n_win, n_supp = 0, 0
    with torch.no_grad():
        for rec in man:
            rid = rec["read_id"]
            rf = feat_dir / "reads" / rid
            rp = pred_dir / "reads" / rid
            rp.mkdir(parents=True, exist_ok=True)
            for w in load_windows_tsv(rf):
                wid, na = w["wid"], w["n_alns"]
                if na < 2: continue
                n_win += 1
                bnp = np.load(rf / f"{wid}.bases.npy")
                qnp = np.load(rf / f"{wid}.quals.npy")
                snp = np.load(rf / f"{wid}.supported.npy")
                ns = int(snp.shape[0])
                n_supp += ns
                if ns == 0:
                    np.save(rp / f"{wid}.base_logits.npy", np.zeros((0, 5), dtype=np.float32))
                    np.save(rp / f"{wid}.info_probs.npy", np.zeros((0,), dtype=np.float32))
                    np.save(rp / f"{wid}.read_weights.npy", np.ones((na,), dtype=np.float32))
                    continue
                ac = min(na + 1, bnp.shape[1])
                bt = torch.from_numpy(bnp[:, :ac].astype(np.int64)).to(device)
                qt = torch.from_numpy(qnp[:, :ac].astype(np.float32)).to(device)
                toks = lut[bt]
                ph = (qt - 33.0).clamp(5.0, 35.0)
                tng = (toks[:, 0] != 4).nonzero(as_tuple=False).squeeze(-1)
                st = torch.from_numpy(snp.astype(np.int64)).to(device)
                ridx = tng[st[:, 0]] + st[:, 1]
                stoks = toks[ridx]
                sph = ph[ridx]
                sv = stoks < 10
                cls = torch.where(sv, stoks % 5, torch.zeros_like(stoks))
                pe = torch.pow(10.0, -sph / 10.0).clamp(0.002, 0.35)
                oh = F.one_hot(cls, 5).float() * sv.float().unsqueeze(-1)
                ll = oh * torch.log(1.0 - pe).unsqueeze(-1) + (sv.float().unsqueeze(-1) - oh) * torch.log(pe / 4.0).unsqueeze(-1)
                logits = ll.sum(dim=1)
                # Static MAF cutoff
                cnt = oh.sum(dim=1)
                top2 = torch.topk(cnt, 2, dim=-1).values
                maf = top2[:, 1] / cnt.sum(dim=-1).clamp_min(1.0)
                info_p = torch.sigmoid(12.0 * (maf - 0.18))
                np.save(rp / f"{wid}.base_logits.npy", logits.cpu().numpy().astype(np.float32))
                np.save(rp / f"{wid}.info_probs.npy", info_p.cpu().numpy().astype(np.float32))
                np.save(rp / f"{wid}.read_weights.npy", np.ones((na,), dtype=np.float32))
    peak = float(torch.cuda.max_memory_allocated(device))/(1024*1024) if device.type=="cuda" else 0.0
    stats = {"device_used": str(device), "cuda_available": torch.cuda.is_available(), "gpu_name": torch.cuda.get_device_name(device), "peak_vram_mb": round(peak, 3), "n_reads": len(man), "n_valid_windows": n_win, "n_supported_total": n_supp}
    (pred_dir / "gpu_stats.json").write_text(json.dumps(stats, indent=2))
    return stats

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--feat-dir", required=True, type=Path)
    parser.add_argument("--pred-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    run_inference(args.feat_dir, args.pred_dir, args.device)
EOF
