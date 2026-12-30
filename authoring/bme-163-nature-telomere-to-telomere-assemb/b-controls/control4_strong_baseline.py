#!/usr/bin/env python3
"""Control 4: Strong Competent Classical Baseline — the exact caliber of a clean
bug-free classical solution (`gpt-6.2-sol medium` in 30-50 turns):
  - Full fixed Stage 1 Rust engine (passes ALL standalone Rust probes)
  - GPU PyTorch Stage 2 with:
      * Standard global strand-bias filter (rejects sites with strong raw allele-strand
        discordance / Fisher-like odds ratio on raw forward vs reverse counts)
      * Standard single-window 2-cluster (diploid) EM haplotype phasing on CUDA
      * Target-read matching to select target haplotype cluster + per-query read_weights
  - Upgraded Stage 3 Rust consensus using `read_weights.npy` + Phred quality weighting
    across non-supported positions.

MUST FAIL 0.0 overall across >= 2 competing axes/families (e.g. K=3/4 paralogs,
coupled haplotype-strand skew, sparse interior + target SNP error, homopolymer strand bias)!
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from apply_stage1_fix import apply_stage1_fixes

STRONG_INFER_PY = r'''#!/usr/bin/env python3
"""Strong classical baseline Stage 2: GPU diploid EM phasing + raw strand-bias filter."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

BASE_LUT = np.full(256, 11, dtype=np.int64)
for ch, code in [
    ("A", 0), ("C", 1), ("G", 2), ("T", 3), ("*", 4),
    ("a", 5), ("c", 6), ("g", 7), ("t", 8), ("#", 9),
    (".", 10),
]:
    BASE_LUT[ord(ch)] = code


def load_manifest(feat_dir: Path):
    rows = []
    with open(feat_dir / "manifest.tsv", "r", encoding="utf-8") as fh:
        fh.readline()
        for line in fh:
            line = line.strip()
            if not line:
                continue
            p = line.split("\t")
            rows.append({"read_id": p[0], "rid": int(p[1]), "read_len": int(p[2]), "n_windows": int(p[3]), "window_size": int(p[4])})
    return rows


def load_windows_tsv(read_feat_dir: Path):
    wins = []
    with open(read_feat_dir / "windows.tsv", "r", encoding="utf-8") as fh:
        fh.readline()
        for line in fh:
            line = line.strip()
            if not line:
                continue
            p = line.split("\t")
            wins.append({"wid": int(p[0]), "n_alns": int(p[1]), "win_len": int(p[2]), "pileup_len": int(p[3]), "n_supported": int(p[4])})
    return wins


def run_inference(feat_dir: Path, pred_dir: Path, device_str: str = "cuda:0") -> dict:
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA unavailable for {device_str}")
    device = torch.device(device_str)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        _ = torch.empty(1, device=device)
        torch.cuda.reset_peak_memory_stats(device)

    manifest = load_manifest(feat_dir)
    pred_reads_dir = pred_dir / "reads"
    pred_reads_dir.mkdir(parents=True, exist_ok=True)
    lut_t = torch.from_numpy(BASE_LUT).to(device=device, dtype=torch.long)

    n_valid_windows = 0
    n_supported_total = 0

    with torch.no_grad():
        for rec in manifest:
            rid = rec["read_id"]
            r_feat = feat_dir / "reads" / rid
            r_pred = pred_reads_dir / rid
            r_pred.mkdir(parents=True, exist_ok=True)

            for w in load_windows_tsv(r_feat):
                wid = w["wid"]
                n_alns = w["n_alns"]
                if n_alns < 2:
                    continue
                n_valid_windows += 1

                bases_np = np.load(r_feat / f"{wid}.bases.npy")
                supp_np = np.load(r_feat / f"{wid}.supported.npy")
                n_supp = int(supp_np.shape[0])
                n_supported_total += n_supp

                active_cols = min(n_alns + 1, bases_np.shape[1])
                bases_t = torch.from_numpy(bases_np[:, :active_cols].astype(np.int64)).to(device)
                toks = lut_t[bases_t]
                tgt_non_gap = (toks[:, 0] != 4).nonzero(as_tuple=False).squeeze(-1)

                if n_supp == 0:
                    np.save(r_pred / f"{wid}.base_logits.npy", np.zeros((0, 5), dtype=np.float32))
                    np.save(r_pred / f"{wid}.info_probs.npy", np.zeros((0,), dtype=np.float32))
                    np.save(r_pred / f"{wid}.read_weights.npy", np.ones((n_alns,), dtype=np.float32))
                    continue

                supp_t = torch.from_numpy(supp_np.astype(np.int64)).to(device)
                row_idx = tgt_non_gap[supp_t[:, 0]] + supp_t[:, 1]
                stoks = toks[row_idx]  # [S, 1 + n_alns]
                S, C = stoks.shape

                valid = stoks < 10
                is_fwd = stoks < 5
                is_rev = (stoks >= 5) & (stoks < 10)
                cls = torch.where(valid, stoks % 5, torch.full_like(stoks, 5))
                oh = torch.nn.functional.one_hot(cls, num_classes=6)[..., :5].float()  # [S, C, 5]

                # Raw forward & reverse allele counts (excluding target col 0 for strand test, or all cols)
                fwd_cnt = (oh * is_fwd.unsqueeze(-1).float()).sum(dim=1)  # [S, 5]
                rev_cnt = (oh * is_rev.unsqueeze(-1).float()).sum(dim=1)  # [S, 5]
                tot_cnt = fwd_cnt + rev_cnt  # [S, 5]
                tot_cov = tot_cnt.sum(dim=-1).clamp_min(1.0)

                top2_vals, top2_idx = torch.topk(tot_cnt, k=2, dim=-1)
                maf = top2_vals[:, 1] / tot_cov

                # Classical raw strand-bias test (G-test / strand allele freq difference on top-2 alleles)
                a0_idx = top2_idx[:, 0:1]
                a1_idx = top2_idx[:, 1:2]
                f0 = fwd_cnt.gather(1, a0_idx).squeeze(1)
                f1 = fwd_cnt.gather(1, a1_idx).squeeze(1)
                r0 = rev_cnt.gather(1, a0_idx).squeeze(1)
                r1 = rev_cnt.gather(1, a1_idx).squeeze(1)
                f_tot = (f0 + f1).clamp_min(1.0)
                r_tot = (r0 + r1).clamp_min(1.0)
                p_f1 = f1 / f_tot
                p_r1 = r1 / r_tot
                # Minor allele must be present on both strands & not heavily strand-discordant
                both_strands_ok = (torch.minimum(p_f1, p_r1) >= 0.08) & ((p_f1 - p_r1).abs() <= 0.35)
                is_clean_var = (maf >= 0.14) & both_strands_ok

                # Single-window classical 2-cluster (diploid) EM phasing over clean variable sites
                clean_idx = is_clean_var.nonzero(as_tuple=False).squeeze(-1)
                if clean_idx.numel() >= 2:
                    sub_oh = oh[clean_idx]  # [V, C, 5]
                    sub_val = valid[clean_idx].float()  # [V, C]
                    # Initialize 2 clusters by agreement with target read (col 0)
                    tgt_oh = sub_oh[:, 0:1, :]  # [V, 1, 5]
                    agree = (sub_oh * tgt_oh).sum(dim=-1)  # [V, C]
                    agree_rate = (agree * sub_val).sum(dim=0) / sub_val.sum(dim=0).clamp_min(1.0)  # [C]
                    resp = torch.zeros((2, C), device=device, dtype=torch.float32)
                    resp[0] = torch.sigmoid(8.0 * (agree_rate - 0.65))
                    resp[0, 0] = 0.99
                    resp[1] = 1.0 - resp[0]

                    for _ in range(12):
                        # M-step: allele probabilities [2, V, 5]
                        # w_cnt[k, v, a] = sum_c resp[k, c] * sub_oh[v, c, a]
                        w_cnt = torch.einsum("kc,vca->kva", resp, sub_oh) + 0.25
                        theta = w_cnt / w_cnt.sum(dim=-1, keepdim=True)
                        log_theta = torch.log(theta.clamp_min(1e-5))
                        # E-step: log likelihood [2, C]
                        ll = torch.einsum("kva,vca->kc", log_theta, sub_oh)
                        ll = ll - ll.max(dim=0, keepdim=True).values
                        resp = torch.softmax(ll, dim=0)
                        resp[0, 0] = 0.99
                        resp[1, 0] = 0.01

                    # Target cluster is argmax for col 0 (cluster 0)
                    read_w = resp[0, 1:].clamp(0.02, 1.0)  # [n_alns]
                else:
                    read_w = torch.ones((n_alns,), device=device, dtype=torch.float32)

                # Weighted allele logits for all supported positions
                full_w = torch.cat([torch.tensor([0.5], device=device), read_w], dim=0)  # [C]
                # For strand-biased positions (not clean_var), weight clean strand slightly higher
                w_counts = torch.einsum("c,sca->sa", full_w, oh)  # [S, 5]
                logits_t = torch.log(w_counts + 0.1)

                # Informative probabilities: smooth score based on MAF and strand balance
                score_maf = 12.0 * (maf - 0.14)
                score_sb = 10.0 * (0.35 - (p_f1 - p_r1).abs())
                score_min = 15.0 * (torch.minimum(p_f1, p_r1) - 0.06)
                info_t = torch.sigmoid(torch.minimum(score_maf, torch.minimum(score_sb, score_min)))

                np.save(r_pred / f"{wid}.base_logits.npy", logits_t.cpu().numpy().astype(np.float32))
                np.save(r_pred / f"{wid}.info_probs.npy", info_t.cpu().numpy().astype(np.float32))
                np.save(r_pred / f"{wid}.read_weights.npy", read_w.cpu().numpy().astype(np.float32))

    peak_vram_mb = 0.0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)

    stats = {
        "device_used": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "peak_vram_mb": round(peak_vram_mb, 3),
        "n_reads": len(manifest),
        "n_valid_windows": n_valid_windows,
        "n_supported_total": n_supported_total,
    }
    with open(pred_dir / "gpu_stats.json", "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--feat-dir", required=True, type=Path)
    p.add_argument("--pred-dir", required=True, type=Path)
    p.add_argument("--device", default="cuda:0", type=str)
    a = p.parse_args()
    run_inference(a.feat_dir, a.pred_dir, a.device)


if __name__ == "__main__":
    main()
'''

STRONG_CONSENSUS_PATCH = '''                // Weighted + Phred-quality-weighted strand-collapsed consensus (classical baseline)
                let mut counts = [0.0f32; 5];
                let qrow = &window.quals[r * window.cols..r * window.cols + n_cols_active];
                for (c_idx, (&b, &q)) in row.iter().zip(qrow.iter()).enumerate() {
                    let tok = BASES_MAP[b as usize];
                    if tok < 10 {
                        let rw = if c_idx == 0 {
                            0.5f32
                        } else if c_idx - 1 < window.read_weights.len() {
                            window.read_weights[c_idx - 1]
                        } else {
                            1.0f32
                        };
                        let phred = (q.saturating_sub(33) as f32).clamp(2.0, 35.0);
                        let qw = 0.5 + phred / 20.0;
                        counts[BASES_UPPER_COUNTER[tok as usize]] += rw * qw;
                    }
                }
                let mut best_idx = 0usize;
                let mut best_val = counts[0];
                for i in 1..5 {
                    if counts[i] > best_val {
                        best_val = counts[i];
                        best_idx = i;
                    }
                }
                let base = BASES_UPPER[best_idx];
                if base != b'*' {
                    corrected.push(base);
                }'''


def main():
    apply_stage1_fixes()
    Path("/workspace/gpu_infer/infer.py").write_text(STRONG_INFER_PY, encoding="utf-8")

    # Patch consensus.rs non-supported branch to use read_weights + Phred quality weighting
    cons_p = Path("/workspace/engine/src/consensus.rs")
    txt = cons_p.read_text(encoding="utf-8")
    old_block = '''                // Starter unweighted strand-collapsed majority vote with target tie-break
                let mut counts = [0u32; 5];
                for &b in row {
                    let tok = BASES_MAP[b as usize];
                    if tok < 10 {
                        counts[BASES_UPPER_COUNTER[tok as usize]] += 1;
                    }
                }

                let (mut i0, mut i1) = if counts[1] > counts[0] { (1, 0) } else { (0, 1) };
                for i in 2..5 {
                    if counts[i] > counts[i0] {
                        i1 = i0;
                        i0 = i;
                    } else if counts[i] > counts[i1] {
                        i1 = i;
                    }
                }
                let mc0 = (counts[i0], BASES_UPPER[i0]);
                let mc1 = (counts[i1], BASES_UPPER[i1]);
                let tbase = BASES_UPPER[t_tok as usize];

                let base = if mc0.0 < 2 || (mc0.0 == mc1.0 && (mc0.1 == tbase || mc1.1 == tbase)) {
                    tbase
                } else {
                    mc0.1
                };

                if base != b'*' {
                    corrected.push(base);
                }'''
    assert old_block in txt, "Could not find starter consensus block"
    txt = txt.replace(old_block, STRONG_CONSENSUS_PATCH)
    cons_p.write_text(txt, encoding="utf-8")

    subprocess.run(
        ["cargo", "build", "--manifest-path", "/workspace/engine/Cargo.toml", "--release", "--offline"],
        check=True,
    )
    print("Applied Control 4: strong-competent-baseline")


if __name__ == "__main__":
    main()
