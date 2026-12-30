#!/usr/bin/env python3
"""Control 5: Stronger Competent Classical Baseline — Global Multi-K (K=1..4)
Read-Level EM Phasing + Global Strand-Aware Filtering + Strand-Aware Stage 3 Consensus.

Specifically tests whether a very capable classical solver that:
  - Fixes Stage 1 Rust engine completely (passes all F1/F2 probes)
  - Pools supported sites globally across all windows of a target read to overcome
    sparse interior windows and target SNP error
  - Fits multi-K (K in {1, 2, 3, 4}) EM with BIC model selection on CUDA
  - Uses global strand-consistency filtering + strand-balanced Stage 3 consensus
still FAILS 0.0 because it lacks:
  1. Per-window HMM chimeric switching (fails on R09/R11/R12 late-breakpoint chimeras)
  2. Cluster-conditioned strand-bias modeling (fails on R06/R12 coupled haplotype-strand skew)
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from apply_stage1_fix import apply_stage1_fixes

GLOBAL_MULTIK_INFER_PY = r'''#!/usr/bin/env python3
"""Strong classical baseline: Global read-level Multi-K EM (K=1..4) + global strand filter."""
import argparse
import json
import math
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


def fit_global_multik(oh_all: torch.Tensor, val_all: torch.Tensor, device: torch.device):
    """Fit global read-level EM for K in {1, 2, 3, 4} over [V, N_reads, 5] tensor (col 0 = target)."""
    V, N, _ = oh_all.shape
    if V < 2 or N < 3:
        return torch.ones(N, device=device, dtype=torch.float32)

    best_bic = float("inf")
    best_target_w = torch.ones(N, device=device, dtype=torch.float32)

    # Precompute pairwise Hamming similarity among reads for deterministic medoid seeding
    # flat: [N, V*5]
    flat = oh_all.permute(1, 0, 2).reshape(N, V * 5)
    vmat = val_all.transpose(0, 1)  # [N, V]
    shared = (vmat @ vmat.T).clamp_min(1.0)
    agree = flat @ flat.T
    sim = agree / shared  # [N, N]
    cov_frac = vmat.sum(dim=1) / max(1, V)

    for K in (1, 2, 3, 4):
        if K > max(1, N // 3):
            continue
        if K == 1:
            cnt = oh_all.sum(dim=1) + 0.25  # [V, 5]
            theta = cnt / cnt.sum(dim=-1, keepdim=True)
            ll = float((torch.log(theta.clamp_min(1e-5)).unsqueeze(1) * oh_all).sum().item())
            n_params = V * 4
            bic = -2.0 * ll + n_params * math.log(max(2, N))
            if bic < best_bic:
                best_bic = bic
                best_target_w = torch.ones(N, device=device, dtype=torch.float32)
            continue

        # Density-weighted deterministic medoid init
        nbr_cnt = (sim >= 0.84).float().sum(dim=1)
        score0 = nbr_cnt * cov_frac
        medoids = [int(torch.argmax(score0).item())]
        for _ in range(1, K):
            min_dist = torch.ones(N, device=device)
            for m in medoids:
                min_dist = torch.minimum(min_dist, 1.0 - sim[:, m])
            cand_score = min_dist * (nbr_cnt >= 2.0).float() * cov_frac
            if cand_score.max().item() <= 1e-6:
                cand_score = min_dist * cov_frac
            medoids.append(int(torch.argmax(cand_score).item()))

        # Init theta from medoids + smooth prior
        theta = torch.full((K, V, 5), 0.04, device=device, dtype=torch.float32)
        for k_i, m in enumerate(medoids):
            theta[k_i] = 0.84 * oh_all[:, m, :] + 0.04
            # where medoid missing, uniform
            miss = (val_all[:, m] < 0.5).unsqueeze(-1)
            theta[k_i] = torch.where(miss, torch.full_like(theta[k_i], 0.2), theta[k_i])
        theta = theta / theta.sum(dim=-1, keepdim=True)
        pi = torch.full((K,), 1.0 / K, device=device, dtype=torch.float32)

        resp = torch.full((K, N), 1.0 / K, device=device, dtype=torch.float32)
        ll_total = -1e18
        for _ in range(20):
            log_theta = torch.log(theta.clamp_min(1e-5))  # [K, V, 5]
            ll_kn = torch.einsum("kva,vna->kn", log_theta, oh_all) + torch.log(pi.clamp_min(1e-5)).unsqueeze(1)
            lse = torch.logsumexp(ll_kn, dim=0)
            ll_total = float(lse.sum().item())
            resp = torch.softmax(ll_kn - lse.unsqueeze(0), dim=0)
            occ = resp.sum(dim=1)  # [K]
            pi = (occ + 0.5) / (N + 0.5 * K)
            w_cnt = torch.einsum("kn,vna->kva", resp, oh_all) + 0.25
            theta = w_cnt / w_cnt.sum(dim=-1, keepdim=True)

        occ = resp.sum(dim=1)
        if occ.min().item() < 2.2:
            continue
        n_params = K * V * 4 + (K - 1)
        bic = -2.0 * ll_total + n_params * math.log(max(2, N))
        if bic < best_bic:
            best_bic = bic
            tgt_k = int(torch.argmax(resp[:, 0]).item())
            best_target_w = resp[tgt_k].clamp(0.01, 1.0)

    return best_target_w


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

            wins = load_windows_tsv(r_feat)
            valid_wins = [w for w in wins if w["n_alns"] >= 2]
            n_valid_windows += len(valid_wins)

            # Collect all windows and build global read ID table (0 = target)
            qid_to_gidx = {rid: 0}
            win_data = []
            for w in valid_wins:
                wid = w["wid"]
                n_alns = w["n_alns"]
                bases_np = np.load(r_feat / f"{wid}.bases.npy")
                supp_np = np.load(r_feat / f"{wid}.supported.npy")
                qids = (r_feat / f"{wid}.qids.txt").read_text(encoding="utf-8").strip().splitlines()
                for q in qids:
                    if q not in qid_to_gidx:
                        qid_to_gidx[q] = len(qid_to_gidx)
                n_supp = int(supp_np.shape[0])
                n_supported_total += n_supp

                active_cols = min(n_alns + 1, bases_np.shape[1])
                bases_t = torch.from_numpy(bases_np[:, :active_cols].astype(np.int64)).to(device)
                toks = lut_t[bases_t]
                tgt_non_gap = (toks[:, 0] != 4).nonzero(as_tuple=False).squeeze(-1)

                if n_supp > 0:
                    supp_t = torch.from_numpy(supp_np.astype(np.int64)).to(device)
                    row_idx = tgt_non_gap[supp_t[:, 0]] + supp_t[:, 1]
                    stoks = toks[row_idx]
                    valid = stoks < 10
                    is_fwd = stoks < 5
                    is_rev = (stoks >= 5) & (stoks < 10)
                    cls = torch.where(valid, stoks % 5, torch.full_like(stoks, 5))
                    oh = torch.nn.functional.one_hot(cls, num_classes=6)[..., :5].float()
                    # Global raw strand balance check for clean sites
                    fwd_c = (oh * is_fwd.unsqueeze(-1).float()).sum(dim=1)
                    rev_c = (oh * is_rev.unsqueeze(-1).float()).sum(dim=1)
                    tot_c = fwd_c + rev_c
                    top2_v, top2_i = torch.topk(tot_c, k=2, dim=-1)
                    maf = top2_v[:, 1] / tot_c.sum(dim=-1).clamp_min(1.0)
                    a0, a1 = top2_i[:, 0:1], top2_i[:, 1:2]
                    f0, f1 = fwd_c.gather(1, a0).squeeze(1), fwd_c.gather(1, a1).squeeze(1)
                    r0, r1 = rev_c.gather(1, a0).squeeze(1), rev_c.gather(1, a1).squeeze(1)
                    pf1 = f1 / (f0 + f1).clamp_min(1.0)
                    pr1 = r1 / (r0 + r1).clamp_min(1.0)
                    clean_mask = (maf >= 0.12) & (torch.minimum(pf1, pr1) >= 0.06) & ((pf1 - pr1).abs() <= 0.35)
                else:
                    stoks = None
                    oh = None
                    valid = None
                    is_fwd = None
                    is_rev = None
                    clean_mask = None
                    maf = None
                    pf1 = None
                    pr1 = None

                win_data.append((w, qids, oh, valid, is_fwd, is_rev, clean_mask, maf, pf1, pr1))

            # Build global [V_tot, N_global, 5] tensor over clean variable sites across ALL windows
            N_glob = len(qid_to_gidx)
            glob_oh_chunks = []
            glob_val_chunks = []
            for w, qids, oh, valid, _if, _ir, clean_mask, _m, _pf, _pr in win_data:
                if oh is None:
                    continue
                cidx = clean_mask.nonzero(as_tuple=False).squeeze(-1)
                if cidx.numel() == 0:
                    continue
                gcols = torch.tensor([0] + [qid_to_gidx[q] for q in qids], device=device, dtype=torch.long)
                sub_oh = torch.zeros((cidx.numel(), N_glob, 5), device=device, dtype=torch.float32)
                sub_val = torch.zeros((cidx.numel(), N_glob), device=device, dtype=torch.float32)
                sub_oh[:, gcols, :] = oh[cidx]
                sub_val[:, gcols] = valid[cidx].float()
                glob_oh_chunks.append(sub_oh)
                glob_val_chunks.append(sub_val)

            if glob_oh_chunks:
                oh_all = torch.cat(glob_oh_chunks, dim=0)
                val_all = torch.cat(glob_val_chunks, dim=0)
                glob_w = fit_global_multik(oh_all, val_all, device)
            else:
                glob_w = torch.ones(N_glob, device=device, dtype=torch.float32)

            # Emit per-window predictions using global read weights + strand-balanced voting
            for w, qids, oh, valid, is_fwd, is_rev, clean_mask, maf, pf1, pr1 in win_data:
                wid = w["wid"]
                n_alns = w["n_alns"]
                gcols_q = torch.tensor([qid_to_gidx[q] for q in qids], device=device, dtype=torch.long)
                read_w = glob_w[gcols_q].clamp(0.01, 1.0)  # [n_alns]

                if oh is None:
                    np.save(r_pred / f"{wid}.base_logits.npy", np.zeros((0, 5), dtype=np.float32))
                    np.save(r_pred / f"{wid}.info_probs.npy", np.zeros((0,), dtype=np.float32))
                    np.save(r_pred / f"{wid}.read_weights.npy", read_w.cpu().numpy().astype(np.float32))
                    continue

                full_w = torch.cat([torch.tensor([0.3], device=device), read_w], dim=0)  # [C]
                # Strand-balanced weighted allele frequencies (average of fwd & rev normalized probs)
                fw = full_w.unsqueeze(0) * is_fwd.float()  # [S, C]
                rw = full_w.unsqueeze(0) * is_rev.float()  # [S, C]
                f_cnt = torch.einsum("sc,sca->sa", fw, oh)
                r_cnt = torch.einsum("sc,sca->sa", rw, oh)
                f_tot = f_cnt.sum(dim=-1, keepdim=True)
                r_tot = r_cnt.sum(dim=-1, keepdim=True)
                p_f = f_cnt / f_tot.clamp_min(1e-6)
                p_r = r_cnt / r_tot.clamp_min(1e-6)
                has_both = (f_tot > 0.5) & (r_tot > 0.5)
                # Geometric-mean / balanced strand probability penalizes 1-strand systematic errors
                p_bal = torch.where(has_both, 0.5 * (p_f + p_r) * torch.sqrt((p_f + 0.05) * (p_r + 0.05)), (f_cnt + r_cnt) / (f_tot + r_tot).clamp_min(1e-6))
                logits_t = torch.log(p_bal.clamp_min(1e-6))

                score_maf = 14.0 * (maf - 0.13)
                score_sb = 12.0 * (0.35 - (pf1 - pr1).abs())
                score_min = 16.0 * (torch.minimum(pf1, pr1) - 0.05)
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

STRAND_CONSENSUS_PATCH = '''                // Read-weighted + strand-balanced Stage 3 consensus (strong classical baseline)
                let mut f_cnt = [0.0f32; 5];
                let mut r_cnt = [0.0f32; 5];
                let qrow = &window.quals[r * window.cols..r * window.cols + n_cols_active];
                for (c_idx, (&b, &q)) in row.iter().zip(qrow.iter()).enumerate() {
                    let tok = BASES_MAP[b as usize];
                    if tok < 10 {
                        let rw = if c_idx == 0 {
                            0.3f32
                        } else if c_idx - 1 < window.read_weights.len() {
                            window.read_weights[c_idx - 1]
                        } else {
                            1.0f32
                        };
                        let phred = (q.saturating_sub(33) as f32).clamp(2.0, 35.0);
                        let qw = 0.5 + phred / 20.0;
                        let w = rw * qw;
                        if tok < 5 {
                            f_cnt[tok as usize] += w;
                        } else {
                            r_cnt[(tok - 5) as usize] += w;
                        }
                    }
                }
                let f_tot: f32 = f_cnt.iter().sum();
                let r_tot: f32 = r_cnt.iter().sum();
                let mut scores = [0.0f32; 5];
                for i in 0..5 {
                    if f_tot > 0.5 && r_tot > 0.5 {
                        scores[i] = 0.5 * (f_cnt[i] / f_tot + r_cnt[i] / r_tot);
                    } else {
                        scores[i] = f_cnt[i] + r_cnt[i];
                    }
                }
                let mut best_idx = 0usize;
                let mut best_val = scores[0];
                for i in 1..5 {
                    if scores[i] > best_val {
                        best_val = scores[i];
                        best_idx = i;
                    }
                }
                let base = BASES_UPPER[best_idx];
                if base != b'*' {
                    corrected.push(base);
                }'''


def main():
    apply_stage1_fixes()
    Path("/workspace/gpu_infer/infer.py").write_text(GLOBAL_MULTIK_INFER_PY, encoding="utf-8")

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
    txt = txt.replace(old_block, STRAND_CONSENSUS_PATCH)
    cons_p.write_text(txt, encoding="utf-8")

    subprocess.run(
        ["cargo", "build", "--manifest-path", "/workspace/engine/Cargo.toml", "--release", "--offline"],
        check=True,
    )
    print("Applied Control 5: global-multik-strand-aware")


if __name__ == "__main__":
    main()
