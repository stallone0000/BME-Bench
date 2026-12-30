#!/usr/bin/env bash
set -euo pipefail
# Control 4: strong_window_diploid_fisher — Ruthless, bug-free classical solver #1:
# - Fixes ALL Rust Stage 1 & Stage 3 bugs identically to the reference!
# - Per-window independent K=2 diploid EM clustering on GPU
# - Marginal 2x2 strand-allele chi2/Fisher strand-bias filter (classic bioinformatics practice!)
# - Haplotype-weighted strand-balanced Phred consensus
/solution/solve.sh >/dev/null

cat <<'EOF' > /workspace/gpu_infer/infer.py
#!/usr/bin/env python3
"""Strong Competent Classical Baseline #1: Per-Window K=2 Diploid EM + Marginal Strand Filter."""
import argparse, json, math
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
                rows.append({"read_id": ln.strip().split("\t")[0]})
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

def compute_flank_phred(toks, phred, row_idx):
    non_gap = ((toks < 4) | ((toks >= 5) & (toks <= 8))).float()
    k = torch.tensor([1.,1.,1.,0.,1.,1.,1.], device=toks.device).view(1,1,7)
    qs = F.conv1d((phred * non_gap).t().unsqueeze(1), k, padding=3).squeeze(1).t()
    qc = F.conv1d(non_gap.t().unsqueeze(1), k, padding=3).squeeze(1).t()
    fq = torch.where(qc > 0.5, qs / qc.clamp_min(1.0), torch.full_like(qs, 12.0)).clamp(6.0, 20.0)
    st = toks[row_idx]
    return torch.where((st == 4) | (st == 9), fq[row_idx], phred[row_idx].clamp(5.0, 35.0))

def infer_window_k2_fisher(bases_np, quals_np, supp_np, n_alns, lut, device):
    ns = int(supp_np.shape[0])
    if ns == 0:
        return np.zeros((0, 5), np.float32), np.zeros((0,), np.float32), np.ones((n_alns,), np.float32)

    ac = min(n_alns + 1, bases_np.shape[1])
    bt = torch.from_numpy(bases_np[:, :ac].astype(np.int64)).to(device)
    qt = torch.from_numpy(quals_np[:, :ac].astype(np.float32)).to(device)
    toks = lut[bt]
    ph = (qt - 33.0).clamp_min(0.0)
    tng = (toks[:, 0] != 4).nonzero(as_tuple=False).squeeze(-1)
    st_idx = torch.from_numpy(supp_np.astype(np.int64)).to(device)
    ridx = tng[st_idx[:, 0]] + st_idx[:, 1]

    stoks = toks[ridx]  # [S, R]
    sph = compute_flank_phred(toks, ph, ridx)
    sv = stoks < 10
    vf = sv.float()
    X = torch.where(sv, stoks % 5, torch.full_like(stoks, -1))
    ST = torch.where(sv, (stoks >= 5).long(), torch.full_like(stoks, -1))
    pe = torch.pow(10.0, -sph / 10.0).clamp(0.002, 0.35)
    pe = torch.where(X == 4, pe.clamp_min(0.05), pe)

    oh_v = F.one_hot(X.clamp_min(0), 5).float() * vf.unsqueeze(-1)
    oh_w = oh_v * (1.0 - pe).unsqueeze(-1)

    # Classic marginal 2x2 strand-bias chi2 test (rejects columns with strong strand x allele association!)
    cnt_all = oh_v.sum(dim=1)  # [S, 5]
    top2 = torch.topk(cnt_all, 2, dim=-1).indices  # [S, 2]
    a0, a1 = top2[:, 0], top2[:, 1]
    c_p0 = ((X == a0[:, None]) & (ST == 0) & sv).float().sum(dim=1)
    c_p1 = ((X == a1[:, None]) & (ST == 0) & sv).float().sum(dim=1)
    c_m0 = ((X == a0[:, None]) & (ST == 1) & sv).float().sum(dim=1)
    c_m1 = ((X == a1[:, None]) & (ST == 1) & sv).float().sum(dim=1)
    N = (c_p0 + c_p1 + c_m0 + c_m1).clamp_min(1.0)
    num = (c_p0 * c_m1 - c_p1 * c_m0).pow(2) * N
    den = ((c_p0 + c_p1) * (c_m0 + c_m1) * (c_p0 + c_m0) * (c_p1 + c_m1)).clamp_min(1.0)
    chi2_sb = num / den
    # Standard p < 0.005 strand bias cutoff (chi2 > 7.88) OR zero minor count on one strand
    pass_sb = (chi2_sb < 7.88) & (c_p1 >= 1.0) & (c_m1 >= 1.0)
    # Require the second allele in at least 14% of the top two calls.
    min_cnt = c_p1 + c_m1
    maf = min_cnt / N
    cand_mask = pass_sb & (maf >= 0.14) & (min_cnt >= 2.0)

    R = ac
    # Per-window K=2 diploid EM clustering over cand_mask sites
    if int(cand_mask.sum().item()) >= 1 and R >= 5:
        Xc = X[cand_mask]
        oh_c = oh_w[cand_mask]
        oh_vc = oh_v[cand_mask]
        vc = vf[cand_mask]
        Sc = Xc.shape[0]
        # Pairwise read similarity on cand sites
        Fm = oh_vc.permute(0, 2, 1).reshape(Sc * 5, R)
        mat = Fm.t() @ Fm
        tot = vc.t() @ vc
        sim = torch.where(tot > 0.5, mat / tot.clamp_min(1.0), torch.full_like(mat, 0.5))
        dist = (1.0 - sim).clamp_min(0.0)
        dist.fill_diagonal_(0.0)
        support = torch.exp(-10 * dist[:, 1:]).sum(1) - 1
        m0 = int(support[1:].argmax()) + 1
        spread = dist[m0] * support / (support + 2)
        spread[m0] = -1
        m1 = int(spread[1:].argmax()) + 1
        med = [m0, m1]
        near = sim[:, med].argmax(dim=-1)
        Q = torch.full((R, 2), 0.15, device=device)
        Q.scatter_(1, near.unsqueeze(1), 0.85)
        Q[0] = 0.5

        for _ in range(12):
            Ck = torch.einsum("rk,src->skc", Q, oh_c)
            Nk = Ck.sum(dim=-1, keepdim=True)
            th = (Ck + 0.25) / (Nk + 1.25)
            log_th = torch.log((th * 0.94 + 0.012).clamp_min(0.012))
            emit = torch.einsum("src,skc->rk", oh_vc, log_th)
            prior = (Q[1:].sum(dim=0) + 1.0) / (R - 1 + 2.0)
            lp = torch.log(prior.clamp_min(1e-4)).unsqueeze(0).expand(R, 2).clone()
            lp[0] = -math.log(2.0)
            Q = F.softmax(emit + lp, dim=-1)

        # Evaluate informative score across all S sites with K=2
        c_hom = oh_w.sum(dim=1)
        ll0 = (c_hom * torch.log(((c_hom + 0.25) / (c_hom.sum(-1, keepdim=True) + 1.25)).clamp_min(1e-6))).sum(-1)
        Ck_all = torch.einsum("rk,src->skc", Q, oh_w)
        Nk_all = Ck_all.sum(dim=-1, keepdim=True)
        ll1 = (Ck_all * torch.log(((Ck_all + 0.25) / (Nk_all + 1.25)).clamp_min(1e-6))).sum(dim=(1, 2))
        b_star = Ck_all.argmax(dim=-1)
        has_split = (b_star[:, 0] != b_star[:, 1]) & (Q[1:].sum(dim=0).min() >= 2.0)
        pen = 0.9 * torch.log(vf[:, 1:].sum(dim=1).clamp_min(4.0)) + 1.5
        delta = torch.where(has_split & pass_sb, ll1 - ll0 - pen, torch.full_like(ll0, -15.0))
        pi_s = torch.sigmoid(delta / 1.5)
        w_hap = (Q * Q[0].unsqueeze(0)).sum(dim=-1)
        w_hap[0] = 1.0
    else:
        pi_s = torch.zeros(ns, device=device)
        w_hap = torch.ones(R, device=device)

    ll_m = torch.log(1.0 - pe)
    ll_x = torch.log(pe / 4.0)
    LL_base = oh_v * ll_m.unsqueeze(-1) + (vf.unsqueeze(-1) - oh_v) * ll_x.unsqueeze(-1)
    w_use = torch.where((pi_s >= 0.5).unsqueeze(1), w_hap.unsqueeze(0).expand(ns, R), torch.ones((ns, R), device=device)) * vf
    ll0_st = (LL_base * ((ST == 0).float() * w_use).unsqueeze(-1)).sum(dim=1)
    ll1_st = (LL_base * ((ST == 1).float() * w_use).unsqueeze(-1)).sum(dim=1)
    w0_st = ((ST == 0).float() * w_use).sum(dim=1)
    w1_st = ((ST == 1).float() * w_use).sum(dim=1)
    both = (w0_st >= 2.0) & (w1_st >= 2.0)
    s0 = torch.where(both, w0_st.clamp_max(14.0) / w0_st.clamp_min(1e-6), torch.ones_like(w0_st))
    s1 = torch.where(both, w1_st.clamp_max(14.0) / w1_st.clamp_min(1e-6), torch.ones_like(w1_st))
    logits = ll0_st * s0.unsqueeze(-1) + ll1_st * s1.unsqueeze(-1)

    rw = w_hap[1:n_alns+1].cpu().numpy().astype(np.float32)
    return logits.cpu().numpy().astype(np.float32), pi_s.cpu().numpy().astype(np.float32), rw

def run_inference(feat_dir: Path, pred_dir: Path, device_str: str = "cuda:0") -> dict:
    device = torch.device(device_str)
    if device.type == "cuda":
        torch.cuda.set_device(device); _ = torch.empty(1, device=device); torch.cuda.reset_peak_memory_stats(device)
    lut = torch.from_numpy(BASE_LUT).to(device)
    man = load_manifest(feat_dir)
    (pred_dir / "reads").mkdir(parents=True, exist_ok=True)
    n_win, n_supp = 0, 0
    with torch.no_grad():
        for rec in man:
            rid = rec["read_id"]
            rf, rp = feat_dir / "reads" / rid, pred_dir / "reads" / rid
            rp.mkdir(parents=True, exist_ok=True)
            for w in load_windows_tsv(rf):
                wid, na = w["wid"], w["n_alns"]
                if na < 2: continue
                n_win += 1
                bnp = np.load(rf / f"{wid}.bases.npy")
                qnp = np.load(rf / f"{wid}.quals.npy")
                snp = np.load(rf / f"{wid}.supported.npy")
                n_supp += int(snp.shape[0])
                bl, ip, rw = infer_window_k2_fisher(bnp, qnp, snp, na, lut, device)
                np.save(rp / f"{wid}.base_logits.npy", bl)
                np.save(rp / f"{wid}.info_probs.npy", ip)
                np.save(rp / f"{wid}.read_weights.npy", rw)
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
