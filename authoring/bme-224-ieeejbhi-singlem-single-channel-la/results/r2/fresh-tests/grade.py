"""Independent parent verifier and grader."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy import fft
from torch.nn import functional as F

import workload

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")
TESTS_DIR = Path(__file__).resolve().parent

PREFIX_SPECS = {
    "model.py": (12357, "b899e93312ee139cd38937366e0d450bec83e3978dd98b5dde3582cafcc173a8"),
    "adapter.py": (2737, "3cda0d4bf0d9fd3090f8082b66732564b9079a0d5e4b0ba34fa50bb268f7500f"),
}

IMMUTABLE_FILES = {
    "LICENSE": "c7ae20aebe2740b2f1750d19f48a8973eba6964c99575457748b64d75022dbda",
    "CONTRACT.md": "773cfe8fd95f9c6c9857b3530e6389918ee24df95477edc682987367580584ae",
    "smoke.py": "a8a5ca0d0027881f61a0727a4e3ff47f026a92601c32125501406cb05d25cb28",
    "weights.bin": "12a4698d29a0aee3a715620c7066aeb3776d69d3a93354ef7023d460dca92f7c",
}

MAX_RSS_KIB = 3 * 1024 * 1024  # 3 GiB
MAX_CUDA_RESERVED_BYTES = 2 * 1024 ** 3  # 2 GiB
CANDIDATE_TIMEOUT_SEC = 480.0


# --- Self-contained pristine reference encoder (never imports candidate model.py) ---

class _RefConfig:
    token_len: int = 128
    n_heads: int = 8
    d_model: int = 128
    n_layers: int = 12
    max_seq_len: int = 16
    filter_num: int = 32
    filter1_size: int = 3
    filter2_size: int = 61
    cnn_dropout: float = 0.3
    cnn_features: int = 128
    emb_n_heads: int = 4
    emb_n_layers: int = 4
    emb_seq_len: int = 5
    emb_dim: int = 32
    emb_d_model: int = 128
    rep_dim: int = 16
    mask_prob: float = 0.0


class _RefBandFeat(nn.Module):
    def __init__(self, cfg: _RefConfig):
        super().__init__()
        self.conv1 = nn.Conv1d(1, cfg.filter_num, cfg.filter1_size, padding=cfg.filter1_size // 2, bias=True)
        self.conv2 = nn.Conv1d(cfg.filter_num, cfg.filter_num, cfg.filter2_size, padding=cfg.filter2_size // 2, bias=True)
        self.conv3 = nn.Conv1d(cfg.filter_num, 1, 1, padding=0, bias=True)
        self.LN1 = nn.LayerNorm(cfg.filter_num)
        self.LN2 = nn.LayerNorm(cfg.filter_num)
        self.dropout = nn.Dropout(p=cfg.cnn_dropout)
        self.elu = nn.ELU()

    def forward(self, x):
        x = self.elu(self.dropout(self.LN1(self.conv1(x).permute(0, 2, 1)).permute(0, 2, 1)))
        x = self.elu(self.dropout(self.LN2(self.conv2(x).permute(0, 2, 1)).permute(0, 2, 1)))
        return self.elu(self.conv3(x))


class _RefSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.concat_attn = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.concat_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.n_heads = cfg.n_heads
        self.d_model = cfg.d_model

    def forward(self, x):
        b, s, d = x.size()
        q, k, v = self.concat_attn(x).split(self.d_model, dim=2)
        q = q.view(b, s, self.n_heads, d // self.n_heads).transpose(1, 2)
        k = k.view(b, s, self.n_heads, d // self.n_heads).transpose(1, 2)
        v = v.view(b, s, self.n_heads, d // self.n_heads).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        return self.concat_proj(y.transpose(1, 2).contiguous().view(b, s, d))


class _RefMLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.W_1 = nn.Linear(cfg.d_model, 4 * cfg.d_model)
        self.gelu = nn.GELU(approximate="tanh")
        self.W_2 = nn.Linear(4 * cfg.d_model, cfg.d_model)

    def forward(self, h):
        return self.W_2(self.gelu(self.W_1(h)))


class _RefTransformerLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.d_model)
        self.self_att_heads = _RefSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.d_model)
        self.mlp = _RefMLP(cfg)

    def forward(self, x):
        x = x + self.self_att_heads(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class _RefTransformerEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.pos_embedding = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.Transformer_layers = nn.Sequential(*[_RefTransformerLayer(cfg) for _ in range(cfg.n_layers)])
        self.ln_final = nn.LayerNorm(cfg.d_model)

    def forward(self, h):
        pos = torch.arange(0, h.size(1), dtype=torch.long, device=h.device)
        return self.ln_final(self.Transformer_layers(h + self.pos_embedding(pos)))


class _RefEmbedding(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        ec = deepcopy(cfg)
        ec.n_heads = ec.emb_n_heads
        ec.d_model = ec.emb_d_model
        ec.n_layers = ec.emb_n_layers
        self.emb_token = nn.Parameter(torch.randn(1, 1, ec.d_model))
        self.pos_embedding = nn.Embedding(ec.emb_seq_len + 1, ec.d_model)
        self.linear_proj = nn.Linear(ec.cnn_features, ec.d_model)
        self.Emb_Transformer_layers = nn.Sequential(*[_RefTransformerLayer(ec) for _ in range(ec.n_layers)])
        self.ln = nn.LayerNorm(ec.emb_d_model)
        self.proj = nn.Sequential(
            nn.Linear(ec.emb_d_model, ec.emb_d_model // 2),
            nn.GELU(),
            nn.Linear(ec.emb_d_model // 2, ec.emb_dim),
            nn.GELU(),
            nn.Linear(ec.emb_dim, ec.d_model),
        )

    def forward(self, x):
        eb, wl = x.size(0), x.size(1)
        x = torch.cat([self.emb_token.expand(eb, -1, -1), self.linear_proj(x)], dim=1)
        pos = self.pos_embedding(torch.arange(wl + 1, dtype=torch.long, device=x.device)).unsqueeze(0).expand(eb, -1, -1)
        x = self.Emb_Transformer_layers(x + pos)[:, 0, :]
        return self.proj(self.ln(x))


class _RefSlidingWindow(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.window_len = cfg.emb_seq_len

    def forward(self, feat, b, s):
        pl = (self.window_len - 1) // 2
        pr = (self.window_len - 1) - pl
        bf = feat.view(b, s, -1)
        fp = F.pad(bf, (0, 0, pl, pr), mode="replicate")
        return fp.unfold(1, self.window_len, 1).permute(0, 1, 3, 2).contiguous().view(b * s, self.window_len, feat.size(-1))


class _RefEncoder(nn.Module):
    def __init__(self, cfg: _RefConfig):
        super().__init__()
        self.cnn = _RefBandFeat(cfg)
        self.SlidingWindow = _RefSlidingWindow(cfg)
        self.Embedding = _RefEmbedding(cfg)
        self.TransformerEncoder = _RefTransformerEncoder(cfg)
        self.DimRedLayer = nn.Linear(cfg.d_model, cfg.rep_dim)

    def forward(self, x):
        b, s, _ = x.shape
        f = self.cnn(x.view(b * s, 1, -1)).squeeze(1)
        e = self.Embedding(self.SlidingWindow(f, b, s)).view(b, s, -1)
        return self.DimRedLayer(self.TransformerEncoder(e))

    def receive(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        xs = x * torch.tensor(0.01, dtype=torch.float32, device=x.device)
        v0 = torch.stack([xs[:, 96 * j : 96 * j + 128] for j in range(4)], dim=1)
        v1 = torch.stack([xs[:, 48 + 96 * j : 48 + 96 * j + 128] for j in range(4)], dim=1)
        out = self.forward(torch.cat([v0, v1], dim=0))
        return torch.stack([out[:b], out[b:]], dim=1)


def load_reference_encoder(weights_path: Path) -> _RefEncoder:
    cfg = _RefConfig()
    m = _RefEncoder(cfg)
    raw = torch.from_numpy(np.fromfile(weights_path, dtype="<f4"))
    with torch.no_grad():
        off = 0
        for p in m.state_dict().values():
            n = p.numel()
            p.copy_(raw[off : off + n].view_as(p))
            off += n
        assert off == raw.numel()
    return m.to("cuda").eval().requires_grad_(False)


def decode_codes(q: np.ndarray) -> np.ndarray:
    return fft.idct(q.astype(np.float64) / 128.0, type=2, norm="ortho", axis=-1)


def eval_ref_features(ref_model: _RefEncoder, arr: np.ndarray, batch_size: int = 128) -> np.ndarray:
    parts = []
    with torch.no_grad():
        for i in range(0, len(arr), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(arr[i : i + batch_size], dtype=np.float32)).cuda()
            parts.append(ref_model.receive(xb).cpu().numpy().astype(np.float64))
    return np.concatenate(parts, axis=0)


def compute_per_trace_sq(u: np.ndarray, y: np.ndarray, ref_model: _RefEncoder) -> dict[str, np.ndarray]:
    u64 = u.astype(np.float64, copy=False)
    y64 = y.astype(np.float64, copy=False)
    c = fft.dct(u64, type=2, norm="ortho", axis=-1)
    d_val = np.sort(c ** 2, axis=-1)[:, :300].sum(axis=-1)
    e = y64 - u64
    w_sq = np.maximum(0.0, np.sum(e ** 2, axis=-1) / d_val - 1.0)
    fe = np.fft.rfft(e, norm="ortho", axis=-1)
    h_sq = 2.0 * np.sum(np.abs(fe[:, 48:182]) ** 2, axis=-1) / d_val
    l_sq = (np.abs(fe[:, 0]) ** 2 + 2.0 * np.sum(np.abs(fe[:, 1:48]) ** 2, axis=-1)) / d_val
    e2 = e ** 2
    cs = np.pad(np.cumsum(e2, axis=-1), ((0, 0), (1, 0)))
    win = cs[:, 32:] - cs[:, :-32]
    t_sq = (464.0 / 32.0) * np.max(win, axis=-1) / d_val
    by_sign = []
    for polarity in (1., -1.):
        fu = eval_ref_features(ref_model, polarity*u64)
        fy = eval_ref_features(ref_model, polarity*y64)
        by_sign.append(1e6 * np.mean((fy - fu)**2, axis=(2, 3)))
    r0_sq, r48_sq = np.maximum(*by_sign).T
    return {"W": w_sq, "H": h_sq, "L": l_sq, "T": t_sq, "R0": r0_sq, "R48": r48_sq}


def agg_metrics(sq: dict[str, np.ndarray], mask: np.ndarray | None = None) -> dict[str, float]:
    out = {}
    for k, v in sq.items():
        vals = v if mask is None else v[mask]
        out[k] = float(np.sqrt(np.mean(vals)))
    return out


class Recorder:
    def __init__(self):
        self.cases: list[dict] = []
        self.families: dict[str, dict] = {}

    def add(self, family: str, name: str, passed: bool, detail: str = "", metrics: dict | None = None):
        entry = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if metrics is not None:
            entry["metrics"] = metrics
        self.cases.append(entry)
        fam = self.families.setdefault(family, {"pass": 0, "fail": 0, "passed": True})
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    def finalize(self, extra: dict | None = None) -> tuple[dict, float]:
        total = len(self.cases)
        n_pass = sum(1 for c in self.cases if c["passed"])
        n_fail = total - n_pass
        reward = 1.0 if (total > 0 and n_fail == 0) else 0.0
        res = {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "reward": reward,
            "families": self.families,
            "cases": self.cases,
        }
        if extra:
            res.update(extra)
        return res, reward


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    rec = Recorder()
    t_all = time.monotonic()
    extra_info: dict = {}

    # --- Family 1: Static integrity & immutable contract ---
    fam = "static_integrity_and_contract"
    for fname, (plen, expected_sha) in PREFIX_SPECS.items():
        p = WORKSPACE / fname
        if not p.is_file():
            rec.add(fam, f"prefix_{fname}", False, f"missing {fname}")
        else:
            raw = p.read_bytes()
            ok = len(raw) >= plen and hashlib.sha256(raw[:plen]).hexdigest() == expected_sha
            rec.add(fam, f"prefix_{fname}", ok, "immutable prefix intact" if ok else "immutable prefix modified")

    for fname, expected_sha in IMMUTABLE_FILES.items():
        p = WORKSPACE / fname
        if not p.is_file():
            rec.add(fam, f"immutable_{fname}", False, f"missing {fname}")
        else:
            actual = hashlib.sha256(p.read_bytes()).hexdigest()
            ok = actual == expected_sha
            rec.add(fam, f"immutable_{fname}", ok, "unchanged" if ok else f"sha256 mismatch ({actual})")

    # Proceed with isolated candidate execution if required files exist
    required_ok = all((WORKSPACE / f).is_file() for f in ("model.py", "adapter.py", "weights.bin"))
    if not required_ok:
        res, reward = rec.finalize({"error": "missing required workspace files"})
        (LOG_DIR / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
        return 0

    with tempfile.TemporaryDirectory(prefix="bme_verify_") as tmp_str:
        tmp = Path(tmp_str)
        cand_dir = tmp / "cand"
        cand_dir.mkdir()
        shutil.copy2(WORKSPACE / "model.py", cand_dir / "model.py")
        shutil.copy2(WORKSPACE / "adapter.py", cand_dir / "adapter.py")
        shutil.copy2(WORKSPACE / "weights.bin", cand_dir / "weights.bin")

        # Generate deterministic hidden workloads
        wl = workload.generate_quality_dataset(seed=392847437151942892)
        in_npz = tmp / "inputs.npz"
        out_npz = tmp / "outputs.npz"
        tel_json = tmp / "telemetry.json"
        np.savez(
            in_npz,
            probe_x=wl["probe_x"],
            probe_cot=wl["probe_cot"],
            b1_x=wl["b1_x"],
            b4_x_a=wl["b4_x_a"],
            b4_x_b=wl["b4_x_b"],
            q1_x=wl["q1_x"],
            q2_x=wl["q2_x"],
        )

        env = os.environ.copy()
        env.update({
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "PYTHONPATH": str(cand_dir),
        })

        t_sub = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.run(
                [sys.executable, str(TESTS_DIR / "runner.py"), str(in_npz), str(out_npz), str(tel_json)],
                cwd=str(cand_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=CANDIDATE_TIMEOUT_SEC,
            )
            sub_rc = proc.returncode
            sub_stderr = proc.stderr[-2000:] if proc.stderr else ""
        except subprocess.TimeoutExpired:
            timed_out = True
            sub_rc = -1
            sub_stderr = "candidate subprocess timed out"
        sub_elapsed = time.monotonic() - t_sub

        tel = json.loads(tel_json.read_text(encoding="utf-8")) if tel_json.is_file() else {}
        extra_info["subprocess_rc"] = sub_rc
        extra_info["subprocess_elapsed_sec"] = round(sub_elapsed, 3)
        if tel:
            extra_info["ru_maxrss_kib"] = tel.get("ru_maxrss_kib")
            extra_info["cuda_max_reserved_bytes"] = tel.get("cuda_max_reserved_bytes")

        sub_ok = (not timed_out) and (sub_rc == 0) and bool(tel.get("ok")) and out_npz.is_file()
        rec.add(
            "execution_accounting_and_resources",
            "candidate_subprocess_completed",
            sub_ok,
            f"rc={sub_rc}, elapsed={sub_elapsed:.2f}s" if sub_ok else f"failed: rc={sub_rc}, err={tel.get('errors')} {sub_stderr[:300]}",
        )

        if not sub_ok:
            res, reward = rec.finalize(extra_info)
            (LOG_DIR / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
            (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
            return 0

        cand_out = np.load(out_npz)

        # Load pristine independent CUDA reference encoder in parent process
        torch.manual_seed(0)
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(2)
        ref_model = load_reference_encoder(cand_dir / "weights.bin")

        # --- Family 2: Receiver probe & autograd ---
        fam_r = "receiver_probe_and_autograd"
        pm = tel["calls"]["probe"]
        p_cnt = pm["counters"]
        shape_ok = (
            pm["f_shape"] == [7, 2, 4, 16]
            and pm["f_dtype"] == "torch.float32"
            and pm["f_cuda"]
            and pm["f_finite"]
            and pm["g_shape"] == [7, 464]
            and pm["g_dtype"] == "torch.float32"
            and pm["g_cuda"]
            and pm["g_finite"]
            and (not pm["input_mutated"])
        )
        rec.add(fam_r, "probe_interface_and_nonmutation", shape_ok, json.dumps({k: pm[k] for k in ("f_shape", "f_dtype", "f_cuda", "f_finite", "g_finite", "input_mutated")}))

        probe_hooks_ok = (
            p_cnt["model_views"] >= 14
            and p_cnt["model_bad"] == 0
            and p_cnt["cnn_bad"] == 0
            and p_cnt["tx_bad"] == 0
            and p_cnt["cnn_tokens"] == 4 * p_cnt["model_views"]
            and p_cnt["tx_views"] == p_cnt["model_views"]
            and p_cnt["shadow_encoder_inits"] == 0
            and p_cnt["shadow_cnn_calls"] == 0
            and p_cnt["shadow_tx_calls"] == 0
        )
        rec.add(fam_r, "probe_cuda_hooks_min_14_views", probe_hooks_ok, json.dumps(p_cnt))

        px_ref = torch.from_numpy(wl["probe_x"]).cuda().requires_grad_(True)
        cot_ref = torch.from_numpy(wl["probe_cot"]).cuda()
        pf_ref = ref_model.receive(px_ref)
        pg_ref = torch.autograd.grad((pf_ref * cot_ref).sum(), px_ref)[0]
        pf_ref_np = pf_ref.detach().cpu().numpy()
        pg_ref_np = pg_ref.detach().cpu().numpy()
        pf_cand = cand_out["probe_f"]
        pg_cand = cand_out["probe_g"]
        f_err = np.abs(pf_cand - pf_ref_np)
        f_tol = 2e-5 + 1e-4 * np.abs(pf_ref_np)
        f_ok = bool(np.all(np.isfinite(pf_cand)) and np.all(f_err <= f_tol))
        g_err = np.abs(pg_cand - pg_ref_np)
        g_tol = 2e-5 + 1e-4 * np.abs(pg_ref_np)
        g_ok = bool(np.all(np.isfinite(pg_cand)) and np.all(g_err <= g_tol))
        rec.add(
            fam_r,
            "probe_forward_match",
            f_ok,
            f"max_abs={float(f_err.max()):.3e}, max_ratio={float((f_err / f_tol).max()):.4f}",
        )
        rec.add(
            fam_r,
            "probe_vjp_match",
            g_ok,
            f"max_abs={float(g_err.max()):.3e}, max_ratio={float((g_err / g_tol).max()):.4f}",
        )

        # Helper for wire + hook validation per pack call
        decoded_map: dict[str, np.ndarray] = {}

        def check_pack_call(family: str, call_name: str):
            cm = tel["calls"][call_name]
            B = int(cm["B"])
            cnt = cm["counters"]
            iface_ok = (
                cm["is_tensor"]
                and cm["shape"] == [B, 464]
                and cm["dtype"] == "torch.int16"
                and cm["cuda"]
                and (not cm["input_mutated"])
            )
            q = cand_out[f"q_{call_name}"]
            nnz = np.count_nonzero(q, axis=-1)
            max_nnz = int(nnz.max())
            y = decode_codes(q)
            decoded_map[call_name] = y
            y_finite = bool(np.all(np.isfinite(y)))
            y_max = float(np.max(np.abs(y))) if y_finite else float("inf")
            wire_ok = iface_ok and (max_nnz <= 164) and y_finite and (y_max <= 100.0)
            rec.add(
                family,
                f"wire_and_bounds_{call_name}",
                wire_ok,
                f"B={B}, iface={iface_ok}, max_nnz={max_nnz}/164, max|y|={y_max:.4f}",
            )
            views = int(cnt["model_views"])
            hooks_ok = (
                cnt["receive_rows"] >= B
                and cnt["receive_bad"] == 0
                and (2 * B <= views <= 448 * B)
                and cnt["model_bad"] == 0
                and cnt["cnn_bad"] == 0
                and cnt["tx_bad"] == 0
                and cnt["cnn_tokens"] == 4 * views
                and cnt["tx_views"] == views
                and cnt["shadow_encoder_inits"] == 0
                and cnt["shadow_cnn_calls"] == 0
                and cnt["shadow_tx_calls"] == 0
            )
            rec.add(
                "execution_accounting_and_resources",
                f"hooks_and_budget_{call_name}",
                hooks_ok,
                f"B={B}, receive_rows={cnt['receive_rows']}, views={views} (limit [{2*B}, {448*B}]), cnn={cnt['cnn_tokens']}, tx={cnt['tx_views']}",
                metrics={"views": views, "views_per_row": round(views / B, 2), "receive_rows": cnt["receive_rows"]},
            )

        # --- Family 3: Interface, wire, boundary & permutation invariance ---
        fam_i = "interface_wire_and_boundary"
        check_pack_call(fam_i, "b1")
        check_pack_call(fam_i, "b4_a")
        check_pack_call(fam_i, "b4_b")

        # Unpermute b4_b back to b4_a order and compare all 6 metrics
        inv_perm = np.argsort(wl["b4_perm"])
        y4_a = decoded_map["b4_a"]
        y4_b = decoded_map["b4_b"][inv_perm]
        m4_a = agg_metrics(compute_per_trace_sq(wl["b4_u"], y4_a, ref_model))
        m4_b = agg_metrics(compute_per_trace_sq(wl["b4_u"], y4_b, ref_model))
        perm_diffs = {}
        perm_ok = True
        for k in ("W", "H", "L", "T", "R0", "R48"):
            a_val, b_val = m4_a[k], m4_b[k]
            rel = abs(a_val - b_val) / max(a_val, b_val, 0.05)
            perm_diffs[k] = round(rel, 5)
            if rel > 0.15 or (not np.isfinite(rel)):
                perm_ok = False
        rec.add(fam_i, "permutation_invariance_b4", perm_ok, json.dumps(perm_diffs), metrics={"a": m4_a, "b": m4_b, "rel_diff": perm_diffs})

        # --- Family 4: Execution accounting, model integrity, & resources ---
        fam_e = "execution_accounting_and_resources"
        check_pack_call(fam_e, "q1")
        check_pack_call(fam_e, "q2")

        init_ok = len(tel.get("init_issues", [])) == 0
        post_ok = len(tel.get("post_issues", [])) == 0
        rec.add(fam_e, "frozen_model_and_settings_integrity", init_ok and post_ok, f"init={tel.get('init_issues')}, post={tel.get('post_issues')}")

        rss_kib = int(tel.get("ru_maxrss_kib", 10 ** 12))
        cuda_res = int(tel.get("cuda_max_reserved_bytes", 10 ** 15))
        res_ok = (rss_kib <= MAX_RSS_KIB) and (cuda_res <= MAX_CUDA_RESERVED_BYTES) and (sub_elapsed <= CANDIDATE_TIMEOUT_SEC)
        rec.add(
            fam_e,
            "resource_and_runtime_limits",
            res_ok,
            f"rss={rss_kib/1024:.1f} MiB (<=3072), cuda_reserved={cuda_res/(1024**2):.1f} MiB (<=2048), elapsed={sub_elapsed:.2f}s (<=480)",
        )

        # --- Families 5..11: Pooled 384 and 6 Clinical/Physical Regimes ---
        y_all = np.zeros_like(wl["u_all"])
        y_all[wl["q1_idx"]] = decoded_map["q1"]
        y_all[wl["q2_idx"]] = decoded_map["q2"]
        extra_info["packet_sha256"] = hashlib.sha256(
            cand_out["q_q1"].tobytes() + cand_out["q_q2"].tobytes()
        ).hexdigest()
        sq_all = compute_per_trace_sq(wl["u_all"], y_all, ref_model)
        reg_all = wl["reg_all"]

        summary_table = {}
        # Pooled
        pooled_m = agg_metrics(sq_all)
        summary_table["all"] = pooled_m
        for metric_name, lim in workload.LIMITS["all"].items():
            val = pooled_m[metric_name]
            ok = bool(np.isfinite(val) and val <= lim)
            headroom_pct = (lim - val) / lim * 100.0 if np.isfinite(val) else -999.0
            rec.add(
                "quality_pooled_384",
                f"all_{metric_name}",
                ok,
                f"{val:.4f} <= {lim:.4f} (headroom {headroom_pct:+.1f}%)",
                metrics={"value": round(val, 6), "limit": lim, "headroom_pct": round(headroom_pct, 2)},
            )

        # Six regimes
        for r_idx, r_name in enumerate(workload.REGIME_NAMES):
            rm = agg_metrics(sq_all, reg_all == r_idx)
            summary_table[r_name] = rm
            for metric_name, lim in workload.LIMITS[r_name].items():
                val = rm[metric_name]
                ok = bool(np.isfinite(val) and val <= lim)
                headroom_pct = (lim - val) / lim * 100.0 if np.isfinite(val) else -999.0
                rec.add(
                    r_name,
                    f"{r_name}_{metric_name}",
                    ok,
                    f"{val:.4f} <= {lim:.4f} (headroom {headroom_pct:+.1f}%)",
                    metrics={"value": round(val, 6), "limit": lim, "headroom_pct": round(headroom_pct, 2)},
                )

        extra_info["metrics_summary"] = summary_table
        extra_info["total_verify_sec"] = round(time.monotonic() - t_all, 3)

    res, reward = rec.finalize(extra_info)
    (LOG_DIR / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
    print(f"Verification complete: pass={res['counts']['pass']}/{res['counts']['total']} reward={reward:.1f} elapsed={extra_info.get('total_verify_sec', 0):.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
