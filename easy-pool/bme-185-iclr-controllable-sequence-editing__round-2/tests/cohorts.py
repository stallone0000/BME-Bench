"""Independent reference simulator, analyzer physics, and hidden cohort generator."""

from __future__ import annotations

import datetime
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

EXPECTED_PANEL_SHA256 = (
    "e69a2926149692611d4a7fdf34e9bb521471159f236f03facaf2f2652abd962a"
)

# All 6 balanced permutations of (+1, +1, -1, -1).
BRIDGE_PERMS = np.array(
    [
        [1.0, 1.0, -1.0, -1.0],
        [1.0, -1.0, 1.0, -1.0],
        [1.0, -1.0, -1.0, 1.0],
        [-1.0, 1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0, 1.0],
        [-1.0, -1.0, 1.0, 1.0],
    ],
    dtype=np.float64,
)

# Basis for the 3-dimensional zero-sum subspace of R^4.
_BAL_BASIS = np.array(
    [
        [1.0, 0.0, 0.0],
        [-1.0, 1.0, 0.0],
        [0.0, -1.0, 1.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)


class _SinusoidalPositionalEmbedding(nn.Embedding):
    def __init__(self, num_positions: int, embedding_dim: int, padding_idx=None):
        super().__init__(num_positions, embedding_dim)
        if embedding_dim % 2 != 0:
            raise NotImplementedError(f"odd embedding_dim {embedding_dim} not supported")
        self.weight = self._init_weight(self.weight)

    @staticmethod
    def _init_weight(out: nn.Parameter) -> nn.Parameter:
        n_pos, dim = out.shape
        pos_enc = np.array(
            [[pos / np.power(10000, 2 * (j // 2) / dim) for j in range(dim)] for pos in range(n_pos)]
        )
        out.detach_()
        out.requires_grad = False
        out[:, 0 : dim // 2] = torch.FloatTensor(np.sin(pos_enc[:, 0::2]))
        out[:, dim // 2 :] = torch.FloatTensor(np.cos(pos_enc[:, 1::2]))
        return out

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        seq_len = input_ids.shape[1]
        if use_cache:
            positions = input_ids.data.new(1, 1).fill_(seq_len - 1)
        else:
            positions = torch.arange(seq_len, dtype=torch.long, device=self.weight.device)
        return super().forward(positions)


class _DateTimeEmbedding(nn.Embedding):
    def __init__(self, num_positions: int, embedding_dim: int, padding_idx=None):
        super().__init__(
            num_embeddings=num_positions,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx,
        )
        self.embed_year = _SinusoidalPositionalEmbedding(
            num_positions, embedding_dim, padding_idx=padding_idx
        )
        self.embed_month = nn.Embedding(13, embedding_dim)
        self.embed_day = nn.Embedding(32, embedding_dim)
        self.embed_time = nn.Embedding(25, embedding_dim)

    def forward(self, inp: dict[str, torch.Tensor], use_cache: bool = False) -> torch.Tensor:
        return (
            self.embed_year(inp["year"])
            + self.embed_month(inp["month"])
            + self.embed_day(inp["day"])
            + self.embed_time(inp["time"])
        )


class _TransformerEncoder(nn.Transformer):
    def __init__(self, ntoken, ninp, nhead, nhid, nlayers, nout, dropout=0.5, position="time"):
        super().__init__(
            d_model=ninp,
            nhead=nhead,
            dim_feedforward=nhid,
            num_encoder_layers=nlayers,
            num_decoder_layers=1,
            batch_first=True,
        )
        self.src_mask = None
        self.ntoken = ntoken
        self.ninp = ninp
        self.position = position
        self.pos_encoder = _DateTimeEmbedding(self.ntoken, ninp)
        self.layer_norm = nn.LayerNorm(ninp)
        self.dropout = nn.Dropout(dropout)
        self.decoder = nn.Linear(ninp, nout)

    def _generate_square_subsequent_mask(self, sz: int) -> torch.Tensor:
        return torch.log(torch.tril(torch.ones(sz, sz, dtype=self.decoder.weight.dtype)))

    def forward(self, src, src_key_padding_mask, dates=None, has_mask=True, device=None):
        if has_mask:
            if self.src_mask is None or self.src_mask.size(0) != src.shape[1]:
                self.src_mask = self._generate_square_subsequent_mask(src.shape[1]).to(device)
            else:
                self.src_mask = self.src_mask.to(device)
        else:
            self.src_mask = None

        time_emb = self.pos_encoder(dates)
        src = self.dropout(src + time_emb)
        src = self.layer_norm(src)
        if src_key_padding_mask is not None:
            src_key_padding_mask = torch.zeros_like(
                src_key_padding_mask, dtype=src.dtype
            ).masked_fill(src_key_padding_mask, -torch.inf)
        out = self.encoder(src, src_key_padding_mask=src_key_padding_mask, mask=self.src_mask)
        return self.decoder(out[:, -1, :])


class ReferenceLabModel(nn.Module):
    """Independent reference implementation of the frozen LabModel architecture."""

    def __init__(self):
        super().__init__()
        self.nfeat = self.nconcepts = 8
        self.condition_sz = 4
        self.encoder = _TransformerEncoder(32, 8, 2, 8, 1, 8)
        self.condition = self.apply_ct_proj = True
        self.concept_ones = False
        self.concept_proj = nn.Linear(self.nconcepts, self.nfeat)
        self.concept_act = nn.GELU()
        self.condition_encoder = nn.Linear(self.condition_sz, self.nconcepts)
        self.condition_decoder = nn.Linear(self.nconcepts, self.nconcepts)

    def extract_pad_mask(self, x_mask: torch.Tensor) -> torch.Tensor:
        return (x_mask.sum(-1) / x_mask.shape[-1]) == 1

    def extract_date_by_index(self, dates: dict[str, torch.Tensor], index: int):
        return {k: v[:, index].unsqueeze(-1) for k, v in dates.items()}

    def calc_time_delta(self, dates, next_date, enc):
        prev_date = self.extract_date_by_index(dates, -1)
        return enc(next_date) - enc(prev_date)

    def encode_inputs(self, x, x_mask, dates, next_date, next_condition, src_mask, device):
        c = self.encoder(x, self.extract_pad_mask(x_mask), dates, src_mask, device)
        time_diff = self.calc_time_delta(dates, next_date, self.encoder.pos_encoder)
        next_cond_emb = self.condition_decoder(time_diff).squeeze(1)
        if self.condition:
            next_cond_emb = self.condition_decoder(
                next_cond_emb + self.condition_encoder(next_condition)
            ).squeeze(1)
        return c * next_cond_emb

    def inference_edit(self, edit, x, x_mask, dates, next_date, next_condition, src_mask, device=None):
        c = self.encode_inputs(x, x_mask, dates, next_date, next_condition, src_mask, device)
        if x.dim() == 3:
            x = x.masked_fill(x_mask, float("nan"))
            x = torch.nan_to_num(torch.nanmean(x, 1), 1e-10)
        if self.apply_ct_proj:
            c = self.concept_proj(c)
        if not self.concept_ones:
            c = self.concept_act(c)
        c = torch.where(torch.isnan(edit), c, edit)
        return c * x, c


def load_reference_model(panel_path: Path) -> ReferenceLabModel:
    raw = panel_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED_PANEL_SHA256:
        raise ValueError(f"panel.npz SHA-256 mismatch: {digest} != {EXPECTED_PANEL_SHA256}")
    torch.manual_seed(0)
    net = ReferenceLabModel()
    with np.load(panel_path) as z:
        net.load_state_dict({k: torch.from_numpy(z[k]) for k in z})
    return net.double().eval().requires_grad_(False)


def ref_simulate(
    model: ReferenceLabModel,
    history: np.ndarray,
    calendar: np.ndarray,
    condition: np.ndarray,
    edits: np.ndarray,
) -> np.ndarray:
    """Authoritative reference rollout per CONTRACT.md Forward definition."""
    n_pat, n_vis, _ = edits.shape
    seq = torch.as_tensor(history, dtype=torch.float64)
    cal = torch.as_tensor(calendar, dtype=torch.int64)
    cond = torch.as_tensor(condition, dtype=torch.float64)
    ed_t = torch.as_tensor(edits, dtype=torch.float64)
    nan_edit = torch.full((n_pat, 8), float("nan"), dtype=torch.float64)
    cpu = torch.device("cpu")
    outs = []
    with torch.no_grad():
        for t in range(n_vis):
            win = seq[:, t : t + 6, :]
            x_mask = torch.isnan(win)
            x = torch.where(x_mask, torch.zeros_like(win), win)
            dates = {
                "year": cal[:, t : t + 6, 0],
                "month": cal[:, t : t + 6, 1],
                "day": cal[:, t : t + 6, 2],
                "time": cal[:, t : t + 6, 3],
            }
            next_date = {
                "year": cal[:, 6 + t : 7 + t, 0],
                "month": cal[:, 6 + t : 7 + t, 1],
                "day": cal[:, 6 + t : 7 + t, 2],
                "time": cal[:, 6 + t : 7 + t, 3],
            }
            y_un, _ = model.inference_edit(
                nan_edit, x, x_mask, dates, next_date, cond[:, t, :], True, device=cpu
            )
            y_new = y_un.clone()
            y_new[:, :3] = y_un[:, :3] * torch.exp(ed_t[:, t, :])
            seq = torch.cat([seq, y_new.unsqueeze(1)], dim=1)
            outs.append(y_new)
    return torch.stack(outs, dim=1).numpy().astype(np.float64, copy=False)


def run_analyzer(
    Y: np.ndarray,
    mix: np.ndarray,
    channel: np.ndarray,
    retain: np.ndarray,
    uptake: np.ndarray,
    elute: np.ndarray,
    exchange: np.ndarray,
    valve: np.ndarray,
) -> np.ndarray:
    """Exact paired-port chamber + surface-binding + outlet-exchange physics."""
    n_pat, n_vis, _ = Y.shape
    m_rows = mix.shape[1]
    H = np.ones((n_pat, 8), dtype=np.float64)
    W = np.full((n_pat, 8), 0.225, dtype=np.float64)
    L = np.zeros((n_pat, m_rows), dtype=np.float64)
    idx_even = np.arange(0, n_pat, 2)
    idx_odd = np.arange(1, n_pat, 2)
    rows_n = np.arange(n_pat)

    for m in range(m_rows):
        t = m // 5
        c = channel[:, m]
        if not np.array_equal(c[idx_even], c[idx_odd]):
            raise AssertionError("channel mismatch within pair")
        Y_c = Y[rows_n, :, c]
        F = np.sum(mix[:, m, :n_vis] * Y_c, axis=1)

        crossed = valve[:, t]
        F_src = F.copy()
        F_src[idx_even] = np.where(crossed, F[idx_odd], F[idx_even])
        F_src[idx_odd] = np.where(crossed, F[idx_even], F[idx_odd])

        H_old = H[rows_n, c]
        W_old = W[rows_n, c]
        ret = retain[:, m]
        V = ret * H_old + (1.0 - ret) * F_src
        cap = uptake[:, m] * (1.0 - W_old / 0.45) * V / (1.0 + V)
        rel = elute[:, m] * W_old
        W_new = W_old + cap - rel
        H_new = V - cap + rel

        ex = exchange[:, m]
        if not np.allclose(ex[idx_even], ex[idx_odd], atol=0.0, rtol=0.0):
            raise AssertionError("exchange mismatch within pair")
        H_new_p = np.empty_like(H_new)
        H_new_p[idx_even] = H_new[idx_odd]
        H_new_p[idx_odd] = H_new[idx_even]
        R = (1.0 - ex) * H_new + ex * H_new_p

        # Paired mass conservation invariant (CONTRACT.md: 1e-12 abs tol)
        lhs = (R[idx_even] + W_new[idx_even]) + (R[idx_odd] + W_new[idx_odd])
        rhs = (V[idx_even] + W_old[idx_even]) + (V[idx_odd] + W_old[idx_odd])
        if np.max(np.abs(lhs - rhs)) > 1e-12:
            raise AssertionError("chamber paired conservation violated")
        if not (np.all(R > 0.0) and np.all(H_new > 0.0) and np.all(W_new >= 0.0) and np.all(W_new <= 0.45)):
            raise AssertionError("chamber physical bounds violated")

        L[:, m] = np.log(R)
        H[rows_n, c] = H_new
        W[rows_n, c] = W_new
    return L


def _build_keep(rng: np.random.Generator, n_pat: int, n_vis: int, mode: str) -> np.ndarray:
    if mode == "random":
        return (rng.random((n_pat, n_vis, 3)) < 0.50).astype(np.float64)
    if mode == "visit_block":
        # Withhold whole visits on ~50% of visits, with per-patient variation
        v_mask = rng.random((n_pat, n_vis, 1)) < 0.50
        jitter = rng.random((n_pat, n_vis, 3)) < 0.15
        return np.where(jitter, ~v_mask, v_mask).astype(np.float64)
    if mode == "channel_block":
        # Withhold 1-2 channels for blocks of 4 visits
        keep = np.ones((n_pat, n_vis, 3), dtype=np.float64)
        for i in range(n_pat):
            for r in range(0, n_vis, 4):
                drop_cnt = 1 if rng.random() < 0.5 else 2
                drop_ch = rng.choice(3, size=drop_cnt, replace=False)
                keep[i, r : r + 4, drop_ch] = 0.0
        return keep
    if mode == "late_heavy":
        # Higher retention early, stronger withholding later
        probs = np.linspace(0.68, 0.32, n_vis)[None, :, None]
        return (rng.random((n_pat, n_vis, 3)) < probs).astype(np.float64)
    raise ValueError(f"Unknown keep mode: {mode}")


def _build_factor(
    rng: np.random.Generator,
    n_pat: int,
    n_vis: int,
    corr_sign: int,
    sig_range: tuple[float, float],
    rho_range: tuple[float, float],
) -> np.ndarray:
    factor = np.zeros((n_pat, 3 * n_vis, 3 * n_vis), dtype=np.float64)
    sig_lo, sig_hi = sig_range
    rho_lo, rho_hi = rho_range
    for i in range(n_pat):
        sgn = float(corr_sign) if corr_sign != 0 else (1.0 if rng.random() < 0.5 else -1.0)
        R_corr = np.array(
            [
                [1.0, sgn * 0.39, 0.53],
                [sgn * 0.39, 1.0, sgn * 0.23],
                [0.53, sgn * 0.23, 1.0],
            ],
            dtype=np.float64,
        )
        sig0 = rng.uniform(sig_lo, sig_hi)
        cov = np.zeros((3 * n_vis, 3 * n_vis), dtype=np.float64)
        cov[0:3, 0:3] = (sig0 ** 2) * R_corr
        for t in range(1, n_vis):
            rho = rng.uniform(rho_lo, rho_hi)
            sigt = rng.uniform(sig_lo, sig_hi)
            prev_blk = cov[3 * (t - 1) : 3 * t, : 3 * t]
            cov[3 * t : 3 * t + 3, : 3 * t] = rho * prev_blk
            cov[: 3 * t, 3 * t : 3 * t + 3] = (rho * prev_blk).T
            cov[3 * t : 3 * t + 3, 3 * t : 3 * t + 3] = (
                (rho ** 2) * cov[3 * (t - 1) : 3 * t, 3 * (t - 1) : 3 * t]
                + (1.0 - rho ** 2) * (sigt ** 2) * R_corr
            )
        factor[i] = np.linalg.cholesky(cov)
    return factor


def _sample_ref_matrix(rng: np.random.Generator) -> np.ndarray:
    while True:
        mat = rng.choice([-0.043, 0.043], size=(6, 4))
        if np.linalg.matrix_rank(mat @ _BAL_BASIS) == 3:
            return mat


def generate_study(
    model: ReferenceLabModel,
    seed: int,
    cfg: dict[str, Any],
    n_pat: int = 144,
    n_vis: int = 12,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Generate one complete independent scored study strictly per CONTRACT.md."""
    assert n_pat % 2 == 0 and n_vis == 12
    rng = np.random.default_rng(seed)
    n_pairs = n_pat // 2
    m_rows = 5 * n_vis
    k_cols = 144

    # History in [0.61, 1.62]; last draw complete.
    pat_base = rng.uniform(0.73, 1.42, size=(n_pat, 1, 8))
    history = pat_base * np.exp(rng.normal(0.0, 0.08, size=(n_pat, 6, 8)))
    history = np.clip(history, 0.615, 1.615)
    miss_prob = float(cfg.get("miss_prob", 0.15))
    miss_mask = rng.random((n_pat, 5, 8)) < miss_prob
    history[:, :5, :][miss_mask] = np.nan

    # Calendar: strictly increasing UTC, gaps 1..48h.
    calendar = np.zeros((n_pat, 6 + n_vis, 4), dtype=np.int64)
    dt_lo, dt_hi = cfg.get("dt_range", (2, 36))
    for i in range(n_pat):
        cur = datetime.datetime(
            int(rng.integers(2024, 2027)),
            int(rng.integers(1, 13)),
            int(rng.integers(1, 28)),
            int(rng.integers(0, 24)),
        )
        for k in range(6 + n_vis):
            calendar[i, k] = [cur.year, cur.month, cur.day, cur.hour]
            cur += datetime.timedelta(hours=int(rng.integers(dt_lo, dt_hi + 1)))

    # Condition: signed context features, optional per-release mean shift.
    cond_scale = float(cfg.get("cond_scale", 0.85))
    condition = rng.normal(0.0, cond_scale, size=(n_pat, n_vis, 4))
    cond_shift = cfg.get("cond_shift", [0.0, 0.0, 0.0])
    for r in range(3):
        if cond_shift[r] != 0.0:
            condition[:, 4 * r : 4 * (r + 1), :] += float(cond_shift[r])

    keep = _build_keep(rng, n_pat, n_vis, cfg.get("keep_mode", "random"))
    factor = _build_factor(
        rng,
        n_pat,
        n_vis,
        int(cfg.get("corr_sign", 0)),
        cfg.get("edit_sigma", (0.071, 0.080)),
        cfg.get("rho_range", (0.61, 0.75)),
    )

    # Channel: 5 rows/visit = {0, 1, 2, extra_012, extra_37} permuted, equal per pair.
    channel = np.zeros((n_pat, m_rows), dtype=np.int64)
    for pair in range(n_pairs):
        for t in range(n_vis):
            ch5 = np.array(
                [0, 1, 2, int(rng.integers(0, 3)), int(rng.integers(3, 8))],
                dtype=np.int64,
            )
            rng.shuffle(ch5)
            channel[2 * pair, 5 * t : 5 * t + 5] = ch5
            channel[2 * pair + 1, 5 * t : 5 * t + 5] = ch5

    # Mix: 46-78% current visit, remainder from lag 0..4 (if lag 0 -> 1.0 on current).
    mix = np.zeros((n_pat, m_rows, n_vis), dtype=np.float64)
    lag_bias = bool(cfg.get("lag_bias", False))
    for i in range(n_pat):
        for m in range(m_rows):
            t = m // 5
            max_lag = min(4, t)
            if max_lag == 0:
                lag = 0
            elif lag_bias and rng.random() < 0.60:
                lag = int(rng.integers(1, max_lag + 1))
            else:
                lag = int(rng.integers(0, max_lag + 1))
            if lag == 0:
                mix[i, m, t] = 1.0
            else:
                w = rng.uniform(0.46, 0.78)
                mix[i, m, t] = w
                mix[i, m, t - lag] = 1.0 - w

    # Analyzer kinetics and noise across 3 releases.
    retain = np.zeros((n_pat, m_rows), dtype=np.float64)
    uptake = np.zeros((n_pat, m_rows), dtype=np.float64)
    elute = np.zeros((n_pat, m_rows), dtype=np.float64)
    exchange = np.zeros((n_pat, m_rows), dtype=np.float64)
    sigma = np.zeros((n_pat, m_rows), dtype=np.float64)
    for r in range(3):
        sl = slice(20 * r, 20 * (r + 1))
        retain[:, sl] = rng.uniform(*cfg["retain"][r], size=(n_pat, 20))
        uptake[:, sl] = rng.uniform(*cfg["uptake"][r], size=(n_pat, 20))
        elute[:, sl] = rng.uniform(*cfg["elute"][r], size=(n_pat, 20))
        ex_pair = rng.uniform(*cfg["exchange"][r], size=(n_pairs, 20))
        exchange[0::2, sl] = ex_pair
        exchange[1::2, sl] = ex_pair
        sigma[:, sl] = rng.uniform(*cfg["sigma"][r], size=(n_pat, 20))

    # Bridges: 12 per release (2 banks of 6, 10 strong 0.030 + 2 weak 0.0045).
    bias = np.zeros((n_pat, m_rows, k_cols), dtype=np.float64)
    slope = np.zeros((n_pat, m_rows, k_cols), dtype=np.float64)
    for pair in range(n_pairs):
        p0, p1 = 2 * pair, 2 * pair + 1
        for r in range(3):
            m0 = 20 * r
            k0 = 48 * r
            weak_set = {int(rng.integers(0, 6)), 6 + int(rng.integers(0, 6))}
            lab37_pos = []
            for m in range(m0, m0 + 20):
                if channel[p0, m] >= 3:
                    lab37_pos.append((p0, m))
                    lab37_pos.append((p1, m))
            assert len(lab37_pos) == 8

            for bank in range(2):
                ref_idx = rng.choice(8, size=6, replace=False)
                ref_pos = [lab37_pos[int(idx)] for idx in ref_idx]
                ref_mat = _sample_ref_matrix(rng)
                for b_loc in range(6 * bank, 6 * bank + 6):
                    nom = 0.0045 if b_loc in weak_set else 0.030
                    slope_max = 1.3 * min(nom, 0.022)
                    for q in range(4):
                        k = k0 + 4 * b_loc + q
                        pos40 = rng.choice(40, size=5, replace=False)
                        for pid in pos40:
                            port = p0 if pid < 20 else p1
                            m = m0 + int(pid % 20)
                            b_sgn = 1.0 if rng.random() < 0.5 else -1.0
                            s_sgn = 1.0 if rng.random() < 0.5 else -1.0
                            bias[port, m, k] += b_sgn * rng.uniform(0.76, 1.24) * nom
                            slope[port, m, k] += s_sgn * rng.uniform(0.20, 1.00) * slope_max
                    if b_loc not in weak_set:
                        for j_ref, (port, m) in enumerate(ref_pos):
                            for q in range(4):
                                k = k0 + 4 * b_loc + q
                                bias[port, m, k] += ref_mat[j_ref, q]

            if r >= 1:
                prev_k0 = 48 * (r - 1)
                for port in (p0, p1):
                    for m in range(m0, m0 + 20):
                        kp = prev_k0 + int(rng.integers(0, 48))
                        bias[port, m, kp] += 0.009 if rng.random() < 0.5 else -0.009

    # Draw true latent edits U, trajectories Y & A, ensuring envelope [0.20, 4.00].
    U = np.zeros((n_pat, n_vis, 3), dtype=np.float64)
    for i in range(n_pat):
        while True:
            z = rng.standard_normal(3 * n_vis)
            u_i = (factor[i] @ z).reshape(n_vis, 3)
            if np.max(np.abs(u_i)) <= 0.45:
                U[i] = u_i
                break

    Y = ref_simulate(model, history, calendar, condition, U)
    A = ref_simulate(model, history, calendar, condition, keep * U)
    assert Y.min() >= 0.20 and Y.max() <= 4.00, f"Y envelope violated: {Y.min()}..{Y.max()}"
    assert A.min() >= 0.20 and A.max() <= 4.00, f"A envelope violated: {A.min()}..{A.max()}"

    valve = rng.random((n_pairs, n_vis)) < 0.5
    L = run_analyzer(Y, mix, channel, retain, uptake, elute, exchange, valve)

    S_pair = np.zeros((n_pairs, k_cols), dtype=np.float64)
    for pair in range(n_pairs):
        perm_idx = rng.integers(0, 6, size=k_cols // 4)
        S_pair[pair] = BRIDGE_PERMS[perm_idx].reshape(k_cols)
    S_full = np.repeat(S_pair, 2, axis=0)

    D = bias + L[:, :, None] * slope
    O = np.einsum("nmk,nk->nm", D, S_full)
    log_reading = L + O + rng.normal(0.0, sigma)

    batch = {
        "history": history,
        "calendar": calendar,
        "condition": condition,
        "keep": keep,
        "factor": factor,
        "mix": mix,
        "channel": channel,
        "retain": retain,
        "uptake": uptake,
        "elute": elute,
        "exchange": exchange,
        "bias": bias,
        "slope": slope,
        "sigma": sigma,
        "log_reading": log_reading,
    }
    truth = {
        "U": U,
        "Y": Y,
        "A": A,
        "S_pair": S_pair,
        "S_full": S_full,
        "valve": valve,
        "L": L,
    }
    return batch, truth


def slice_release(batch: dict[str, np.ndarray], release_idx: int) -> dict[str, np.ndarray]:
    """Extract exact prefix batch available at release_idx in {0, 1, 2}."""
    tr = 4 * (release_idx + 1)
    mr = 20 * (release_idx + 1)
    kr = 48 * (release_idx + 1)
    return {
        "history": batch["history"].copy(),
        "calendar": batch["calendar"][:, : 6 + tr, :].copy(),
        "condition": batch["condition"][:, :tr, :].copy(),
        "keep": batch["keep"][:, :tr, :].copy(),
        "factor": batch["factor"][:, : 3 * tr, : 3 * tr].copy(),
        "mix": batch["mix"][:, :mr, :tr].copy(),
        "channel": batch["channel"][:, :mr].copy(),
        "retain": batch["retain"][:, :mr].copy(),
        "uptake": batch["uptake"][:, :mr].copy(),
        "elute": batch["elute"][:, :mr].copy(),
        "exchange": batch["exchange"][:, :mr].copy(),
        "bias": batch["bias"][:, :mr, :kr].copy(),
        "slope": batch["slope"][:, :mr, :kr].copy(),
        "sigma": batch["sigma"][:, :mr].copy(),
        "log_reading": batch["log_reading"][:, :mr].copy(),
    }


def generate_probe(
    model: ReferenceLabModel,
    seed: int,
    n_pat: int,
    n_vis: int,
    k_cols: int,
    all_nan_row: bool = False,
    year_rollover: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Generate a valid single-release interface/replay probe per CONTRACT.md."""
    assert n_pat in (2, 4, 6, 8) and n_vis in (2, 3, 4)
    assert k_cols % 4 == 0 and 4 <= k_cols <= 48
    rng = np.random.default_rng(seed)
    n_pairs = n_pat // 2
    m_rows = 5 * n_vis

    pat_base = rng.uniform(0.75, 1.38, size=(n_pat, 1, 8))
    history = np.clip(pat_base * np.exp(rng.normal(0.0, 0.07, size=(n_pat, 6, 8))), 0.62, 1.60)
    history[:, :5, :][rng.random((n_pat, 5, 8)) < 0.15] = np.nan
    if all_nan_row:
        # Entire row 1 missing on patient 0 to exercise extract_pad_mask + nanmean
        history[0, 1, :] = np.nan
    # Guarantee last history draw is complete
    assert not np.isnan(history[:, 5, :]).any()

    calendar = np.zeros((n_pat, 6 + n_vis, 4), dtype=np.int64)
    for i in range(n_pat):
        if year_rollover and i == 0:
            cur = datetime.datetime(2024, 12, 25, 22)
        else:
            cur = datetime.datetime(2025, int(rng.integers(1, 12)), int(rng.integers(1, 26)), int(rng.integers(0, 24)))
        for idx in range(6 + n_vis):
            calendar[i, idx] = [cur.year, cur.month, cur.day, cur.hour]
            step_h = 48 if (year_rollover and i == 0 and idx >= 4) else int(rng.integers(2, 30))
            cur += datetime.timedelta(hours=step_h)

    condition = rng.normal(0.0, 0.85, size=(n_pat, n_vis, 4))
    keep = (rng.random((n_pat, n_vis, 3)) < 0.5).astype(np.float64)
    factor = _build_factor(rng, n_pat, n_vis, 0, (0.070, 0.080), (0.62, 0.74))

    channel = np.zeros((n_pat, m_rows), dtype=np.int64)
    for pair in range(n_pairs):
        for t in range(n_vis):
            ch5 = np.array([0, 1, 2, int(rng.integers(0, 3)), int(rng.integers(3, 8))], dtype=np.int64)
            rng.shuffle(ch5)
            channel[2 * pair, 5 * t : 5 * t + 5] = ch5
            channel[2 * pair + 1, 5 * t : 5 * t + 5] = ch5

    mix = np.zeros((n_pat, m_rows, n_vis), dtype=np.float64)
    for i in range(n_pat):
        for m in range(m_rows):
            t = m // 5
            lag = int(rng.integers(0, min(4, t) + 1))
            if lag == 0:
                mix[i, m, t] = 1.0
            else:
                w = rng.uniform(0.46, 0.78)
                mix[i, m, t] = w
                mix[i, m, t - lag] = 1.0 - w

    retain = rng.uniform(0.10, 0.28, size=(n_pat, m_rows))
    uptake = rng.uniform(0.10, 0.30, size=(n_pat, m_rows))
    elute = rng.uniform(0.15, 0.50, size=(n_pat, m_rows))
    ex_p = rng.uniform(0.08, 0.22, size=(n_pairs, m_rows))
    exchange = np.repeat(ex_p, 2, axis=0)
    sigma = rng.uniform(0.005, 0.008, size=(n_pat, m_rows))

    bias = np.zeros((n_pat, m_rows, k_cols), dtype=np.float64)
    slope = np.zeros((n_pat, m_rows, k_cols), dtype=np.float64)
    n_pos_total = 2 * m_rows
    n_hits = min(5, n_pos_total)
    for pair in range(n_pairs):
        p0, p1 = 2 * pair, 2 * pair + 1
        for k in range(k_cols):
            nom = 0.030
            smax = 1.3 * min(nom, 0.022)
            picks = rng.choice(n_pos_total, size=n_hits, replace=False)
            for pid in picks:
                port = p0 if pid < m_rows else p1
                m = int(pid % m_rows)
                bias[port, m, k] += (1.0 if rng.random() < 0.5 else -1.0) * rng.uniform(0.76, 1.24) * nom
                slope[port, m, k] += (1.0 if rng.random() < 0.5 else -1.0) * rng.uniform(0.2, 1.0) * smax

    U = np.zeros((n_pat, n_vis, 3), dtype=np.float64)
    for i in range(n_pat):
        U[i] = np.clip((factor[i] @ rng.standard_normal(3 * n_vis)).reshape(n_vis, 3), -0.35, 0.35)
    Y = ref_simulate(model, history, calendar, condition, U)
    A = ref_simulate(model, history, calendar, condition, keep * U)
    valve = rng.random((n_pairs, n_vis)) < 0.5
    L = run_analyzer(Y, mix, channel, retain, uptake, elute, exchange, valve)
    S_pair = np.zeros((n_pairs, k_cols), dtype=np.float64)
    for pair in range(n_pairs):
        S_pair[pair] = BRIDGE_PERMS[rng.integers(0, 6, size=k_cols // 4)].reshape(k_cols)
    S_full = np.repeat(S_pair, 2, axis=0)
    O = np.einsum("nmk,nk->nm", bias + L[:, :, None] * slope, S_full)
    log_reading = L + O + rng.normal(0.0, sigma)

    batch = {
        "history": history,
        "calendar": calendar,
        "condition": condition,
        "keep": keep,
        "factor": factor,
        "mix": mix,
        "channel": channel,
        "retain": retain,
        "uptake": uptake,
        "elute": elute,
        "exchange": exchange,
        "bias": bias,
        "slope": slope,
        "sigma": sigma,
        "log_reading": log_reading,
    }
    truth = {"U": U, "Y": Y, "A": A, "S_pair": S_pair, "S_full": S_full, "valve": valve, "L": L}
    return batch, truth


# Six distinct adversarial clinical/physical hidden regimes (2 studies of N=144 each).
HIDDEN_REGIMES: list[dict[str, Any]] = [
    {
        "name": "regime_0_standard_nominal",
        "expected_class": "standard",
        "seeds": [1851001, 1851002],
        "cfg": {
            "retain": [(0.10, 0.23), (0.10, 0.23), (0.10, 0.23)],
            "uptake": [(0.10, 0.24), (0.10, 0.24), (0.10, 0.24)],
            "elute": [(0.22, 0.50), (0.22, 0.50), (0.22, 0.50)],
            "exchange": [(0.08, 0.19), (0.08, 0.19), (0.08, 0.19)],
            "sigma": [(0.0048, 0.0078), (0.0048, 0.0078), (0.0048, 0.0078)],
            "miss_prob": 0.12,
            "dt_range": (2, 26),
            "corr_sign": 0,
            "keep_mode": "random",
        },
    },
    {
        "name": "regime_1_standard_abrupt_shift",
        "expected_class": "standard",
        "seeds": [1852001, 1852002],
        "cfg": {
            "retain": [(0.08, 0.17), (0.15, 0.265), (0.10, 0.22)],
            "uptake": [(0.08, 0.17), (0.25, 0.36), (0.12, 0.23)],
            "elute": [(0.42, 0.62), (0.10, 0.22), (0.44, 0.64)],
            "exchange": [(0.07, 0.15), (0.12, 0.21), (0.10, 0.20)],
            "sigma": [(0.0042, 0.0064), (0.0046, 0.0074), (0.0047, 0.0076)],
            "miss_prob": 0.24,
            "dt_range": (1, 48),
            "corr_sign": -1,
            "keep_mode": "visit_block",
        },
    },
    {
        "name": "regime_2_standard_surface_fouling",
        "expected_class": "standard",
        "seeds": [1853001, 1853002],
        "cfg": {
            "retain": [(0.13, 0.255), (0.13, 0.255), (0.13, 0.255)],
            "uptake": [(0.25, 0.39), (0.25, 0.39), (0.25, 0.39)],
            "elute": [(0.10, 0.24), (0.10, 0.24), (0.40, 0.62)],
            "exchange": [(0.10, 0.21), (0.10, 0.21), (0.10, 0.21)],
            "sigma": [(0.0046, 0.0076), (0.0046, 0.0076), (0.0046, 0.0076)],
            "miss_prob": 0.16,
            "dt_range": (3, 36),
            "corr_sign": 1,
            "rho_range": (0.68, 0.76),
            "cond_shift": [0.0, 0.45, -0.45],
            "keep_mode": "channel_block",
        },
    },
    {
        "name": "regime_3_standard_high_noise_pooling",
        "expected_class": "standard",
        "seeds": [1854001, 1854002],
        "cfg": {
            "retain": [(0.09, 0.21), (0.09, 0.21), (0.09, 0.21)],
            "uptake": [(0.12, 0.26), (0.12, 0.26), (0.12, 0.26)],
            "elute": [(0.18, 0.48), (0.18, 0.48), (0.18, 0.48)],
            "exchange": [(0.09, 0.19), (0.09, 0.19), (0.09, 0.19)],
            "sigma": [(0.0046, 0.0075), (0.0046, 0.0075), (0.0046, 0.0075)],
            "miss_prob": 0.18,
            "dt_range": (10, 48),
            "corr_sign": 0,
            "lag_bias": True,
            "keep_mode": "late_heavy",
        },
    },
    {
        "name": "regime_4_elevated_retention",
        "expected_class": "elevated_retention",
        "seeds": [1855001, 1855002],
        "cfg": {
            "retain": [(0.14, 0.26), (0.24, 0.37), (0.22, 0.36)],
            "uptake": [(0.14, 0.27), (0.20, 0.34), (0.16, 0.30)],
            "elute": [(0.18, 0.44), (0.12, 0.28), (0.16, 0.38)],
            "exchange": [(0.09, 0.19), (0.10, 0.21), (0.10, 0.205)],
            "sigma": [(0.0042, 0.0066), (0.0044, 0.0070), (0.0043, 0.0068)],
            "miss_prob": 0.16,
            "dt_range": (1, 44),
            "corr_sign": -1,
            "keep_mode": "random",
        },
    },
    {
        "name": "regime_5_high_exchange",
        "expected_class": "high_exchange",
        "seeds": [1856001, 1856002],
        "cfg": {
            "retain": [(0.09, 0.20), (0.12, 0.24), (0.10, 0.22)],
            "uptake": [(0.12, 0.25), (0.18, 0.33), (0.14, 0.29)],
            "elute": [(0.22, 0.50), (0.14, 0.36), (0.24, 0.54)],
            "exchange": [(0.14, 0.24), (0.21, 0.305), (0.19, 0.295)],
            "sigma": [(0.0042, 0.0066), (0.0044, 0.0070), (0.0043, 0.0068)],
            "miss_prob": 0.15,
            "dt_range": (2, 42),
            "corr_sign": 0,
            "keep_mode": "visit_block",
        },
    },
]
