"""Independent hidden cohort generator and pristine reference simulator.

Strictly implements the forward model, fluid observation law, calibration bridge
law, study instrument distributions, and small interface probes from CONTRACT.md.
"""

import datetime
import hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn


PANEL_SHA256 = "e69a2926149692611d4a7fdf34e9bb521471159f236f03facaf2f2652abd962a"
MODEL_PREFIX_SHA256 = "0489158364c6de2110db5dd9eecbfa42dbcf9356d317803fc7ffed94b27bf66d"
MODEL_SUFFIX_SHA256 = "1a4e6d661ad3525d871ee908709b45cd0befc446d0b7616cd5fcc8afe1376e6b"

BRIDGE_STATES = np.array(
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

POOLED_LIMITS = {
    "diff": 0.02770,
    "direct": 0.01860,
    "indirect": 0.00150,
    "contrast": 0.00860,
    "calib": 0.00408,
}

STANDARD_LIMITS = {
    "diff": 0.02790,
    "direct": 0.01875,
    "indirect": 0.00153,
    "contrast": 0.00880,
    "calib": 0.00418,
}

HIGH_CARRYOVER_LIMITS = {
    "diff": 0.02955,
    "direct": 0.01990,
    "indirect": 0.00164,
    "contrast": 0.00922,
    "calib": 0.00418,
}

LOW_KEEP_CONTRAST_LIMIT = 0.00932


class _RefSinusoidalPositionalEmbedding(nn.Embedding):
    def __init__(self, num_positions, embedding_dim, padding_idx=None):
        super().__init__(num_positions, embedding_dim)
        self.weight = self._init_weight(self.weight)

    @staticmethod
    def _init_weight(out: nn.Parameter):
        n_pos, dim = out.shape
        position_enc = np.array(
            [[pos / np.power(10000, 2 * (j // 2) / dim) for j in range(dim)] for pos in range(n_pos)]
        )
        out.detach_()
        out.requires_grad = False
        out[:, 0 : dim // 2] = torch.FloatTensor(np.sin(position_enc[:, 0::2]))
        out[:, dim // 2 :] = torch.FloatTensor(np.cos(position_enc[:, 1::2]))
        return out

    @torch.no_grad()
    def forward(self, input_ids, use_cache=False):
        seq_len = input_ids.shape[1]
        if use_cache:
            positions = input_ids.data.new(1, 1).fill_(seq_len - 1)
        else:
            positions = torch.arange(seq_len, dtype=torch.long, device=self.weight.device)
        return super().forward(positions)


class _RefDateTimeEmbedding(nn.Embedding):
    def __init__(self, num_positions, embedding_dim, padding_idx=None):
        super().__init__(num_embeddings=num_positions, embedding_dim=embedding_dim, padding_idx=padding_idx)
        self.embed_year = _RefSinusoidalPositionalEmbedding(num_positions, embedding_dim, padding_idx=padding_idx)
        self.embed_month = nn.Embedding(13, embedding_dim)
        self.embed_day = nn.Embedding(32, embedding_dim)
        self.embed_time = nn.Embedding(25, embedding_dim)

    def forward(self, inp, use_cache=False):
        return (
            self.embed_year(inp["year"])
            + self.embed_month(inp["month"])
            + self.embed_day(inp["day"])
            + self.embed_time(inp["time"])
        )


class _RefTransformerEncoder(nn.Transformer):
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
        self.pos_encoder = _RefDateTimeEmbedding(self.ntoken, ninp)
        self.layer_norm = nn.LayerNorm(ninp)
        self.dropout = nn.Dropout(dropout)
        self.decoder = nn.Linear(ninp, nout)

    def _generate_square_subsequent_mask(self, sz):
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
            src_key_padding_mask = torch.zeros_like(src_key_padding_mask, dtype=src.dtype).masked_fill(
                src_key_padding_mask, -torch.inf
            )
        output = self.encoder(src, src_key_padding_mask=src_key_padding_mask, mask=self.src_mask)
        return self.decoder(output[:, -1, :])


class RefLabModel(nn.Module):
    """Independent pristine reference copy of LabModel isolated from /workspace/model.py."""

    def __init__(self):
        super().__init__()
        self.nfeat = self.nconcepts = 8
        self.condition_sz = 4
        self.encoder = _RefTransformerEncoder(32, 8, 2, 8, 1, 8)
        self.condition = self.apply_ct_proj = True
        self.concept_ones = False
        self.concept_proj = nn.Linear(self.nconcepts, self.nfeat)
        self.concept_act = nn.GELU()
        self.condition_encoder = nn.Linear(self.condition_sz, self.nconcepts)
        self.condition_decoder = nn.Linear(self.nconcepts, self.nconcepts)

    def extract_pad_mask(self, x_mask):
        return (x_mask.sum(-1) / x_mask.shape[-1]) == 1

    def extract_date_by_index(self, dates, index):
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


def load_ref_model(panel_path: Path) -> RefLabModel:
    torch.manual_seed(0)
    net = RefLabModel()
    with np.load(panel_path) as z:
        net.load_state_dict({k: torch.from_numpy(z[k]) for k in z})
    return net.double().eval().requires_grad_(False)


def ref_simulate(ref_net: RefLabModel, history: np.ndarray, calendar: np.ndarray, condition: np.ndarray, edits: np.ndarray) -> np.ndarray:
    """Exact Contract forward trajectory Y(edits) on CPU float64."""
    N, T, _ = edits.shape
    seq = history.astype(np.float64, copy=True)
    out = np.empty((N, T, 8), dtype=np.float64)
    ed_nan = torch.full((N, 8), float("nan"), dtype=torch.float64)
    with torch.no_grad():
        for t in range(T):
            win = seq[:, t : t + 6, :]
            xm = np.isnan(win)
            x = np.where(xm, 0.0, win)
            dates = {
                "year": torch.from_numpy(np.ascontiguousarray(calendar[:, t : t + 6, 0], dtype=np.int64)),
                "month": torch.from_numpy(np.ascontiguousarray(calendar[:, t : t + 6, 1], dtype=np.int64)),
                "day": torch.from_numpy(np.ascontiguousarray(calendar[:, t : t + 6, 2], dtype=np.int64)),
                "time": torch.from_numpy(np.ascontiguousarray(calendar[:, t : t + 6, 3], dtype=np.int64)),
            }
            next_date = {
                "year": torch.from_numpy(np.ascontiguousarray(calendar[:, 6 + t : 7 + t, 0], dtype=np.int64)),
                "month": torch.from_numpy(np.ascontiguousarray(calendar[:, 6 + t : 7 + t, 1], dtype=np.int64)),
                "day": torch.from_numpy(np.ascontiguousarray(calendar[:, 6 + t : 7 + t, 2], dtype=np.int64)),
                "time": torch.from_numpy(np.ascontiguousarray(calendar[:, 6 + t : 7 + t, 3], dtype=np.int64)),
            }
            nc = torch.from_numpy(np.ascontiguousarray(condition[:, t, :], dtype=np.float64))
            y_un, _ = ref_net.inference_edit(
                ed_nan,
                torch.from_numpy(np.ascontiguousarray(x, dtype=np.float64)),
                torch.from_numpy(np.ascontiguousarray(xm, dtype=np.bool_)),
                dates,
                next_date,
                nc,
                True,
                device="cpu",
            )
            yt = y_un.numpy().copy()
            yt[:, :3] *= np.exp(edits[:, t, :])
            out[:, t, :] = yt
            seq = np.concatenate([seq, yt[:, None, :]], axis=1)
    return out


def ref_fluid_forward(Y: np.ndarray, mix: np.ndarray, channel: np.ndarray, retain: np.ndarray, exchange: np.ndarray) -> np.ndarray:
    """Exact Contract fluid mechanics law -> L (N, M)."""
    N, M = channel.shape
    H = np.ones((N, 8), dtype=np.float64)
    L = np.empty((N, M), dtype=np.float64)
    rows = np.arange(N)
    even = np.arange(0, N, 2)
    odd = np.arange(1, N, 2)
    for m in range(M):
        c = channel[:, m]
        Y_c = Y[rows, :, c]
        F = np.sum(mix[:, m, :] * Y_c, axis=1)
        H_old = H[rows, c]
        r = retain[:, m]
        H_new = r * H_old + (1.0 - r) * F
        ex = exchange[:, m]
        H_pair = np.empty_like(H_new)
        H_pair[even] = H_new[odd]
        H_pair[odd] = H_new[even]
        R = (1.0 - ex) * H_new + ex * H_pair
        L[:, m] = np.log(R)
        H[rows, c] = H_new
    return L


def slice_release_batch(batch: dict, T_r: int) -> dict:
    """Return a clean independent copy of the release prefix for T_r visits."""
    M_r = 5 * T_r
    K_r = 12 * T_r
    return {
        "history": batch["history"].copy(),
        "calendar": batch["calendar"][:, : 6 + T_r, :].copy(),
        "condition": batch["condition"][:, :T_r, :].copy(),
        "keep": batch["keep"][:, :T_r, :].copy(),
        "factor": batch["factor"][:, : 3 * T_r, : 3 * T_r].copy(),
        "mix": batch["mix"][:, :M_r, :T_r].copy(),
        "channel": batch["channel"][:, :M_r].copy(),
        "retain": batch["retain"][:, :M_r].copy(),
        "exchange": batch["exchange"][:, :M_r].copy(),
        "bias": batch["bias"][:, :M_r, :K_r].copy(),
        "slope": batch["slope"][:, :M_r, :K_r].copy(),
        "sigma": batch["sigma"][:, :M_r].copy(),
        "log_reading": batch["log_reading"][:, :M_r].copy(),
    }


def _make_edit_factor(T: int, sigma0: float, sigma_in: float, rho: float, sign1: float) -> np.ndarray:
    R = np.array(
        [
            [1.0, sign1 * 0.39, 0.53],
            [sign1 * 0.39, 1.0, sign1 * 0.23],
            [0.53, sign1 * 0.23, 1.0],
        ],
        dtype=np.float64,
    )
    v = np.empty(T, dtype=np.float64)
    v[0] = sigma0 * sigma0
    for t in range(1, T):
        v[t] = (rho * rho) * v[t - 1] + (sigma_in * sigma_in) * (1.0 - rho * rho)
    Cov = np.empty((3 * T, 3 * T), dtype=np.float64)
    for t1 in range(T):
        for t2 in range(T):
            c = v[min(t1, t2)] * (rho ** abs(t1 - t2))
            Cov[3 * t1 : 3 * (t1 + 1), 3 * t2 : 3 * (t2 + 1)] = c * R
    return np.linalg.cholesky(Cov)


COHORT_SPECS = [
    # Family: cohort_nominal_and_temporal (Standard)
    {
        "id": "cohort_00_std_nominal_ward",
        "family": "cohort_nominal_and_temporal",
        "seed": 810401,
        "retain_range": (0.08, 0.25),
        "exchange_range": (0.07, 0.19),
        "sigma_mode": "uniform",
        "sigma_range": (0.0048, 0.0082),
        "gap_mode": "standard",
        "missing_prob": 0.10,
        "full_row_nan_prob": 0.0,
        "hist_mode": "standard",
        "cond_scale": 0.70,
        "keep_mode": "normal",
        "rho_range": (0.62, 0.74),
        "sigma_u_range": (0.070, 0.080),
        "sign1_prob_neg": 0.50,
        "pool_mode": "balanced",
        "slope_mode": "standard",
        "weak_bank_mode": "split_5_5",
    },
    {
        "id": "cohort_01_std_extreme_clock_gaps",
        "family": "cohort_nominal_and_temporal",
        "seed": 810402,
        "retain_range": (0.10, 0.28),
        "exchange_range": (0.08, 0.21),
        "sigma_mode": "uniform",
        "sigma_range": (0.0047, 0.0080),
        "gap_mode": "extreme_48h_rollover",
        "missing_prob": 0.14,
        "full_row_nan_prob": 0.0,
        "hist_mode": "standard",
        "cond_scale": 0.85,
        "keep_mode": "normal",
        "rho_range": (0.60, 0.75),
        "sigma_u_range": (0.071, 0.081),
        "sign1_prob_neg": 0.40,
        "pool_mode": "balanced",
        "slope_mode": "standard",
        "weak_bank_mode": "split_5_5",
    },
    # Family: cohort_missingness_and_heteroscedastic (Standard)
    {
        "id": "cohort_02_std_heavy_missing_history",
        "family": "cohort_missingness_and_heteroscedastic",
        "seed": 810403,
        "retain_range": (0.09, 0.27),
        "exchange_range": (0.07, 0.20),
        "sigma_mode": "uniform",
        "sigma_range": (0.0046, 0.0078),
        "gap_mode": "standard",
        "missing_prob": 0.42,
        "full_row_nan_prob": 0.18,
        "hist_mode": "wide_envelope",
        "cond_scale": 0.95,
        "keep_mode": "normal",
        "rho_range": (0.62, 0.75),
        "sigma_u_range": (0.070, 0.080),
        "sign1_prob_neg": 0.55,
        "pool_mode": "balanced",
        "slope_mode": "standard",
        "weak_bank_mode": "split_5_5",
    },
    {
        "id": "cohort_03_std_heteroscedastic_asym_banks",
        "family": "cohort_missingness_and_heteroscedastic",
        "seed": 810404,
        "retain_range": (0.08, 0.26),
        "exchange_range": (0.07, 0.21),
        "sigma_mode": "hetero_full_004_010",
        "sigma_range": (0.0040, 0.0100),
        "gap_mode": "standard",
        "missing_prob": 0.16,
        "full_row_nan_prob": 0.0,
        "hist_mode": "standard",
        "cond_scale": 0.75,
        "keep_mode": "normal",
        "rho_range": (0.61, 0.74),
        "sigma_u_range": (0.070, 0.081),
        "sign1_prob_neg": 0.50,
        "pool_mode": "balanced",
        "slope_mode": "standard",
        "weak_bank_mode": "asymmetric_mixed",
    },
    # Family: cohort_deep_pool_and_low_keep (Standard)
    {
        "id": "cohort_04_std_anticorr_deep_pool_slope",
        "family": "cohort_deep_pool_and_low_keep",
        "seed": 810405,
        "retain_range": (0.10, 0.29),
        "exchange_range": (0.08, 0.22),
        "sigma_mode": "uniform",
        "sigma_range": (0.0044, 0.0073),
        "gap_mode": "standard",
        "missing_prob": 0.15,
        "full_row_nan_prob": 0.0,
        "hist_mode": "wide_envelope",
        "cond_scale": 0.80,
        "keep_mode": "normal",
        "rho_range": (0.68, 0.76),
        "sigma_u_range": (0.071, 0.080),
        "sign1_prob_neg": 0.85,
        "pool_mode": "deep_lag",
        "slope_mode": "strong_nonlinear",
        "weak_bank_mode": "split_5_5",
    },
    {
        "id": "cohort_05_std_low_keep_block_withhold",
        "family": "cohort_deep_pool_and_low_keep",
        "seed": 810406,
        "retain_range": (0.08, 0.27),
        "exchange_range": (0.07, 0.21),
        "sigma_mode": "uniform",
        "sigma_range": (0.0047, 0.0079),
        "gap_mode": "standard",
        "missing_prob": 0.18,
        "full_row_nan_prob": 0.05,
        "hist_mode": "standard",
        "cond_scale": 0.80,
        "keep_mode": "low_block",
        "rho_range": (0.63, 0.75),
        "sigma_u_range": (0.070, 0.080),
        "sign1_prob_neg": 0.50,
        "pool_mode": "balanced",
        "slope_mode": "standard",
        "weak_bank_mode": "split_5_5",
    },
    # Family: cohort_high_retention_and_exchange (High Carryover)
    {
        "id": "cohort_06_hc_severe_chamber_retention",
        "family": "cohort_high_retention_and_exchange",
        "seed": 810407,
        "retain_range": (0.16, 0.42),
        "exchange_range": (0.08, 0.22),
        "sigma_mode": "uniform",
        "sigma_range": (0.0045, 0.0076),
        "gap_mode": "standard",
        "missing_prob": 0.14,
        "full_row_nan_prob": 0.0,
        "hist_mode": "standard",
        "cond_scale": 0.75,
        "keep_mode": "normal",
        "rho_range": (0.62, 0.75),
        "sigma_u_range": (0.070, 0.080),
        "sign1_prob_neg": 0.50,
        "pool_mode": "balanced",
        "slope_mode": "standard",
        "weak_bank_mode": "split_5_5",
    },
    {
        "id": "cohort_07_hc_severe_port_crosstalk",
        "family": "cohort_high_retention_and_exchange",
        "seed": 810408,
        "retain_range": (0.09, 0.28),
        "exchange_range": (0.13, 0.315),
        "sigma_mode": "uniform",
        "sigma_range": (0.0044, 0.0075),
        "gap_mode": "standard",
        "missing_prob": 0.15,
        "full_row_nan_prob": 0.0,
        "hist_mode": "contrasting_pairs",
        "cond_scale": 0.75,
        "keep_mode": "normal",
        "rho_range": (0.62, 0.75),
        "sigma_u_range": (0.070, 0.080),
        "sign1_prob_neg": 0.50,
        "pool_mode": "balanced",
        "slope_mode": "standard",
        "weak_bank_mode": "split_5_5",
    },
    # Family: cohort_coupled_high_carryover (High Carryover)
    {
        "id": "cohort_08_hc_coupled_carryover_slope_asym",
        "family": "cohort_coupled_high_carryover",
        "seed": 810409,
        "retain_range": (0.14, 0.38),
        "exchange_range": (0.11, 0.28),
        "sigma_mode": "uniform",
        "sigma_range": (0.0042, 0.0069),
        "gap_mode": "extreme_48h_rollover",
        "missing_prob": 0.20,
        "full_row_nan_prob": 0.05,
        "hist_mode": "contrasting_pairs",
        "cond_scale": 0.85,
        "keep_mode": "normal",
        "rho_range": (0.65, 0.76),
        "sigma_u_range": (0.070, 0.080),
        "sign1_prob_neg": 0.65,
        "pool_mode": "deep_lag",
        "slope_mode": "strong_nonlinear",
        "weak_bank_mode": "asymmetric_mixed",
    },
    {
        "id": "cohort_09_hc_low_keep_multistress",
        "family": "cohort_coupled_high_carryover",
        "seed": 810410,
        "retain_range": (0.14, 0.38),
        "exchange_range": (0.11, 0.295),
        "sigma_mode": "hetero_hc",
        "sigma_range": (0.0042, 0.0095),
        "gap_mode": "extreme_48h_rollover",
        "missing_prob": 0.24,
        "full_row_nan_prob": 0.08,
        "hist_mode": "wide_envelope",
        "cond_scale": 0.85,
        "keep_mode": "low_block",
        "rho_range": (0.64, 0.76),
        "sigma_u_range": (0.070, 0.081),
        "sign1_prob_neg": 0.50,
        "pool_mode": "balanced",
        "slope_mode": "strong_nonlinear",
        "weak_bank_mode": "asymmetric_mixed",
    },
]


def generate_scored_cohort(ref_net: RefLabModel, spec: dict, N: int = 144) -> tuple[dict, dict]:
    """Generate one N=144 scored cohort strictly obeying CONTRACT.md."""
    rng = np.random.default_rng(spec["seed"])
    T, M, K = 12, 60, 144
    n_pairs = N // 2

    # 1. History in [0.61, 1.62], last row complete
    hist_mode = spec["hist_mode"]
    if hist_mode == "contrasting_pairs":
        base = np.empty((N, 1, 8), dtype=np.float64)
        for p in range(n_pairs):
            if p % 2 == 0:
                base[2 * p, 0] = rng.uniform(0.70, 0.92, size=8)
                base[2 * p + 1, 0] = rng.uniform(1.18, 1.46, size=8)
            else:
                base[2 * p, 0] = rng.uniform(1.18, 1.46, size=8)
                base[2 * p + 1, 0] = rng.uniform(0.70, 0.92, size=8)
    elif hist_mode == "wide_envelope":
        base = rng.uniform(0.68, 1.48, size=(N, 1, 8))
    else:
        base = rng.uniform(0.76, 1.34, size=(N, 1, 8))
    history = np.clip(base * np.exp(rng.normal(0.0, 0.075, size=(N, 6, 8))), 0.61, 1.62)
    nan_mask = rng.random((N, 5, 8)) < spec["missing_prob"]
    history[:, :5, :][nan_mask] = np.nan
    if spec["full_row_nan_prob"] > 0.0:
        for i in range(N):
            if rng.random() < spec["full_row_nan_prob"]:
                r_nan = int(rng.integers(0, 4))
                history[i, r_nan, :] = np.nan
    assert not np.isnan(history[:, 5, :]).any()

    # 2. Calendar: strictly increasing UTC dates, 1-48 hours apart
    calendar = np.zeros((N, 6 + T, 4), dtype=np.int64)
    for i in range(N):
        if spec["gap_mode"] == "extreme_48h_rollover":
            if i % 3 == 0:
                dt = datetime.datetime(2024, 2, 26, int(rng.integers(0, 24)))
            elif i % 3 == 1:
                dt = datetime.datetime(2025, 12, 27, int(rng.integers(0, 24)))
            else:
                dt = datetime.datetime(int(rng.integers(2021, 2026)), int(rng.integers(1, 13)), int(rng.integers(1, 28)), int(rng.integers(0, 24)))
        else:
            dt = datetime.datetime(
                int(rng.integers(2021, 2026)),
                int(rng.integers(1, 13)),
                int(rng.integers(1, 28)),
                int(rng.integers(0, 24)),
            )
        for k in range(6 + T):
            calendar[i, k] = [dt.year, dt.month, dt.day, dt.hour]
            if spec["gap_mode"] == "extreme_48h_rollover":
                if rng.random() < 0.45:
                    step_h = int(rng.integers(1, 5))
                else:
                    step_h = int(rng.integers(24, 49))
            else:
                step_h = int(rng.integers(2, 25))
            dt += datetime.timedelta(hours=step_h)

    # 3. Context features
    condition = rng.normal(0.0, spec["cond_scale"], size=(N, T, 4))

    # 4. Keep mask
    if spec["keep_mode"] == "low_block":
        keep = np.zeros((N, T, 3), dtype=np.float64)
        for i in range(N):
            mode = i % 3
            if mode == 0:
                keep[i] = (rng.random((T, 3)) < 0.38).astype(np.float64)
            elif mode == 1:
                # Keep first 4 visits, withhold visits 4..11 across all channels
                keep[i, :4, :] = 1.0
            else:
                # Withhold 2 channels for whole study, keep 1 + sporadic
                ch_keep = int(rng.integers(0, 3))
                keep[i, :, ch_keep] = 1.0
                keep[i] = np.maximum(keep[i], (rng.random((T, 3)) < 0.08).astype(np.float64))
        assert float(np.mean(keep)) < 0.45
    else:
        keep = (rng.random((N, T, 3)) < 0.60).astype(np.float64)
        assert float(np.mean(keep)) >= 0.45

    # 5. Covariance factor & true edits U (conditioned on output envelopes)
    factor = np.zeros((N, 3 * T, 3 * T), dtype=np.float64)
    U = np.zeros((N, T, 3), dtype=np.float64)
    rho_lo, rho_hi = spec["rho_range"]
    su_lo, su_hi = spec["sigma_u_range"]
    for i in range(N):
        s0 = float(rng.uniform(su_lo, su_hi))
        si = float(rng.uniform(su_lo, su_hi))
        rho = float(rng.uniform(rho_lo, rho_hi))
        sign1 = -1.0 if rng.random() < spec["sign1_prob_neg"] else 1.0
        L_cov = _make_edit_factor(T, s0, si, rho, sign1)
        factor[i] = L_cov
        for _ in range(100):
            u_cand = (L_cov @ rng.standard_normal(3 * T)).reshape(T, 3)
            if np.max(np.abs(u_cand)) <= 0.54:
                U[i] = u_cand
                break
        else:
            raise RuntimeError("Failed to draw U within envelope")

    Y = ref_simulate(ref_net, history, calendar, condition, U)
    A = ref_simulate(ref_net, history, calendar, condition, keep * U)
    # Resample any rare patient violating [0.20, 4.00]
    bad = np.where(
        (Y.min(axis=(1, 2)) < 0.205)
        | (Y.max(axis=(1, 2)) > 3.95)
        | (A.min(axis=(1, 2)) < 0.205)
        | (A.max(axis=(1, 2)) > 3.95)
    )[0]
    for i in bad:
        L_cov = factor[i]
        for _ in range(200):
            u_cand = (L_cov @ rng.standard_normal(3 * T)).reshape(T, 3)
            if np.max(np.abs(u_cand)) > 0.54:
                continue
            yi = ref_simulate(ref_net, history[i : i + 1], calendar[i : i + 1], condition[i : i + 1], u_cand[None])
            ai = ref_simulate(ref_net, history[i : i + 1], calendar[i : i + 1], condition[i : i + 1], (keep[i] * u_cand)[None])
            if yi.min() >= 0.205 and yi.max() <= 3.95 and ai.min() >= 0.205 and ai.max() <= 3.95:
                U[i] = u_cand
                Y[i] = yi[0]
                A[i] = ai[0]
                break
        else:
            raise RuntimeError(f"Patient {i} failed output envelope resampling")

    # 6. Assay design: mix, channel, retain, exchange, sigma
    mix = np.zeros((N, M, T), dtype=np.float64)
    channel = np.zeros((N, M), dtype=np.int64)
    retain = np.zeros((N, M), dtype=np.float64)
    exchange = np.zeros((N, M), dtype=np.float64)
    sigma = np.zeros((N, M), dtype=np.float64)

    ret_lo, ret_hi = spec["retain_range"]
    ex_lo, ex_hi = spec["exchange_range"]
    sig_lo, sig_hi = spec["sigma_range"]

    if spec["sigma_mode"] == "hetero_full_004_010":
        # 75% crisp [0.0040, 0.0056], 25% noisy [0.0082, 0.0100]
        noisy = rng.random((N, M)) < 0.25
        sigma = np.where(noisy, rng.uniform(0.0082, 0.0100, size=(N, M)), rng.uniform(0.0040, 0.0056, size=(N, M)))
    elif spec["sigma_mode"] == "hetero_hc":
        noisy = rng.random((N, M)) < 0.20
        sigma = np.where(noisy, rng.uniform(0.0072, sig_hi, size=(N, M)), rng.uniform(sig_lo, 0.0055, size=(N, M)))
    else:
        sigma = rng.uniform(sig_lo, sig_hi, size=(N, M))

    for p in range(n_pairs):
        i0, i1 = 2 * p, 2 * p + 1
        for t in range(T):
            ch_visit = [0, 1, 2, int(rng.integers(0, 3)), int(rng.integers(3, 8))]
            rng.shuffle(ch_visit)
            for j in range(5):
                m = 5 * t + j
                channel[i0, m] = ch_visit[j]
                channel[i1, m] = ch_visit[j]
                ex = float(rng.uniform(ex_lo, ex_hi))
                exchange[i0, m] = ex
                exchange[i1, m] = ex
                for ii in (i0, i1):
                    retain[ii, m] = float(rng.uniform(ret_lo, ret_hi))
                    max_lag = min(t, 4)
                    if max_lag == 0:
                        lag = 0
                    elif spec["pool_mode"] == "deep_lag":
                        # Heavily favor lags 2..max_lag
                        if max_lag >= 2 and rng.random() < 0.72:
                            lag = int(rng.integers(2, max_lag + 1))
                        else:
                            lag = int(rng.integers(0, max_lag + 1))
                    else:
                        lag = int(rng.integers(0, max_lag + 1))
                    t2 = t - lag
                    if t2 == t:
                        mix[ii, m, t] = 1.0
                    else:
                        if spec["pool_mode"] == "deep_lag":
                            w = float(rng.uniform(0.50, 0.78))
                        else:
                            w = float(rng.uniform(0.46, 0.78))
                        mix[ii, m, t] = w
                        mix[ii, m, t2] = 1.0 - w

    L_true = ref_fluid_forward(Y, mix, channel, retain, exchange)

    # 7. Calibration bridges
    bias = np.zeros((N, M, K), dtype=np.float64)
    slope = np.zeros((N, M, K), dtype=np.float64)
    S_true = np.zeros((N, K), dtype=np.float64)

    for p in range(n_pairs):
        i0, i1 = 2 * p, 2 * p + 1
        S_pair = np.zeros(K, dtype=np.float64)
        for r in range(3):
            m_start, m_end = 20 * r, 20 * (r + 1)
            k_start = 48 * r
            if spec["weak_bank_mode"] == "asymmetric_mixed" and (p + r) % 2 == 1:
                # Put both weak bridges in one bank -> (6,4) or (4,6) strong splits!
                bank_w = int(rng.integers(0, 2))
                w_local = rng.choice(6, size=2, replace=False)
                weak_set = {6 * bank_w + int(w_local[0]), 6 * bank_w + int(w_local[1])}
            else:
                weak_set = {int(rng.integers(0, 6)), 6 + int(rng.integers(0, 6))}

            pos_all = [(port, m) for m in range(m_start, m_end) for port in (0, 1)]
            pos_37 = [(port, m) for m in range(m_start, m_end) if channel[i0, m] >= 3 for port in (0, 1)]
            assert len(pos_37) == 8

            for bank in range(2):
                ref_pos_idx = rng.choice(len(pos_37), size=6, replace=False)
                ref_pat = rng.choice([-0.043, 0.043], size=(6, 4))
                for b_local in range(6):
                    b = 6 * bank + b_local
                    kb = k_start + 4 * b
                    S_pair[kb : kb + 4] = BRIDGE_STATES[int(rng.integers(0, 6))]
                    nom = 0.0045 if b in weak_set else 0.022
                    for j in range(4):
                        k = kb + j
                        chosen = rng.choice(len(pos_all), size=5, replace=False)
                        for idx in chosen:
                            port, m = pos_all[idx]
                            ii = i0 if port == 0 else i1
                            sgn = 1.0 if rng.random() < 0.5 else -1.0
                            bias[ii, m, k] += sgn * float(rng.uniform(0.76, 1.24)) * nom
                            if spec["slope_mode"] == "strong_nonlinear":
                                sl_sgn = 1.0 if rng.random() < 0.5 else -1.0
                                slope[ii, m, k] += sl_sgn * float(rng.uniform(0.65, 1.30)) * nom
                            else:
                                slope[ii, m, k] += float(rng.uniform(-1.30, 1.30)) * nom
                    if b not in weak_set:
                        for ridx, p37_i in enumerate(ref_pos_idx):
                            port, m = pos_37[p37_i]
                            ii = i0 if port == 0 else i1
                            for j in range(4):
                                bias[ii, m, kb + j] += ref_pat[ridx, j]

            if r > 0:
                prev_k_start = 48 * (r - 1)
                for m in range(m_start, m_end):
                    for ii in (i0, i1):
                        k_prev = int(rng.integers(prev_k_start, prev_k_start + 48))
                        bias[ii, m, k_prev] += 0.009 if rng.random() < 0.5 else -0.009

        S_true[i0] = S_pair
        S_true[i1] = S_pair

    D_true = bias + L_true[:, :, None] * slope
    O_true = np.einsum("nmk,nk->nm", D_true, S_true)
    log_reading = L_true + O_true + rng.normal(0.0, 1.0, size=(N, M)) * sigma

    batch = {
        "history": history,
        "calendar": calendar,
        "condition": condition,
        "keep": keep,
        "factor": factor,
        "mix": mix,
        "channel": channel,
        "retain": retain,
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
        "L": L_true,
        "D": D_true,
        "O": O_true,
        "S": S_true,
    }
    audit_scored_cohort(batch, truth)
    return batch, truth


def audit_scored_cohort(batch: dict, truth: dict) -> None:
    """Assert 100% of CONTRACT.md invariants hold on every generated scored cohort."""
    N, T, M, K = 144, 12, 60, 144
    assert batch["history"].shape == (N, 6, 8) and batch["history"].dtype == np.float64
    assert not np.isnan(batch["history"][:, 5, :]).any()
    valid_h = batch["history"][~np.isnan(batch["history"])]
    assert valid_h.min() >= 0.61 - 1e-12 and valid_h.max() <= 1.62 + 1e-12
    assert batch["calendar"].shape == (N, 6 + T, 4) and batch["calendar"].dtype == np.int64
    assert batch["condition"].shape == (N, T, 4) and batch["condition"].dtype == np.float64
    assert batch["keep"].shape == (N, T, 3) and np.isin(batch["keep"], [0.0, 1.0]).all()
    assert batch["factor"].shape == (N, 3 * T, 3 * T)
    # Lower triangular check
    for i in range(N):
        assert np.allclose(batch["factor"][i], np.tril(batch["factor"][i]), atol=0.0)
    assert batch["mix"].shape == (N, M, T) and np.all(batch["mix"] >= 0.0)
    assert np.allclose(batch["mix"].sum(axis=2), 1.0, atol=1e-12)
    # Causal mix: release r only references visits < 4*(r+1)
    assert np.all(batch["mix"][:, :20, 4:] == 0.0)
    assert np.all(batch["mix"][:, :40, 8:] == 0.0)
    assert batch["channel"].shape == (N, M) and batch["channel"].dtype == np.int64
    assert np.array_equal(batch["channel"][0::2], batch["channel"][1::2])
    assert batch["retain"].min() >= 0.08 - 1e-12 and batch["retain"].max() <= 0.42 + 1e-12
    assert batch["exchange"].min() >= 0.07 - 1e-12 and batch["exchange"].max() <= 0.315 + 1e-12
    assert np.array_equal(batch["exchange"][0::2], batch["exchange"][1::2])
    assert batch["sigma"].min() >= 0.004 - 1e-12 and batch["sigma"].max() <= 0.010 + 1e-12
    # Causal bias/slope: old rows have trailing zeros
    assert np.all(batch["bias"][:, :20, 48:] == 0.0)
    assert np.all(batch["bias"][:, :40, 96:] == 0.0)
    assert np.all(batch["slope"][:, :20, 48:] == 0.0)
    assert np.all(batch["slope"][:, :40, 96:] == 0.0)
    # Output envelopes
    assert np.max(np.abs(truth["U"])) <= 0.55
    assert truth["Y"].min() >= 0.20 and truth["Y"].max() <= 4.00
    assert truth["A"].min() >= 0.20 and truth["A"].max() <= 4.00
    # Balanced bridges identical across pair
    assert np.array_equal(truth["S"][0::2], truth["S"][1::2])
    s4 = truth["S"].reshape(N, K // 4, 4)
    assert np.all(s4.sum(axis=2) == 0.0)
    assert np.all(np.abs(s4) == 1.0)


def generate_small_probe(ref_net: RefLabModel, seed: int, N: int, T: int, M: int, K: int, full_row_nan: bool = False) -> dict:
    """Generate a valid small single-release probe per CONTRACT.md:
    even N in [2,8], T in [2,4], M in [4,20], K divisible by 4 in [4,48].
    """
    assert N % 2 == 0 and 2 <= N <= 8
    assert 2 <= T <= 4 and 4 <= M <= 20 and K % 4 == 0 and 4 <= K <= 48
    rng = np.random.default_rng(seed)

    history = np.clip(rng.uniform(0.75, 1.35, size=(N, 6, 8)), 0.61, 1.62)
    history[:, :5, :][rng.random((N, 5, 8)) < 0.20] = np.nan
    if full_row_nan:
        history[0, 0, :] = np.nan
    assert not np.isnan(history[:, 5, :]).any()

    calendar = np.zeros((N, 6 + T, 4), dtype=np.int64)
    for i in range(N):
        dt = datetime.datetime(2025, 12, 30, int(rng.integers(0, 24)))
        for k in range(6 + T):
            calendar[i, k] = [dt.year, dt.month, dt.day, dt.hour]
            dt += datetime.timedelta(hours=int(rng.integers(1, 25)))

    condition = rng.normal(0.0, 0.7, size=(N, T, 4))
    keep = (rng.random((N, T, 3)) < 0.5).astype(np.float64)

    factor = np.zeros((N, 3 * T, 3 * T), dtype=np.float64)
    U = np.zeros((N, T, 3), dtype=np.float64)
    for i in range(N):
        L_cov = _make_edit_factor(T, 0.075, 0.075, 0.68, 1.0 if i % 2 == 0 else -1.0)
        factor[i] = L_cov
        U[i] = np.clip((L_cov @ rng.standard_normal(3 * T)).reshape(T, 3), -0.45, 0.45)

    Y = ref_simulate(ref_net, history, calendar, condition, U)

    mix = np.zeros((N, M, T), dtype=np.float64)
    channel = np.zeros((N, M), dtype=np.int64)
    retain = rng.uniform(0.08, 0.28, size=(N, M))
    exchange = np.zeros((N, M), dtype=np.float64)
    sigma = rng.uniform(0.005, 0.008, size=(N, M))

    for p in range(N // 2):
        i0, i1 = 2 * p, 2 * p + 1
        for m in range(M):
            c = int(m % 8) if m < 8 else int(rng.integers(0, 8))
            channel[i0, m] = c
            channel[i1, m] = c
            ex = float(rng.uniform(0.08, 0.20))
            exchange[i0, m] = ex
            exchange[i1, m] = ex
            t_main = min(T - 1, (m * T) // M)
            for ii in (i0, i1):
                if t_main == 0 or rng.random() < 0.4:
                    mix[ii, m, t_main] = 1.0
                else:
                    w = float(rng.uniform(0.50, 0.78))
                    t2 = int(rng.integers(0, t_main))
                    mix[ii, m, t_main] = w
                    mix[ii, m, t2] = 1.0 - w

    L_true = ref_fluid_forward(Y, mix, channel, retain, exchange)
    bias = np.zeros((N, M, K), dtype=np.float64)
    slope = np.zeros((N, M, K), dtype=np.float64)
    S_true = np.zeros((N, K), dtype=np.float64)
    for p in range(N // 2):
        i0, i1 = 2 * p, 2 * p + 1
        S_pair = np.zeros(K, dtype=np.float64)
        pos_all = [(port, m) for m in range(M) for port in (0, 1)]
        n_pos = min(5, len(pos_all))
        for b in range(K // 4):
            kb = 4 * b
            S_pair[kb : kb + 4] = BRIDGE_STATES[int(rng.integers(0, 6))]
            for j in range(4):
                chosen = rng.choice(len(pos_all), size=n_pos, replace=False)
                for idx in chosen:
                    port, m = pos_all[idx]
                    ii = i0 if port == 0 else i1
                    bias[ii, m, kb + j] += float(rng.choice([-1.0, 1.0]) * rng.uniform(0.015, 0.025))
                    slope[ii, m, kb + j] += float(rng.uniform(-0.02, 0.02))
        S_true[i0] = S_pair
        S_true[i1] = S_pair

    D_true = bias + L_true[:, :, None] * slope
    O_true = np.einsum("nmk,nk->nm", D_true, S_true)
    log_reading = L_true + O_true + rng.normal(0.0, 1.0, size=(N, M)) * sigma

    return {
        "history": history,
        "calendar": calendar,
        "condition": condition,
        "keep": keep,
        "factor": factor,
        "mix": mix,
        "channel": channel,
        "retain": retain,
        "exchange": exchange,
        "bias": bias,
        "slope": slope,
        "sigma": sigma,
        "log_reading": log_reading,
    }


def cohort_limits(batch: dict) -> tuple[dict, str, float]:
    """Compute exact CONTRACT.md cohort limits, class label, and mean(keep)."""
    is_hc = bool(np.any(batch["retain"] > 0.30) or np.any(batch["exchange"] > 0.23))
    lims = dict(HIGH_CARRYOVER_LIMITS if is_hc else STANDARD_LIMITS)
    mean_keep = float(np.mean(batch["keep"]))
    if mean_keep < 0.45:
        lims["contrast"] = LOW_KEEP_CONTRAST_LIMIT
    return lims, ("high_carryover" if is_hc else "standard"), mean_keep


def score_cohort(truth: dict, v: np.ndarray, s: np.ndarray, P: np.ndarray, Q: np.ndarray) -> dict:
    """Exact CONTRACT.md 5 cohort RMSE metrics."""
    U, Y, A, D, O = truth["U"], truth["Y"], truth["A"], truth["D"], truth["O"]
    diff_arr = (v[:, 1:, :] - U[:, 1:, :]) - (v[:, :-1, :] - U[:, :-1, :])
    return {
        "diff": float(np.sqrt(np.mean(diff_arr * diff_arr))),
        "direct": float(np.sqrt(np.mean(np.log(P[:, :, :3] / Y[:, :, :3]) ** 2))),
        "indirect": float(np.sqrt(np.mean(np.log(P[:, :, 3:] / Y[:, :, 3:]) ** 2))),
        "contrast": float(np.sqrt(np.mean((np.log(P / Q) - np.log(Y / A)) ** 2))),
        "calib": float(np.sqrt(np.mean((np.einsum("nmk,nk->nm", D, s) - O) ** 2))),
    }
