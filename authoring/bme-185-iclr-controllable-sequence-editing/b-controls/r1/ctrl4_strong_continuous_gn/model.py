import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LabModel(nn.Module):
  def __init__(self):
    super().__init__()
    self.nfeat = self.nconcepts = 8
    self.condition_sz = 4
    self.encoder = TransformerEncoder(32, 8, 2, 8, 1, 8)
    self.condition = self.apply_ct_proj = True
    self.concept_ones = False
    self.concept_proj = nn.Linear(self.nconcepts, self.nfeat) # Applicable only when self.apply_ct_proj == True
    self.concept_act = nn.GELU()

    # Condition encoder
    self.condition_encoder = nn.Linear(self.condition_sz, self.nconcepts)
    self.condition_decoder = nn.Linear(self.nconcepts, self.nconcepts)

  def extract_pad_mask(self, x_mask):
    return (x_mask.sum(-1) / x_mask.shape[-1]) == 1

  def extract_date_by_index(self, dates, index):
    return {k: v[:, index].unsqueeze(-1) for k, v in dates.items()}

  def calc_time_delta(self, dates, next_date, enc):
    prev_date = self.extract_date_by_index(dates, -1)
    prev_date_emb = enc(prev_date)
    next_date_emb = enc(next_date)
    return next_date_emb - prev_date_emb

  def encode_inputs(self, x, x_mask, dates, next_date, next_condition, src_mask, device):
    c = self.encoder(x, self.extract_pad_mask(x_mask), dates, src_mask, device)

    # Time delta
    time_diff = self.calc_time_delta(dates, next_date, self.encoder.pos_encoder)
    next_cond_emb = self.condition_decoder(time_diff).squeeze(1)

    # Apply condition/action
    if self.condition:
      next_cond_emb = self.condition_decoder(next_cond_emb + self.condition_encoder(next_condition)).squeeze(1)

    # Apply time embedding to concept embedding
    c = c * next_cond_emb

    return c

  def inference_edit(self, edit, x, x_mask, dates, next_date, next_condition, src_mask, device = None):
    assert edit.shape[1] == self.nconcepts # Batch x Features
    assert self.nconcepts != 0 and not self.concept_ones

    # Encode input sequence data and condition token
    c = self.encode_inputs(x, x_mask, dates, next_date, next_condition, src_mask, device)

    # Apply concept vector
    if x.dim() == 3:
      x = x.masked_fill(x_mask, float('nan'))
      x = torch.nan_to_num(torch.nanmean(x, 1), 1e-10) # Epsilon to be less susceptible to missing data

    # Apply lab decoder on c * next_cond_emb
    if self.apply_ct_proj: c = self.concept_proj(c)

    # Transform the predicted rates
    if not self.concept_ones: c = self.concept_act(c)

    # Apply edit to concepts
    c = torch.where(torch.isnan(edit), c, edit)

    # Concept-based lab decoder
    assert x.shape == c.shape
    x = c * x
    return x, c


  # BEGIN EXTENSION

  def simulate(self, batch, edits):
      hist = batch["history"]
      cal = batch["calendar"]
      cond = batch["condition"]
      N, T, _ = edits.shape
      seq = hist.astype(np.float64, copy=True)
      out = np.empty((N, T, 8), dtype=np.float64)
      ed_nan = torch.full((N, 8), float("nan"), dtype=torch.float64)
      with torch.no_grad():
          for t in range(T):
              win = seq[:, t : t + 6, :]
              xm = np.isnan(win)
              x = np.where(xm, 0.0, win)
              dates = {
                  "year": torch.from_numpy(np.ascontiguousarray(cal[:, t : t + 6, 0], dtype=np.int64)),
                  "month": torch.from_numpy(np.ascontiguousarray(cal[:, t : t + 6, 1], dtype=np.int64)),
                  "day": torch.from_numpy(np.ascontiguousarray(cal[:, t : t + 6, 2], dtype=np.int64)),
                  "time": torch.from_numpy(np.ascontiguousarray(cal[:, t : t + 6, 3], dtype=np.int64)),
              }
              nd = {
                  "year": torch.from_numpy(np.ascontiguousarray(cal[:, 6 + t : 7 + t, 0], dtype=np.int64)),
                  "month": torch.from_numpy(np.ascontiguousarray(cal[:, 6 + t : 7 + t, 1], dtype=np.int64)),
                  "day": torch.from_numpy(np.ascontiguousarray(cal[:, 6 + t : 7 + t, 2], dtype=np.int64)),
                  "time": torch.from_numpy(np.ascontiguousarray(cal[:, 6 + t : 7 + t, 3], dtype=np.int64)),
              }
              nc = torch.from_numpy(np.ascontiguousarray(cond[:, t, :], dtype=np.float64))
              y_un, _ = self.inference_edit(
                  ed_nan,
                  torch.from_numpy(np.ascontiguousarray(x, dtype=np.float64)),
                  torch.from_numpy(np.ascontiguousarray(xm, dtype=np.bool_)),
                  dates, nd, nc, True, device="cpu",
              )
              yt = y_un.numpy().copy()
              yt[:, :3] *= np.exp(edits[:, t, :])
              out[:, t, :] = yt
              seq = np.concatenate([seq, yt[:, None, :]], axis=1)
      return out

  def _fluid(self, Y, batch):
      N, M = batch["channel"].shape
      H = np.ones((N, 8), dtype=np.float64)
      L = np.empty((N, M), dtype=np.float64)
      rows = np.arange(N)
      even = np.arange(0, N, 2)
      odd = np.arange(1, N, 2)
      for m in range(M):
          c = batch["channel"][:, m]
          F = np.sum(batch["mix"][:, m, :] * Y[rows, :, c], axis=1)
          r = batch["retain"][:, m]
          H_new = r * H[rows, c] + (1.0 - r) * F
          ex = batch["exchange"][:, m]
          H_pair = np.empty_like(H_new)
          H_pair[even] = H_new[odd]
          H_pair[odd] = H_new[even]
          L[:, m] = np.log((1.0 - ex) * H_new + ex * H_pair)
          H[rows, c] = H_new
      return L

  def _L_and_jac(self, batch, u_cur):
      N, T, _ = u_cur.shape
      M = batch["channel"].shape[1]
      Y0 = self.simulate(batch, u_cur)
      L0 = self._fluid(Y0, batch)
      eps = 1e-5
      J = np.zeros((N // 2, 2 * M, 6 * T), dtype=np.float64)
      for port in range(2):
          idx = np.arange(port, N, 2)
          for t in range(T):
              for c in range(3):
                  u_p = u_cur.copy()
                  u_p[idx, t, c] += eps
                  Lp = self._fluid(self.simulate(batch, u_p), batch)
                  dL = (Lp - L0) / eps
                  col = port * 3 * T + 3 * t + c
                  J[:, :M, col] = dL[0::2, :]
                  J[:, M:, col] = dL[1::2, :]
      return L0, J

  def reconstruct(self, batch):
      # Strong classical continuous Gauss-Newton with exact physics, exact prior, exact slope Jacobian,
      # and exact zero-sum balanced-bridge Gaussian covariance prior (4/3)(I - 11^T/4), without discrete states
      N = batch["history"].shape[0]
      T = batch["condition"].shape[1]
      M = batch["channel"].shape[1]
      K = batch["bias"].shape[2]
      n_pairs = N // 2
      n_br = K // 4
      Q4 = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float64) / 2.0
      Q_blk = np.kron(np.eye(n_br), Q4)

      u = np.zeros((N, T, 3), dtype=np.float64)
      z_s = np.zeros((n_pairs, 3 * n_br), dtype=np.float64)

      for _ in range(3):
          L0, J_u = self._L_and_jac(batch, u)
          u_new = u.copy()
          for p in range(n_pairs):
              i0, i1 = 2 * p, 2 * p + 1
              s_vec = Q_blk @ z_s[p]
              D0 = batch["bias"][i0] + L0[i0, :, None] * batch["slope"][i0]
              D1 = batch["bias"][i1] + L0[i1, :, None] * batch["slope"][i1]
              Dp = np.vstack([D0, D1])
              scale = np.concatenate([1.0 + batch["slope"][i0] @ s_vec, 1.0 + batch["slope"][i1] @ s_vec])
              Jp_u = J_u[p] * scale[:, None]
              Jp_z = Dp @ Q_blk
              J_all = np.hstack([Jp_u, Jp_z])
              pred = np.concatenate([L0[i0], L0[i1]]) + Dp @ s_vec
              rp = np.concatenate([batch["log_reading"][i0], batch["log_reading"][i1]]) - pred
              sig = np.concatenate([batch["sigma"][i0], batch["sigma"][i1]])
              W = 1.0 / (sig ** 2)
              invF0 = np.linalg.inv(batch["factor"][i0])
              invF1 = np.linalg.inv(batch["factor"][i1])
              du_dim = 6 * T
              dz_dim = 3 * n_br
              P_pr = np.zeros((du_dim + dz_dim, du_dim + dz_dim))
              P_pr[: 3 * T, : 3 * T] = invF0.T @ invF0
              P_pr[3 * T : du_dim, 3 * T : du_dim] = invF1.T @ invF1
              P_pr[du_dim:, du_dim:] = 0.75 * np.eye(dz_dim)
              x_vec = np.concatenate([u[i0].ravel(), u[i1].ravel(), z_s[p]])
              H = J_all.T @ (W[:, None] * J_all) + P_pr
              g = J_all.T @ (W * rp) - P_pr @ x_vec
              x_upd = x_vec + np.linalg.solve(H, g)
              u_upd = np.clip(x_upd[:du_dim], -0.55, 0.55)
              u_new[i0] = u_upd[: 3 * T].reshape(T, 3)
              u_new[i1] = u_upd[3 * T :].reshape(T, 3)
              z_s[p] = x_upd[du_dim:]
          u = u_new

      s_out = np.zeros((N, K), dtype=np.float64)
      for p in range(n_pairs):
          sv = np.clip(Q_blk @ z_s[p], -1.0, 1.0)
          s_out[2 * p] = sv
          s_out[2 * p + 1] = sv
      return u, s_out
  # END EXTENSION

class SinusoidalPositionalEmbedding(nn.Embedding):
    """This module produces sinusoidal positional embeddings of any length."""

    def __init__(self, num_positions, embedding_dim, padding_idx=None):
        super(SinusoidalPositionalEmbedding, self).__init__(num_positions, embedding_dim)

        if embedding_dim % 2 != 0:
            raise NotImplementedError(f"odd embedding_dim {embedding_dim} not supported")
        self.weight = self._init_weight(self.weight)

    @staticmethod
    def _init_weight(out: nn.Parameter):
        n_pos, dim = out.shape
        position_enc = np.array(
            [[pos / np.power(10000, 2 * (j // 2) / dim) for j in range(dim)] for pos in range(n_pos)]
        )

        out.detach_()
        out.requires_grad = False
        out[:, 0 : dim // 2] = torch.FloatTensor(np.sin(position_enc[:, 0::2]))  # This line breaks for odd n_pos
        out[:, dim // 2 :] = torch.FloatTensor(np.cos(position_enc[:, 1::2]))
        return out

    @torch.no_grad()
    def forward(self, input_ids, use_cache=False):
        """Input is expected to be of size [bsz x seqlen]."""
        bsz, seq_len = input_ids.shape[:2]
        if use_cache:
            positions = input_ids.data.new(1, 1).fill_(seq_len - 1)  # called before slicing
        else:
            # starts at 0, ends at 1-seq_len
            positions = torch.arange(seq_len, dtype=torch.long, device=self.weight.device)
        return super().forward(positions)


class DateTimeEmbedding(nn.Embedding):
    """This module produces sinusoidal positional embeddings(year) and learned positional embedding(month day hour)"""
    def __init__(self, num_positions, embedding_dim, padding_idx=None):
        super(DateTimeEmbedding, self).__init__(num_embeddings=num_positions, embedding_dim=embedding_dim, padding_idx=padding_idx)

        self.embed_year = SinusoidalPositionalEmbedding(num_positions, embedding_dim, padding_idx=padding_idx)
        self.embed_month = nn.Embedding(13, embedding_dim)
        self.embed_day = nn.Embedding(32, embedding_dim)
        self.embed_time = nn.Embedding(25, embedding_dim) # Time = hour

    def forward(self, input, use_cache=False):
        year = self.embed_year(input["year"])
        month = self.embed_month(input["month"])
        day = self.embed_day(input["day"])
        time = self.embed_time(input["time"])
        return year + month + day + time


class TransformerEncoder(nn.Transformer):
  def __init__(self, ntoken, ninp, nhead, nhid, nlayers, nout, dropout=0.5, position="time"):
    super(TransformerEncoder, self).__init__(d_model = ninp, nhead = nhead, dim_feedforward = nhid, num_encoder_layers = nlayers, num_decoder_layers = 1, batch_first = True)

    self.src_mask = None
    self.ntoken = ntoken  # max_timepoints
    self.ninp = ninp      # nfeat

    self.position = position
    if self.position == "time":
      self.pos_encoder = DateTimeEmbedding(self.ntoken, ninp) # Replace position encoding with time encoding
    else:
      raise ValueError(position)

    self.layer_norm = nn.LayerNorm(ninp)
    self.dropout = nn.Dropout(dropout)

    self.decoder = nn.Linear(ninp, nout) #ntoken

    self.init_weights()

  def _generate_square_subsequent_mask(self, sz):
      return torch.log(torch.tril(torch.ones(sz,sz,dtype=self.decoder.weight.dtype)))

  def init_weights(self):
      initrange = 0.1
      nn.init.zeros_(self.decoder.bias)
      nn.init.uniform_(self.decoder.weight, -initrange, initrange)

  def forward(self, src, src_key_padding_mask, dates=None, has_mask=True, device = None):
      if has_mask:
          if self.src_mask is None or self.src_mask.size(0) != src.shape[1]:
              mask = self._generate_square_subsequent_mask(src.shape[1]).to(device)
              self.src_mask = mask
          else:
            self.src_mask = self.src_mask.to(device)
      else:
          self.src_mask = None

      if self.position == "time": time_emb = self.pos_encoder(dates)
      else: time_emb = self.pos_encoder(src)

      src = self.dropout(src + time_emb)
      src = self.layer_norm(src)
      if src_key_padding_mask is not None: src_key_padding_mask = torch.zeros_like(src_key_padding_mask, dtype=src.dtype).masked_fill(src_key_padding_mask, -torch.inf) # Fixes the mismatch deprecated warning
      output = self.encoder(src, src_key_padding_mask = src_key_padding_mask, mask = self.src_mask)

      # Extract last token
      output = output[:, -1, :]

      output = self.decoder(output)
      return output




def load_model():
    from pathlib import Path
    torch.manual_seed(0)
    net = LabModel()
    with np.load(Path(__file__).with_name('panel.npz')) as z:
        net.load_state_dict({k: torch.from_numpy(z[k]) for k in z})
    return net.double().eval().requires_grad_(False)
