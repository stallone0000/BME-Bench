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
      # Ultra-strong baseline: exact nonlinear physics, exact Schur marginalization,
      # continuous MAP init + exact 6^5 discrete bank enumeration ONE bank at a time (no cross-bank joint search!)
      N = batch["history"].shape[0]
      T = batch["condition"].shape[1]
      M = batch["channel"].shape[1]
      K = batch["bias"].shape[2]
      n_pairs = N // 2
      n_br = K // 4
      B6 = np.array([
          [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1],
          [-1, 1, 1, -1], [-1, 1, -1, 1], [-1, -1, 1, 1],
      ], dtype=np.float64)
      Q4 = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float64) / 2.0
      Q_blk = np.kron(np.eye(n_br), Q4)
      grids5 = np.meshgrid(*([np.arange(6)] * 5), indexing="ij")
      G5 = B6[np.stack([g.ravel() for g in grids5], axis=1)].reshape(-1, 20)

      u = np.zeros((N, T, 3), dtype=np.float64)
      s_est = np.zeros((n_pairs, K), dtype=np.float64)

      for outer in range(2):
          L0, J_u = self._L_and_jac(batch, u)
          u_new = u.copy()
          for p in range(n_pairs):
              i0, i1 = 2 * p, 2 * p + 1
              D0 = batch["bias"][i0] + L0[i0, :, None] * batch["slope"][i0]
              D1 = batch["bias"][i1] + L0[i1, :, None] * batch["slope"][i1]
              Dp = np.vstack([D0, D1])
              sig = np.concatenate([batch["sigma"][i0], batch["sigma"][i1]])
              y_obs = np.concatenate([batch["log_reading"][i0], batch["log_reading"][i1]])
              L_vec = np.concatenate([L0[i0], L0[i1]])
              scale = np.concatenate([1.0 + batch["slope"][i0] @ s_est[p], 1.0 + batch["slope"][i1] @ s_est[p]])
              Jp = J_u[p] * scale[:, None]
              u_vec = np.concatenate([u[i0].ravel(), u[i1].ravel()])
              y_lin = y_obs - L_vec + Jp @ u_vec
              F0, F1 = batch["factor"][i0], batch["factor"][i1]
              Cov_u = np.zeros((6 * T, 6 * T))
              Cov_u[: 3 * T, : 3 * T] = F0 @ F0.T
              Cov_u[3 * T :, 3 * T :] = F1 @ F1.T
              P_y = np.linalg.inv(np.diag(sig ** 2) + Jp @ Cov_u @ Jp.T)
              A = Dp.T @ P_y @ Dp
              h = Dp.T @ (P_y @ y_lin)

              if outer == 0:
                  z0 = np.linalg.solve(Q_blk.T @ A @ Q_blk + 0.75 * np.eye(3 * n_br), Q_blk.T @ h)
                  s_cur = np.clip(Q_blk @ z0, -1.0, 1.0)
              else:
                  s_cur = s_est[p].copy()

              if n_br >= 6 and n_br % 6 == 0:
                  for temp in ([2.0, 1.0] if outer == 0 else [1.0]):
                      for blk in range(n_br // 6):
                          b_ids = list(range(6 * blk, 6 * blk + 6))
                          norms = [np.linalg.norm(Dp[:, 4 * bi : 4 * bi + 4]) for bi in b_ids]
                          order = np.argsort(norms)
                          wb = b_ids[order[0]]
                          sbs = [b_ids[idx] for idx in order[1:]]
                          cols = np.array([4 * sb + j for sb in sbs for j in range(4)])
                          mask = np.ones(K, dtype=bool); mask[cols] = False
                          Ass = A[np.ix_(cols, cols)]
                          he = h[cols] - A[np.ix_(cols, mask)] @ s_cur[mask]
                          lp = (-0.5 * np.sum((G5 @ Ass) * G5, axis=1) + G5 @ he) / temp
                          lp -= np.max(lp)
                          w = np.exp(lp); w /= np.sum(w)
                          s_cur[cols] = w @ G5
                          wcols = np.arange(4 * wb, 4 * wb + 4)
                          mask2 = np.ones(K, dtype=bool); mask2[wcols] = False
                          Aww = A[np.ix_(wcols, wcols)]
                          hw = h[wcols] - A[np.ix_(wcols, mask2)] @ s_cur[mask2]
                          lpw = (-0.5 * np.sum((B6 @ Aww) * B6, axis=1) + B6 @ hw) / temp
                          lpw -= np.max(lpw)
                          ww = np.exp(lpw); ww /= np.sum(ww)
                          s_cur[wcols] = ww @ B6
              else:
                  for bi in range(n_br):
                      cols = np.arange(4 * bi, 4 * bi + 4)
                      mask = np.ones(K, dtype=bool); mask[cols] = False
                      Abb = A[np.ix_(cols, cols)]
                      hb = h[cols] - A[np.ix_(cols, mask)] @ s_cur[mask]
                      lp = -0.5 * np.sum((B6 @ Abb) * B6, axis=1) + B6 @ hb
                      lp -= np.max(lp)
                      w = np.exp(lp); w /= np.sum(w)
                      s_cur[cols] = w @ B6
              s_est[p] = s_cur
              u_post = np.clip(Cov_u @ (Jp.T @ (P_y @ (y_lin - Dp @ s_cur))), -0.55, 0.55)
              u_new[i0] = u_post[: 3 * T].reshape(T, 3)
              u_new[i1] = u_post[3 * T :].reshape(T, 3)
          u = u_new

      s_out = np.zeros((N, K), dtype=np.float64)
      for p in range(n_pairs):
          s_out[2 * p] = s_est[p]
          s_out[2 * p + 1] = s_est[p]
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
