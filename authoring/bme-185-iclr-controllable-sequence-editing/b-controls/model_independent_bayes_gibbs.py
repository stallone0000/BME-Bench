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
      hist = torch.as_tensor(batch["history"], dtype=torch.float64, device=torch.device("cpu"))
      cal = torch.as_tensor(batch["calendar"], dtype=torch.int64, device=torch.device("cpu"))
      cond = torch.as_tensor(batch["condition"], dtype=torch.float64, device=torch.device("cpu"))
      ed = torch.as_tensor(edits, dtype=torch.float64, device=torch.device("cpu"))
      N, T, _ = ed.shape
      seq = hist.clone()
      outs = []
      nan_edit = torch.full((N, 8), float("nan"), dtype=torch.float64, device=torch.device("cpu"))
      with torch.no_grad():
          for t in range(T):
              win = seq[:, t:t + 6, :]
              x_mask = torch.isnan(win)
              x = torch.where(x_mask, torch.zeros_like(win), win)
              d_win = cal[:, t:t + 6, :]
              dates = {"year": d_win[:, :, 0], "month": d_win[:, :, 1], "day": d_win[:, :, 2], "time": d_win[:, :, 3]}
              nd = cal[:, t + 6:t + 7, :]
              next_date = {"year": nd[:, :, 0], "month": nd[:, :, 1], "day": nd[:, :, 2], "time": nd[:, :, 3]}
              y_base, _ = self.inference_edit(nan_edit, x, x_mask, dates, next_date, cond[:, t, :], True, device=torch.device("cpu"))
              y_new = y_base.clone()
              y_new[:, :3] = y_base[:, :3] * torch.exp(ed[:, t, :])
              outs.append(y_new)
              seq = torch.cat([seq, y_new.unsqueeze(1)], dim=1)
      return torch.stack(outs, dim=1).cpu().numpy().astype(np.float64, copy=False)

  def _batched_g_and_jac(self, batch, u_mat, eps=1e-6):
      N, T, _ = u_mat.shape
      M = batch["mix"].shape[1]
      d = 3 * T
      Y0 = self.simulate(batch, u_mat)
      mix = batch["mix"]
      ch = batch["channel"]
      n_idx = np.arange(N)[:, None, None]
      t_idx = np.arange(T)[None, None, :]
      Y0_ch = Y0[n_idx, t_idx, ch[:, :, None]]
      g0 = np.log(np.sum(mix * Y0_ch, axis=2))
      J = np.zeros((N, M, d), dtype=np.float64)
      chunk_d = 9
      for start in range(0, d, chunk_d):
          end = min(d, start + chunk_d)
          c = end - start
          u_pert = np.repeat(u_mat[:, None, :, :], c, axis=1)
          for k_loc, idx_d in enumerate(range(start, end)):
              u_pert[:, k_loc, idx_d // 3, idx_d % 3] += eps
          sub_b = {
              "history": np.repeat(batch["history"], c, axis=0),
              "calendar": np.repeat(batch["calendar"], c, axis=0),
              "condition": np.repeat(batch["condition"], c, axis=0),
          }
          Yp = self.simulate(sub_b, u_pert.reshape(N * c, T, 3)).reshape(N, c, T, 8)
          for k_loc, idx_d in enumerate(range(start, end)):
              Yp_ch = Yp[:, k_loc][n_idx, t_idx, ch[:, :, None]]
              gp = np.log(np.sum(mix * Yp_ch, axis=2))
              J[:, :, idx_d] = (gp - g0) / eps
      return g0, J

  def reconstruct(self, batch):
      # Independent Role B reference solver (for blind calibrator verification only):
      # Marginalized Gauss-Newton + deterministic multi-restart ICM + Rao-Blackwellized Ising Gibbs.
      from scipy.linalg import cho_factor, cho_solve
      rng = np.random.default_rng(12345)
      N, T, _ = batch["keep"].shape
      K = batch["bias"].shape[2]
      u_mat = np.zeros((N, T, 3), dtype=np.float64)
      s_all = np.zeros((N, K), dtype=np.float64)
      for _outer in range(3):
          g0, J_all = self._batched_g_and_jac(batch, u_mat)
          for i in range(N):
              F = batch["factor"][i]
              Sig_u = F @ F.T
              B = batch["bias"][i]
              sig2 = batch["sigma"][i] ** 2
              J = J_all[i]
              u = u_mat[i].reshape(-1)
              r = batch["log_reading"][i] - g0[i] + J @ u
              C = np.diag(sig2) + J @ Sig_u @ J.T
              cf = cho_factor(C)
              Omega_B = cho_solve(cf, B)
              Omega_r = cho_solve(cf, r)
              H = B.T @ Omega_B
              h_lin = B.T @ Omega_r
              s_init = np.sign(np.linalg.solve(H + np.eye(K), h_lin))
              s_init[s_init == 0] = 1.0
              best_s = s_init.copy()
              best_e = 0.5 * best_s @ (H @ best_s) - h_lin @ best_s
              for restart in range(6):
                  s_cur = s_init.copy() if restart == 0 else rng.choice([-1.0, 1.0], size=K)
                  Hs = H @ s_cur
                  for _it in range(12):
                      changed = False
                      for k in range(K):
                          field = h_lin[k] - (Hs[k] - H[k, k] * s_cur[k])
                          ns = 1.0 if field >= 0 else -1.0
                          if ns != s_cur[k]:
                              Hs += H[:, k] * (ns - s_cur[k])
                              s_cur[k] = ns
                              changed = True
                      if not changed:
                          break
                  e = 0.5 * s_cur @ Hs - h_lin @ s_cur
                  if e < best_e:
                      best_e = e
                      best_s = s_cur.copy()
              s_cur = best_s.copy()
              Hs = H @ s_cur
              acc = np.zeros(K)
              n_sweeps = 80
              n_burn = 15
              for sw in range(n_sweeps):
                  for k in range(K):
                      field = h_lin[k] - (Hs[k] - H[k, k] * s_cur[k])
                      mu_k = np.tanh(field)
                      if sw >= n_burn:
                          acc[k] += mu_k
                      ns = 1.0 if rng.random() < 0.5 * (1.0 + mu_k) else -1.0
                      if ns != s_cur[k]:
                          Hs += H[:, k] * (ns - s_cur[k])
                          s_cur[k] = ns
              s_mean = acc / (n_sweeps - n_burn)
              u_new = Sig_u @ (J.T @ cho_solve(cf, r - B @ s_mean))
              u_mat[i] = np.clip(u_new, -0.55, 0.55).reshape(T, 3)
              s_all[i] = np.clip(s_mean, -1.0, 1.0)
      return u_mat, s_all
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
