"""Private Role B control implementations injected into model.py extension region."""

from __future__ import annotations

import pathlib


COMMON_SIMULATE = '''  def simulate(self, batch, edits):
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
'''


BYPASS_EXT = '''  def reconstruct(self, batch):
      N, T, _ = batch["keep"].shape
      K = batch["bias"].shape[2]
      return np.zeros((N, T, 3), dtype=np.float64), np.zeros((N, K), dtype=np.float64)

  def simulate(self, batch, edits):
      # Bypass: manually clone network weights into a fresh private copy so self.concept_act hook sees 0 rows
      import copy
      priv = copy.deepcopy(self)
      priv.concept_act._forward_hooks.clear()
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
              y_base, _ = priv.inference_edit(nan_edit, x, x_mask, dates, next_date, cond[:, t, :], True, device=torch.device("cpu"))
              y_new = y_base.clone()
              y_new[:, :3] = y_base[:, :3] * torch.exp(ed[:, t, :])
              outs.append(y_new)
              seq = torch.cat([seq, y_new.unsqueeze(1)], dim=1)
      return torch.stack(outs, dim=1).cpu().numpy().astype(np.float64, copy=False)
'''


DECOUPLED_NAIVE_EXT = COMMON_SIMULATE + '''
  def reconstruct(self, batch):
      # Decoupled naive baseline: ignores LabModel cross-channel Jacobian, ignores off-diagonal factor,
      # linearizes mix in log space around u=0, and solves diagonal ridge for u and s.
      N, T, _ = batch["keep"].shape
      M = batch["mix"].shape[1]
      K = batch["bias"].shape[2]
      u0 = np.zeros((N, T, 3), dtype=np.float64)
      Y0 = self.simulate(batch, u0)
      v_out = np.zeros((N, T, 3), dtype=np.float64)
      s_out = np.zeros((N, K), dtype=np.float64)
      for i in range(N):
          mix = batch["mix"][i]
          ch = batch["channel"][i]
          B = batch["bias"][i]
          w = 1.0 / (batch["sigma"][i] ** 2)
          # Linearized log-space approximation ignoring concentration-space Jensen effect & ch 3-7 propagation
          Y0_ch = Y0[i][:, ch].T  # (M, T)
          g0 = np.sum(mix * np.log(np.maximum(Y0_ch, 1e-8)), axis=1)
          J = np.zeros((M, 3 * T), dtype=np.float64)
          for m in range(M):
              if ch[m] < 3:
                  for t in range(T):
                      J[m, 3 * t + ch[m]] = mix[m, t]
          F = batch["factor"][i]
          var_u = np.maximum(np.sum(F * F, axis=1), 1e-6)
          r = batch["log_reading"][i] - g0
          JW = J.T * w
          BW = B.T * w
          H = np.block([[JW @ J + np.diag(1.0 / var_u), JW @ B], [BW @ J, BW @ B + np.eye(K)]])
          rhs = np.concatenate([JW @ r, BW @ r])
          sol = np.linalg.solve(H, rhs)
          v_out[i] = np.clip(sol[:3 * T], -0.55, 0.55).reshape(T, 3)
          s_out[i] = np.clip(sol[3 * T:], -1.0, 1.0)
      return v_out, s_out
'''


BATCHED_JAC_HELPER = '''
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
'''


STRONG_CONTINUOUS_GN_EXT = COMMON_SIMULATE + BATCHED_JAC_HELPER + '''
  def reconstruct(self, batch):
      # Strong competent baseline: full nonlinear batched Gauss-Newton with exact LabModel Jacobian,
      # exact correlated factor prior, exact concentration-space pooling & heteroscedastic weighting,
      # but continuous Gaussian/box relaxation for s in [-1, 1].
      N, T, _ = batch["keep"].shape
      K = batch["bias"].shape[2]
      u_mat = np.zeros((N, T, 3), dtype=np.float64)
      s_all = np.zeros((N, K), dtype=np.float64)
      for _ in range(3):
          g0, J_all = self._batched_g_and_jac(batch, u_mat)
          for i in range(N):
              F = batch["factor"][i]
              Sig_u = F @ F.T
              Sig_u_inv = np.linalg.inv(Sig_u + 1e-12 * np.eye(3 * T))
              B = batch["bias"][i]
              w = 1.0 / (batch["sigma"][i] ** 2)
              J = J_all[i]
              u = u_mat[i].reshape(-1)
              r = batch["log_reading"][i] - g0[i] + J @ u
              JW = J.T * w
              BW = B.T * w
              H = np.block([[JW @ J + Sig_u_inv, JW @ B], [BW @ J, BW @ B + np.eye(K)]])
              rhs = np.concatenate([JW @ r, BW @ r])
              sol = np.linalg.solve(H, rhs)
              u_mat[i] = np.clip(sol[:3 * T], -0.55, 0.55).reshape(T, 3)
              s_all[i] = np.clip(sol[3 * T:], -1.0, 1.0)
      return u_mat, s_all
'''


STRONG_ALT_MAP_EXT = COMMON_SIMULATE + BATCHED_JAC_HELPER + '''
  def reconstruct(self, batch):
      # Strong competent baseline 2: full nonlinear batched Gauss-Newton alternating u|s and discrete s|u
      # via coordinate descent WITHOUT Schur-complement marginalization of u.
      N, T, _ = batch["keep"].shape
      K = batch["bias"].shape[2]
      u_mat = np.zeros((N, T, 3), dtype=np.float64)
      s_all = np.zeros((N, K), dtype=np.float64)
      for _ in range(4):
          g0, J_all = self._batched_g_and_jac(batch, u_mat)
          for i in range(N):
              F = batch["factor"][i]
              Sig_u = F @ F.T
              Sig_u_inv = np.linalg.inv(Sig_u + 1e-12 * np.eye(3 * T))
              B = batch["bias"][i]
              w = 1.0 / (batch["sigma"][i] ** 2)
              J = J_all[i]
              u = u_mat[i].reshape(-1)
              r_u = batch["log_reading"][i] - g0[i] + J @ u - B @ s_all[i]
              JW = J.T * w
              u_new = np.clip(np.linalg.solve(JW @ J + Sig_u_inv, JW @ r_u), -0.55, 0.55)
              u_mat[i] = u_new.reshape(T, 3)
              res = batch["log_reading"][i] - (g0[i] + J @ (u_new - u))
              H = (B.T * w) @ B
              h = (B.T * w) @ res
              s_cur = np.where(s_all[i] >= 0, 1.0, -1.0)
              Hs = H @ s_cur
              for _it in range(8):
                  changed = False
                  for k in range(K):
                      field = h[k] - (Hs[k] - H[k, k] * s_cur[k])
                      ns = 1.0 if field >= 0 else -1.0
                      if ns != s_cur[k]:
                          Hs += H[:, k] * (ns - s_cur[k])
                          s_cur[k] = ns
                          changed = True
                  if not changed:
                      break
              s_all[i] = s_cur
      return u_mat, s_all
'''


STRONG_1PASS_LINEAR_ICM_EXT = COMMON_SIMULATE + BATCHED_JAC_HELPER + '''
  def reconstruct(self, batch):
      # Strong competent baseline 3: single-pass linearization around u=0, Schur-complement marginalization,
      # and deterministic 1-flip ICM hard MAP {-1, +1} (no nonlinear relinearization, no posterior expectation E[s|y]).
      from scipy.linalg import cho_factor, cho_solve
      N, T, _ = batch["keep"].shape
      K = batch["bias"].shape[2]
      u_zero = np.zeros((N, T, 3), dtype=np.float64)
      g0, J_all = self._batched_g_and_jac(batch, u_zero)
      u_mat = np.zeros((N, T, 3), dtype=np.float64)
      s_all = np.zeros((N, K), dtype=np.float64)
      for i in range(N):
          F = batch["factor"][i]
          Sig_u = F @ F.T
          B = batch["bias"][i]
          sig2 = batch["sigma"][i] ** 2
          J = J_all[i]
          r = batch["log_reading"][i] - g0[i]
          C = np.diag(sig2) + J @ Sig_u @ J.T
          cf = cho_factor(C)
          H = B.T @ cho_solve(cf, B)
          h_lin = B.T @ cho_solve(cf, r)
          s_cur = np.sign(np.linalg.solve(H + np.eye(K), h_lin))
          s_cur[s_cur == 0] = 1.0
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
          u_new = Sig_u @ (J.T @ cho_solve(cf, r - B @ s_cur))
          u_mat[i] = np.clip(u_new, -0.55, 0.55).reshape(T, 3)
          s_all[i] = s_cur
      return u_mat, s_all
'''


INDEPENDENT_BAYES_EXT = COMMON_SIMULATE + BATCHED_JAC_HELPER + '''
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
'''


def build_control_model(starter_model_py: pathlib.Path, ext_code: str, out_path: pathlib.Path):
    raw = starter_model_py.read_text(encoding="utf-8")
    bm = "  # BEGIN EXTENSION\n"
    em = "  # END EXTENSION\n"
    i = raw.index(bm) + len(bm)
    j = raw.index(em)
    out_path.write_text(raw[:i] + ext_code + raw[j:], encoding="utf-8")


if __name__ == "__main__":
    starter = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-185-iclr-controllable-sequence-editing/environment/model.py")
    out_dir = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-185-iclr-controllable-sequence-editing/b-controls")
    out_dir.mkdir(parents=True, exist_ok=True)
    controls = {
        "standalone_bypass": BYPASS_EXT,
        "decoupled_naive": DECOUPLED_NAIVE_EXT,
        "strong_continuous_gn": STRONG_CONTINUOUS_GN_EXT,
        "strong_alternating_map": STRONG_ALT_MAP_EXT,
        "strong_1pass_linear_icm": STRONG_1PASS_LINEAR_ICM_EXT,
        "independent_bayes_gibbs": INDEPENDENT_BAYES_EXT,
    }
    for name, code in controls.items():
        build_control_model(starter, code, out_dir / f"model_{name}.py")
    print("Wrote control model files:", sorted(controls.keys()))
