"""Run independent Round 1 wrong controls against the frozen hidden verifier."""

import json
import subprocess
import tempfile
import time
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-185-iclr-controllable-sequence-editing")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
OUT_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-185-iclr-controllable-sequence-editing/b-controls/r1")
IMAGE = "bmebench-b-bme-185-iclr-controllable-sequence-editing:verify"

STARTER_MODEL = (ENV_DIR / "model.py").read_text()
BEGIN_MARKER = "  # BEGIN EXTENSION\n"
END_MARKER = "  # END EXTENSION\n"
PREFIX = STARTER_MODEL[: STARTER_MODEL.index(BEGIN_MARKER) + len(BEGIN_MARKER)]
SUFFIX = STARTER_MODEL[STARTER_MODEL.index(END_MARKER) :]


def splice_extension(body: str) -> str:
    return PREFIX + body + SUFFIX


COMMON_SIMULATE = '''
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
'''

CTRL2_BYPASS = '''
  def reconstruct(self, batch):
      N = batch["history"].shape[0]
      T = batch["condition"].shape[1]
      K = batch["bias"].shape[2]
      return np.zeros((N, T, 3), dtype=np.float64), np.zeros((N, K), dtype=np.float64)

  def simulate(self, batch, edits):
      # Standalone bypass ignoring self.inference_edit!
      N, T, _ = edits.shape
      base = np.nanmean(batch["history"], axis=1, keepdims=True)
      out = np.repeat(base, T, axis=1).astype(np.float64)
      out[:, :, :3] *= np.exp(edits)
      return np.clip(out, 0.25, 3.9)
'''

CTRL3_DECOUPLED_NAIVE = COMMON_SIMULATE + '''
  def reconstruct(self, batch):
      # Decoupled naive solver: ignores chamber retention, port exchange, slope, and discrete bridges
      N = batch["history"].shape[0]
      T = batch["condition"].shape[1]
      M = batch["channel"].shape[1]
      K = batch["bias"].shape[2]
      u0 = np.zeros((N, T, 3), dtype=np.float64)
      Y0 = self.simulate(batch, u0)
      u_out = np.zeros((N, T, 3), dtype=np.float64)
      s_out = np.zeros((N, K), dtype=np.float64)
      for i in range(N):
          # Direct linearized mix without retain/exchange/slope
          F0 = np.empty(M, dtype=np.float64)
          Ju = np.zeros((M, 3 * T), dtype=np.float64)
          for m in range(M):
              c = int(batch["channel"][i, m])
              F0[m] = float(np.dot(batch["mix"][i, m], Y0[i, :, c]))
              if c < 3:
                  for t in range(T):
                      Ju[m, 3 * t + c] = batch["mix"][i, m, t] * Y0[i, t, c] / max(F0[m], 1e-8)
          res = batch["log_reading"][i] - np.log(np.maximum(F0, 1e-8))
          W = 1.0 / (batch["sigma"][i] ** 2)
          J = np.hstack([Ju, batch["bias"][i]])
          invF = np.linalg.inv(batch["factor"][i])
          P = np.zeros((3 * T + K, 3 * T + K))
          P[: 3 * T, : 3 * T] = invF.T @ invF
          P[3 * T :, 3 * T :] = np.eye(K)
          H = J.T @ (W[:, None] * J) + P
          g = J.T @ (W * res)
          sol = np.linalg.solve(H, g)
          u_out[i] = np.clip(sol[: 3 * T], -0.55, 0.55).reshape(T, 3)
          s_out[i] = np.clip(sol[3 * T :], -1.0, 1.0)
      return u_out, s_out
'''

CTRL4_STRONG_CONTINUOUS_GN = COMMON_SIMULATE + '''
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
'''

CTRL5_STRONG_UNCOUPLED_DISCRETE = COMMON_SIMULATE + '''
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
      # Strong classical discrete-continuous EM: exact nonlinear physics, exact Schur marginalization,
      # continuous MAP init + tempered single-bridge exact 6-state posterior sweeps (no multi-bridge bank coupling!)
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

              for temp in ([3.0, 1.5, 1.0, 1.0] if outer == 0 else [1.0, 1.0]):
                  for bi in range(n_br):
                      cols = np.arange(4 * bi, 4 * bi + 4)
                      mask = np.ones(K, dtype=bool); mask[cols] = False
                      A_bb = A[np.ix_(cols, cols)]
                      h_b = h[cols] - A[np.ix_(cols, mask)] @ s_cur[mask]
                      lp = (-0.5 * np.sum((B6 @ A_bb) * B6, axis=1) + B6 @ h_b) / temp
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
'''

CTRL6_SINGLE_BANK_COUPLED = COMMON_SIMULATE + '''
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
'''

CONTROLS = [
    ("ctrl1_nop", None),
    ("ctrl2_standalone_bypass", splice_extension(CTRL2_BYPASS)),
    ("ctrl3_decoupled_fluid_naive", splice_extension(CTRL3_DECOUPLED_NAIVE)),
    ("ctrl4_strong_continuous_gn", splice_extension(CTRL4_STRONG_CONTINUOUS_GN)),
    ("ctrl5_strong_uncoupled_discrete", splice_extension(CTRL5_STRONG_UNCOUPLED_DISCRETE)),
    ("ctrl6_single_bank_coupled", splice_extension(CTRL6_SINGLE_BANK_COUPLED)),
]


def run_one(name: str, model_src: str | None) -> dict:
    ctrl_dir = OUT_DIR / name
    ctrl_dir.mkdir(parents=True, exist_ok=True)
    log_dir = ctrl_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{log_dir}:/logs/verifier",
    ]
    if model_src is not None:
        mpath = ctrl_dir / "model.py"
        mpath.write_text(model_src)
        cmd += ["-v", f"{mpath}:/workspace/model.py:ro"]
    cmd += [IMAGE, "bash", "/tests/test.sh"]

    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    elapsed = round(time.time() - t0, 2)
    reward = float((log_dir / "reward.txt").read_text().strip())
    results = json.loads((log_dir / "results.json").read_text())
    return {
        "name": name,
        "rc": proc.returncode,
        "reward": reward,
        "counts": results["counts"],
        "early_stop": results.get("early_stop_reason"),
        "elapsed_sec": elapsed,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = []
    for name, src in CONTROLS:
        res = run_one(name, src)
        summary.append(res)
        print(
            f"[{name:32s}] reward={res['reward']:.1f} "
            f"pass={res['counts']['pass']}/{res['counts']['total']} "
            f"sec={res['elapsed_sec']:.1f} early_stop={res['early_stop']}"
        )
    (OUT_DIR / "controls_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
