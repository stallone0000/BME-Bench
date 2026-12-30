#include <R.h>
#include <Rinternals.h>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstring>

static bool solve_sym(int m, double* A, double* b, double* x) {
  double L[64];
  for (int i = 0; i < m * m; ++i) L[i] = 0.0;
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j <= i; ++j) {
      double s = A[i * m + j];
      for (int k = 0; k < j; ++k) s -= L[i * m + k] * L[j * m + k];
      if (i == j) {
        if (s <= 1e-12) return false;
        L[i * m + j] = std::sqrt(s);
      } else {
        L[i * m + j] = s / L[j * m + j];
      }
    }
  }
  double y[8];
  for (int i = 0; i < m; ++i) {
    double s = b[i];
    for (int k = 0; k < i; ++k) s -= L[i * m + k] * y[k];
    y[i] = s / L[i * m + i];
  }
  for (int i = m - 1; i >= 0; --i) {
    double s = y[i];
    for (int k = i + 1; k < m; ++k) s -= L[k * m + i] * x[k];
    x[i] = s / L[i * m + i];
  }
  return true;
}

static double score_subset(
    int K, int M, const double* S_all, const double* n_vec,
    int target, const int* pa, int m, int mode, double pen_per_param,
    double* beta_out) {
  double N = 0.0;
  for (int k = 0; k < K; ++k) N += n_vec[k];

  if (m == 0) {
    double nll = 0.0;
    if (mode == 1) {
      for (int k = 0; k < K; ++k) {
        double rss = S_all[k * M * M + target * M + target];
        nll += 0.5 * n_vec[k] * std::log(std::max(rss / n_vec[k], 1e-10));
      }
    } else {
      double rss = 0.0;
      for (int k = 0; k < K; ++k) rss += S_all[k * M * M + target * M + target];
      nll = 0.5 * N * std::log(std::max(rss / N, 1e-10));
    }
    return nll;
  }

  double A[36], rhs[6], beta[6];
  std::memset(A, 0, sizeof(double) * m * m);
  std::memset(rhs, 0, sizeof(double) * m);
  for (int k = 0; k < K; ++k) {
    const double* Sk = S_all + k * M * M;
    for (int a = 0; a < m; ++a) {
      rhs[a] += Sk[target * M + pa[a]];
      for (int b = 0; b < m; ++b) A[a * m + b] += Sk[pa[b] * M + pa[a]];
    }
  }
  for (int a = 0; a < m; ++a) A[a * m + a] += 1e-8;
  if (!solve_sym(m, A, rhs, beta)) return 1e18;

  if (mode == 0) {
    double rss = 0.0;
    for (int k = 0; k < K; ++k) {
      const double* Sk = S_all + k * M * M;
      double r = Sk[target * M + target];
      for (int a = 0; a < m; ++a) r -= 2.0 * beta[a] * Sk[target * M + pa[a]];
      for (int a = 0; a < m; ++a)
        for (int b = 0; b < m; ++b)
          r += beta[a] * beta[b] * Sk[pa[b] * M + pa[a]];
      rss += std::max(r, 1e-10);
    }
    if (beta_out) std::memcpy(beta_out, beta, sizeof(double) * m);
    return 0.5 * N * std::log(std::max(rss / N, 1e-10)) + pen_per_param * m;
  }

  double prev_nll = 1e30, best_nll = 1e30, best_beta[6];
  std::memcpy(best_beta, beta, sizeof(double) * m);
  for (int it = 0; it < 12; ++it) {
    double nll = 0.0, w[8];
    for (int k = 0; k < K; ++k) {
      const double* Sk = S_all + k * M * M;
      double r = Sk[target * M + target];
      for (int a = 0; a < m; ++a) r -= 2.0 * beta[a] * Sk[target * M + pa[a]];
      for (int a = 0; a < m; ++a)
        for (int b = 0; b < m; ++b)
          r += beta[a] * beta[b] * Sk[pa[b] * M + pa[a]];
      double v = std::max(r / n_vec[k], 1e-8);
      nll += 0.5 * n_vec[k] * std::log(v);
      w[k] = 1.0 / v;
    }
    if (nll < best_nll) {
      best_nll = nll;
      std::memcpy(best_beta, beta, sizeof(double) * m);
    }
    if (std::fabs(prev_nll - nll) < 1e-6) break;
    prev_nll = nll;

    std::memset(A, 0, sizeof(double) * m * m);
    std::memset(rhs, 0, sizeof(double) * m);
    for (int k = 0; k < K; ++k) {
      const double* Sk = S_all + k * M * M;
      double wk = w[k];
      for (int a = 0; a < m; ++a) {
        rhs[a] += wk * Sk[target * M + pa[a]];
        for (int b = 0; b < m; ++b) A[a * m + b] += wk * Sk[pa[b] * M + pa[a]];
      }
    }
    for (int a = 0; a < m; ++a) A[a * m + a] += 1e-8;
    double next_beta[6];
    if (!solve_sym(m, A, rhs, next_beta)) break;
    std::memcpy(beta, next_beta, sizeof(double) * m);
  }
  if (beta_out) std::memcpy(beta_out, best_beta, sizeof(double) * m);
  return best_nll + pen_per_param * m;
}

extern "C" SEXP best_parents_ctrl(
    SEXP S_all_s, SEXP n_vec_s, SEXP M_s, SEXP target_s,
    SEXP z_cand_s, SEXP x_cand_s, SEXP max_z_s, SEXP max_x_s,
    SEXP mode_s, SEXP pen_s) {
  int K = LENGTH(n_vec_s);
  int M = INTEGER(M_s)[0];
  int target = INTEGER(target_s)[0] - 1;
  int nz = LENGTH(z_cand_s);
  int nx = LENGTH(x_cand_s);
  int max_z = std::min(INTEGER(max_z_s)[0], nz);
  int max_x = std::min(INTEGER(max_x_s)[0], nx);
  int mode = INTEGER(mode_s)[0];
  double pen = REAL(pen_s)[0];
  const double* S_all = REAL(S_all_s);
  const double* n_vec = REAL(n_vec_s);
  const int* zc = INTEGER(z_cand_s);
  const int* xc = INTEGER(x_cand_s);

  std::vector<std::vector<int>> z_subs;
  z_subs.push_back({});
  if (max_z >= 1) for (int i = 0; i < nz; ++i) z_subs.push_back({zc[i] - 1});
  if (max_z >= 2)
    for (int i = 0; i < nz; ++i)
      for (int j = i + 1; j < nz; ++j)
        z_subs.push_back({zc[i] - 1, zc[j] - 1});

  std::vector<std::vector<int>> x_subs;
  x_subs.push_back({});
  if (max_x >= 1) for (int i = 0; i < nx; ++i) x_subs.push_back({xc[i] - 1});
  if (max_x >= 2)
    for (int i = 0; i < nx; ++i)
      for (int j = i + 1; j < nx; ++j)
        x_subs.push_back({xc[i] - 1, xc[j] - 1});
  if (max_x >= 3)
    for (int i = 0; i < nx; ++i)
      for (int j = i + 1; j < nx; ++j)
        for (int l = j + 1; l < nx; ++l)
          x_subs.push_back({xc[i] - 1, xc[j] - 1, xc[l] - 1});

  double best_sc = 1e30;
  int best_pa[6], best_m = 0, pa[6];
  double best_beta[6], beta[6];

  for (const auto& zs : z_subs) {
    for (const auto& xs : x_subs) {
      int m = 0;
      for (int v : zs) pa[m++] = v;
      for (int v : xs) pa[m++] = v;
      double sc = score_subset(K, M, S_all, n_vec, target, pa, m, mode, pen, beta);
      if (sc < best_sc) {
        best_sc = sc;
        best_m = m;
        for (int i = 0; i < m; ++i) {
          best_pa[i] = pa[i] + 1;
          best_beta[i] = beta[i];
        }
      }
    }
  }

  SEXP res = PROTECT(allocVector(VECSXP, 3));
  SEXP sc_s = PROTECT(ScalarReal(best_sc));
  SEXP pa_s = PROTECT(allocVector(INTSXP, best_m));
  SEXP be_s = PROTECT(allocVector(REALSXP, best_m));
  for (int i = 0; i < best_m; ++i) {
    INTEGER(pa_s)[i] = best_pa[i];
    REAL(be_s)[i] = best_beta[i];
  }
  SET_VECTOR_ELT(res, 0, sc_s);
  SET_VECTOR_ELT(res, 1, pa_s);
  SET_VECTOR_ELT(res, 2, be_s);
  UNPROTECT(4);
  return res;
}
