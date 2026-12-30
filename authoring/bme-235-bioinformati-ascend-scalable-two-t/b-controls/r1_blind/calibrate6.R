# Calibration v6: final parameter verification for hidden generator (N=60/regime)
source("/work/engine.R")

lines_c4 <- readLines("/cal/calibrate4.R")
eval(parse(text = lines_c4[1:(grep("^gen_system <-", lines_c4)[1] - 1)]))
eval(parse(text = lines_c4[(grep("^prep_all <-", lines_c4)[1]):(grep("^sink_invariance_score <-", lines_c4)[1] - 1)]))
lines_v3 <- readLines("/cal/test_v3.R")
eval(parse(text = lines_v3[(grep("^root_invariance_score <-", lines_v3)[1]):(grep("^N_cal <-", lines_v3)[1] - 1)]))
lines_c5 <- readLines("/cal/calibrate5.R")
eval(parse(text = lines_c5[(grep("^arrange_homo_full <-", lines_c5)[1]):(grep("^N_cal <-", lines_c5)[1] - 1)]))

gen_system_final <- function(regime, seed_id) {
  set.seed(seed_id)
  if (regime == "R1") {
    # Ceilings: anc=0.114, ind=0.188, dir=0.387, xlag=0.257, prop=0.338
    K <- sample(3:5, 1); d <- sample(6:10, 1); p <- sample(12:24, 1)
    n_vec <- sample(36:66, K, replace = TRUE)
    z_dag_prob <- 0.15; z_coef_range <- c(0.35, 0.68)
    a_mag <- c(0.38, 0.76); a_n2_prob <- 0.52; a_n1_prob <- 0.36
    b_deg_probs <- c(0.14, 0.48, 0.27, 0.11)
    b_mag <- c(0.35, 0.74)
    h_rho <- runif(1, 0.25, 0.48)
    l_diag <- c(0.42, 0.78)
    l_off_prob <- 0.74; l_off_mag <- c(0.35, 0.66)
    l_rev_prob <- 0.34; l_dup_prob <- 0.26
    gain_lo <- 0.22; gain_hi <- 1.48
    sig_lo <- 0.23; sig_hi <- 1.35
    cancel_prob <- 0.18
    force_gain_contrast <- TRUE
  } else if (regime == "R2") {
    # Ceilings: anc=0.123, ind=0.188, dir=0.380, xlag=0.250, prop=0.334
    K <- sample(3:5, 1); d <- sample(6:10, 1); p <- sample(16:30, 1)
    n_vec <- sample(36:66, K, replace = TRUE)
    z_dag_prob <- 0.28; z_coef_range <- c(0.45, 0.80)
    a_mag <- c(0.36, 0.76); a_n2_prob <- 0.60; a_n1_prob <- 0.30
    b_deg_probs <- c(0.12, 0.44, 0.30, 0.14)
    b_mag <- c(0.35, 0.76)
    h_rho <- runif(1, 0.18, 0.42)
    l_diag <- c(0.45, 0.80)
    l_off_prob <- 0.74; l_off_mag <- c(0.38, 0.68)
    l_rev_prob <- 0.35; l_dup_prob <- 0.25
    gain_lo <- 0.24; gain_hi <- 1.45
    sig_lo <- 0.22; sig_hi <- 1.28
    cancel_prob <- 0.45
    force_gain_contrast <- TRUE
  } else if (regime == "R3") {
    # Ceilings: anc=0.143, ind=0.183, dir=0.367, xlag=0.377, prop=0.461
    K <- sample(3:5, 1); d <- sample(6:9, 1); p <- sample(12:22, 1)
    n_vec <- sample(28:54, K, replace = TRUE)
    z_dag_prob <- 0.18; z_coef_range <- c(0.35, 0.68)
    a_mag <- c(0.32, 0.68); a_n2_prob <- 0.25; a_n1_prob <- 0.40
    b_deg_probs <- c(0.14, 0.48, 0.28, 0.10)
    b_mag <- c(0.35, 0.74)
    h_rho <- runif(1, 0.60, 0.80)
    l_diag <- c(0.58, 0.88)
    l_off_prob <- 0.85; l_off_mag <- c(0.33, 0.63)
    l_rev_prob <- 0.58; l_dup_prob <- 0.28
    gain_lo <- 0.48; gain_hi <- 1.48
    sig_lo <- 0.26; sig_hi <- 1.38
    cancel_prob <- 0.25
    force_gain_contrast <- FALSE
  } else {
    # R4 Ceilings: anc=0.082, ind=0.166, dir=0.404, xlag=0.275, prop=0.358
    K <- sample(4:5, 1); d <- sample(10:14, 1); p <- sample(22:46, 1)
    n_vec <- sample(38:68, K, replace = TRUE)
    z_dag_prob <- 0.08; z_coef_range <- c(0.25, 0.52)
    a_mag <- c(0.48, 0.88); a_n2_prob <- 0.65; a_n1_prob <- 0.32
    b_deg_probs <- c(0.10, 0.56, 0.26, 0.08)
    b_mag <- c(0.38, 0.76)
    h_rho <- runif(1, 0.22, 0.48)
    l_diag <- c(0.42, 0.78)
    l_off_prob <- 0.72; l_off_mag <- c(0.34, 0.66)
    l_rev_prob <- 0.26; l_dup_prob <- 0.26
    gain_lo <- 0.20; gain_hi <- 1.50
    sig_lo <- 0.26; sig_hi <- 1.55
    cancel_prob <- 0.12
    force_gain_contrast <- TRUE
  }

  perm <- sample.int(d)
  B_ord <- matrix(0, d, d)
  for (j in 2:d) {
    max_in <- min(3L, j - 1L)
    deg <- sample(0:max_in, 1, prob = b_deg_probs[1:(max_in + 1L)])
    if (j <= 3L && deg == 0L) deg <- 1L
    if (deg > 0L) {
      pars <- sample(seq_len(j - 1L), deg)
      vals <- sample(c(-1, 1), deg, replace = TRUE) * runif(deg, b_mag[1], b_mag[2])
      if (deg >= 2L && runif(1) < cancel_prob) {
        p_sorted <- sort(pars); u <- p_sorted[1]; v <- p_sorted[2]
        if (B_ord[u, v] != 0) {
          vals[which(pars == u)] <- -sign(B_ord[u, v] * vals[which(pars == v)]) * runif(1, b_mag[1], b_mag[2])
        }
      }
      B_ord[pars, j] <- vals
    }
  }
  if (sum(reach_sets(B_ord)$I) == 0L) {
    B_ord[1, 2] <- sample(c(-1, 1), 1) * runif(1, b_mag[1], b_mag[2])
    B_ord[2, 3] <- sample(c(-1, 1), 1) * runif(1, b_mag[1], b_mag[2])
    B_ord[1, 3] <- 0
  }
  B <- matrix(0, d, d); B[perm, perm] <- B_ord

  A <- matrix(0, p, d)
  shared_pool <- if (regime == "R2") sample.int(p, max(4L, floor(p / 3))) else integer(0)
  for (j in seq_len(d)) {
    u <- runif(1)
    k_z <- if (u < a_n2_prob) 2L else if (u < a_n2_prob + a_n1_prob) 1L else 0L
    if (k_z > 0L) {
      z_idx <- if (regime == "R2" && runif(1) < 0.60) sample(shared_pool, min(k_z, length(shared_pool))) else sample.int(p, k_z)
      A[z_idx, j] <- sample(c(-1, 1), length(z_idx), replace = TRUE) * runif(length(z_idx), a_mag[1], a_mag[2])
    }
  }

  L <- diag(runif(d, l_diag[1], l_diag[2]), d)
  for (j in seq_len(d)) {
    if (runif(1) < l_off_prob) {
      children_j <- which(B[j, ] != 0); parents_j <- which(B[, j] != 0)
      u <- runif(1); sgn <- sample(c(-1, 1), 1)
      if (u < l_rev_prob && length(children_j) > 0L) {
        src <- children_j[sample.int(length(children_j), 1)]
        sgn <- -sign(B[j, src]) * sample(c(1, -1), 1, prob = c(0.7, 0.3))
      } else if (u < l_rev_prob + l_dup_prob && length(parents_j) > 0L) {
        src <- parents_j[sample.int(length(parents_j), 1)]
        sgn <- -sign(B[src, j]) * sample(c(1, -1), 1, prob = c(0.65, 0.35))
      } else {
        others <- setdiff(seq_len(d), j); src <- others[sample.int(length(others), 1)]
      }
      L[src, j] <- sgn * runif(1, l_off_mag[1], l_off_mag[2])
    }
  }
  if (sum(L != 0) - d == 0L) L[1, 2] <- 0.45

  Gz <- matrix(0, p, p)
  for (j in 2:p) {
    cands <- seq_len(j - 1L)
    k_par <- min(sum(runif(length(cands)) < z_dag_prob), 3L)
    if (k_par > 0L) {
      pars <- sample(cands, k_par)
      Gz[pars, j] <- sample(c(-1, 1), k_par, replace = TRUE) * runif(k_par, z_coef_range[1], z_coef_range[2])
    }
  }
  Iz_inv <- solve(diag(p) - Gz)

  idx_h <- sample.int(d)
  Sigma_H <- outer(idx_h, idx_h, function(a, b) h_rho ^ abs(a - b))
  if (regime == "R3") Sigma_H <- 0.55 * Sigma_H + 0.45 * (matrix(h_rho, d, d) + diag(1 - h_rho, d))
  chol_H <- chol(Sigma_H)

  xlabs <- paste0("x", seq_len(d)); zlabs <- paste0("z", seq_len(p))
  dimnames(B) <- list(xlabs, xlabs); dimnames(L) <- list(xlabs, xlabs)

  gain_mat <- matrix(runif(K * d, gain_lo, gain_hi), K, d)
  sig_mat <- matrix(exp(runif(K * d, log(sig_lo), log(sig_hi))), K, d)
  for (j in seq_len(d)) {
    if (force_gain_contrast) {
      pick <- sample.int(K, 2)
      gain_mat[pick[1], j] <- runif(1, gain_lo, gain_lo + 0.14)
      gain_mat[pick[2], j] <- runif(1, gain_hi - 0.18, gain_hi)
    }
    spick <- sample.int(K, 2)
    sig_mat[spick[1], j] <- runif(1, sig_lo, sig_lo * 1.35)
    sig_mat[spick[2], j] <- runif(1, sig_hi * 0.80, sig_hi)
  }

  panels <- vector("list", K); gains <- vector("list", K); Id <- diag(d)
  for (g in seq_len(K)) {
    ng <- n_vec[g]
    H0 <- matrix(rnorm(ng * d), ng, d) %*% chol_H
    Z_raw <- matrix(rnorm(ng * p), ng, p) %*% Iz_inv
    Z0 <- scale(Z_raw, center = TRUE, scale = TRUE)
    attr(Z0, "scaled:center") <- NULL; attr(Z0, "scaled:scale") <- NULL
    dg <- gain_mat[g, ]; Dg <- diag(dg, d)
    E <- matrix(rnorm(ng * d), ng, d) * rep(sig_mat[g, ], each = ng)
    X0 <- (Z0 %*% A + H0 %*% L) %*% Dg %*% solve(Id - B %*% Dg) + E %*% solve(Id - B %*% Dg)
    H <- sweep(H0, 2, rnorm(d, 0, 2), "+")
    Z <- sweep(Z0, 2, rnorm(p, 0, 2), "+")
    X <- sweep(X0, 2, rnorm(d, 0, 2), "+")
    y <- cbind(Z, X); colnames(y) <- c(zlabs, xlabs); colnames(H) <- xlabs
    attr(y, "prior") <- H; attr(y, "gain") <- setNames(dg, xlabs)
    panels[[g]] <- y; gains[[g]] <- dg
  }
  list(panels = panels, B = B, L = L, A = A, gains = gains)
}

# Quick check of R1 and R4 only (40 systems each -> ~120s)
ceilings <- list(
  R1 = c(anc = 0.114, ind = 0.188, dir = 0.387, xlag=0.257, prop=0.338),
  R4 = c(anc = 0.082, ind = 0.166, dir = 0.404, xlag=0.275, prop=0.358)
)
for (rg in c("R1", "R4")) {
  N_cal <- 40L
  trues <- vector("list", N_cal); po <- ps1 <- vector("list", N_cal)
  t0 <- proc.time()[3]
  for (m in seq_len(N_cal)) {
    sys <- gen_system_final(rg, match(rg, c("R1","R2","R3","R4")) * 10000L + m)
    trues[[m]] <- sys
    r <- infer(sys$panels, arrange_opt_v3, estimate_v3); po[[m]] <- list(P=r, Q=attr(r,"lag"))
    r <- infer(sys$panels, arrange_homo_full, estimate_homo_full); ps1[[m]] <- list(P=r, Q=attr(r,"lag"))
  }
  cl <- ceilings[[rg]]
  cat(sprintf("\n=== %s (N=%d, %.1fs) ===\n", rg, N_cal, proc.time()[3] - t0))
  for (nm in c("Opt_v3", "S1_homo")) {
    mp <- eval_group(switch(nm, Opt_v3=po, S1_homo=ps1), trues)
    cat(sprintf("%-8s: anc=%.4f(%.2f) ind=%.4f(%.2f) dir=%.4f(%.2f) xlag=%.4f(%.2f) prop=%.4f(%.2f)\n",
        nm, mp[1], mp[1]/cl[1], mp[2], mp[2]/cl[2], mp[3], mp[3]/cl[3], mp[4], mp[4]/cl[4], mp[5], mp[5]/cl[5]))
  }
}
