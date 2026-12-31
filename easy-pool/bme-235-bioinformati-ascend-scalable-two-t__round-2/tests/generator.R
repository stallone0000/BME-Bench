# Independent hidden test suite generator strictly from CONTRACT.md

reach_sets <- function(W) {
  d <- nrow(W)
  A <- (W != 0) * 1L
  diag(A) <- 0L
  R <- A
  P <- A
  if (d > 2L) {
    for (k in 2:(d - 1L)) {
      P <- (P %*% A > 0L) * 1L
      R <- ((R + P) > 0L) * 1L
    }
  }
  diag(R) <- 0L
  list(A = (R > 0L), I = (R > 0L) & (A == 0L))
}

# Build panels from structural parameters (A, B, L, Gz, chol_H, gain_mat, sig_mat, n_vec, offset_sd)
simulate_panels <- function(A, B, L, Iz_inv, chol_H, gain_mat, sig_mat, n_vec, offset_sd = 2.0, return_panels = TRUE) {
  p <- nrow(A); d <- nrow(B); K <- length(n_vec)
  xlabs <- paste0("x", seq_len(d))
  zlabs <- paste0("z", seq_len(p))
  dimnames(B) <- list(xlabs, xlabs)
  dimnames(L) <- list(xlabs, xlabs)
  gains <- lapply(seq_len(K), function(g) as.numeric(gain_mat[g, ]))
  if (!return_panels) {
    return(list(B = B, L = L, gains = gains, d = d, p = p, K = K))
  }
  Id <- diag(d)
  panels <- vector("list", K)
  for (g in seq_len(K)) {
    ng <- n_vec[g]
    H0 <- matrix(rnorm(ng * d), ng, d) %*% chol_H
    Z_raw <- matrix(rnorm(ng * p), ng, p) %*% Iz_inv
    Z0 <- scale(Z_raw, center = TRUE, scale = TRUE)
    attr(Z0, "scaled:center") <- NULL
    attr(Z0, "scaled:scale") <- NULL
    dg <- gain_mat[g, ]
    Dg <- diag(dg, d)
    invM <- solve(Id - B %*% Dg)
    E <- matrix(rnorm(ng * d), ng, d) * rep(sig_mat[g, ], each = ng)
    X0 <- (Z0 %*% A + H0 %*% L) %*% Dg %*% invM + E %*% invM

    H <- sweep(H0, 2, rnorm(d, 0, offset_sd), "+")
    Z <- sweep(Z0, 2, rnorm(p, 0, offset_sd), "+")
    X <- sweep(X0, 2, rnorm(d, 0, offset_sd), "+")

    y <- cbind(Z, X)
    storage.mode(y) <- "double"
    storage.mode(H) <- "double"
    colnames(y) <- c(zlabs, xlabs)
    colnames(H) <- xlabs
    attr(y, "prior") <- H
    attr(y, "gain") <- setNames(as.double(dg), xlabs)
    panels[[g]] <- y
  }
  list(panels = panels, B = B, L = L, gains = gains, d = d, p = p, K = K)
}

# 12 Interface-Only Adversarial Boundary Systems strictly within CONTRACT.md bounds
gen_boundary_system <- function(idx, return_panels = TRUE) {
  set.seed(900000L + idx * 137L)
  make_Z_inv <- function(p, prob = 0.15, mag = c(0.3, 0.6)) {
    Gz <- matrix(0, p, p)
    for (j in 2:p) {
      cands <- seq_len(j - 1L)
      kp <- min(sum(runif(length(cands)) < prob), 3L)
      if (kp > 0L) {
        pars <- sample(cands, kp)
        Gz[pars, j] <- sample(c(-1, 1), kp, replace = TRUE) * runif(kp, mag[1], mag[2])
      }
    }
    solve(diag(p) - Gz)
  }
  make_cholH <- function(d, rho = 0.3) {
    idx_h <- sample.int(d)
    S <- outer(idx_h, idx_h, function(a, b) rho ^ abs(a - b))
    chol(S)
  }

  offset_sd <- 2.0
  if (idx == 1L) {
    # Min dims: K=3, d=4, p=6, n=24; empty B (all zero), diagonal-only L, unit gains
    K <- 3L; d <- 4L; p <- 6L; n_vec <- rep(24L, K)
    A <- matrix(0, p, d); A[1, 1] <- 0.6; A[2, 2] <- -0.7; A[3, 3] <- 0.5; A[4, 4] <- -0.6
    B <- matrix(0, d, d)
    L <- diag(c(0.5, 0.6, 0.7, 0.5), d)
    gain_mat <- matrix(1.0, K, d)
    sig_mat <- matrix(0.5, K, d)
    Iz_inv <- diag(p); chol_H <- make_cholH(d, 0.1)
  } else if (idx == 2L) {
    # Max dims: K=5, d=14, p=48, n=96; max in-degree 3 on B, extreme gains 0.2 and 1.5
    K <- 5L; d <- 14L; p <- 48L; n_vec <- rep(96L, K)
    perm <- sample.int(d)
    Bo <- matrix(0, d, d)
    for (j in 2:d) {
      pars <- sample(seq_len(j - 1L), min(3L, j - 1L))
      Bo[pars, j] <- sample(c(-1, 1), length(pars), replace = TRUE) * runif(length(pars), 0.35, 0.70)
    }
    B <- matrix(0, d, d); B[perm, perm] <- Bo
    A <- matrix(0, p, d)
    for (j in seq_len(d)) A[sample.int(p, 2L), j] <- sample(c(-1, 1), 2L, replace = TRUE) * runif(2L, 0.4, 0.8)
    L <- diag(runif(d, 0.45, 0.8), d)
    for (j in seq_len(d)) L[sample(setdiff(seq_len(d), j), 1L), j] <- sample(c(-1, 1), 1L) * runif(1L, 0.35, 0.65)
    gain_mat <- matrix(sample(c(0.2, 1.5), K * d, replace = TRUE), K, d)
    sig_mat <- matrix(runif(K * d, 0.25, 1.3), K, d)
    Iz_inv <- make_Z_inv(p, 0.1, c(0.25, 0.5)); chol_H <- make_cholH(d, 0.4)
  } else if (idx == 3L) {
    # Minimum gain boundary (0.2 everywhere) + massive additive offsets (+/- 1000)
    K <- 3L; d <- 6L; p <- 10L; n_vec <- c(36L, 42L, 48L)
    B <- matrix(0, d, d); B[1, 2] <- 0.7; B[2, 3] <- -0.6; B[3, 4] <- 0.8; B[4, 5] <- -0.5; B[5, 6] <- 0.6
    A <- matrix(0, p, d); for (j in seq_len(d)) A[j, j] <- 0.75
    L <- diag(0.6, d); L[2, 1] <- -0.5; L[4, 3] <- 0.45
    gain_mat <- matrix(0.2, K, d)
    sig_mat <- matrix(0.35, K, d)
    Iz_inv <- make_Z_inv(p, 0.15); chol_H <- make_cholH(d, 0.35)
    offset_sd <- 1000.0
  } else if (idx == 4L) {
    # Maximum gain boundary (1.5 everywhere) + large signed B/L near [-1.4, 1.4]
    K <- 4L; d <- 6L; p <- 12L; n_vec <- c(40L, 44L, 48L, 52L)
    B <- matrix(0, d, d); B[1, 2] <- 1.2; B[2, 3] <- -1.1; B[1, 4] <- -0.9; B[4, 5] <- 1.3; B[3, 6] <- 0.9; B[5, 6] <- -1.0
    A <- matrix(0, p, d); for (j in seq_len(d)) A[c(j, j + 1L), j] <- c(0.8, -0.7)
    L <- diag(0.85, d); L[6, 1] <- -0.9; L[3, 2] <- 0.8
    gain_mat <- matrix(1.5, K, d)
    sig_mat <- matrix(0.6, K, d)
    Iz_inv <- make_Z_inv(p, 0.1); chol_H <- make_cholH(d, 0.3)
  } else if (idx == 5L) {
    # Exact sign-cancelling diamond/feedforward triangle
    K <- 4L; d <- 5L; p <- 10L; n_vec <- rep(50L, K)
    B <- matrix(0, d, d); B[1, 2] <- 0.8; B[2, 3] <- 0.8; B[1, 3] <- -0.64; B[3, 4] <- 0.7; B[4, 5] <- -0.7
    A <- matrix(0, p, d); for (j in seq_len(d)) A[j, j] <- 0.8
    L <- diag(0.6, d); L[3, 1] <- 0.5; L[5, 2] <- -0.45
    gain_mat <- rbind(c(1.0, 1.0, 1.0, 0.5, 1.2), c(0.4, 1.4, 0.8, 1.3, 0.4), c(1.3, 0.3, 1.2, 0.7, 1.1), c(0.8, 0.9, 0.4, 1.4, 0.6))
    sig_mat <- matrix(runif(K * d, 0.3, 0.9), K, d)
    Iz_inv <- diag(p); chol_H <- make_cholH(d, 0.25)
  } else if (idx == 6L) {
    # Pure delayed 4-cycle reversing instantaneous cascade
    K <- 3L; d <- 4L; p <- 8L; n_vec <- c(48L, 52L, 56L)
    B <- matrix(0, d, d); B[1, 2] <- 0.7; B[2, 3] <- 0.7; B[3, 4] <- 0.7
    A <- matrix(0, p, d); for (j in seq_len(d)) A[j, j] <- 0.65
    L <- diag(0.7, d); L[2, 1] <- -0.6; L[3, 2] <- -0.6; L[4, 3] <- -0.6; L[1, 4] <- 0.6
    gain_mat <- rbind(c(0.3, 1.4, 0.5, 1.2), c(1.3, 0.4, 1.4, 0.3), c(0.8, 0.9, 0.4, 1.3))
    sig_mat <- matrix(runif(K * d, 0.3, 1.0), K, d)
    Iz_inv <- make_Z_inv(p, 0.15); chol_H <- make_cholH(d, 0.5)
  } else if (idx == 7L) {
    # Zero A matrix (no Z->X edges at all -> empty/spurious seed!)
    K <- 4L; d <- 6L; p <- 10L; n_vec <- rep(48L, K)
    B <- matrix(0, d, d); B[1, 2] <- 0.7; B[2, 3] <- -0.6; B[2, 4] <- 0.6; B[3, 5] <- 0.7; B[4, 6] <- -0.7
    A <- matrix(0, p, d)
    L <- diag(0.75, d); L[5, 1] <- -0.45; L[6, 2] <- 0.5
    gain_mat <- matrix(runif(K * d, 0.25, 1.45), K, d)
    sig_mat <- matrix(runif(K * d, 0.3, 0.9), K, d)
    Iz_inv <- make_Z_inv(p, 0.2); chol_H <- make_cholH(d, 0.3)
  } else if (idx == 8L) {
    # Extreme 10,000x heteroscedasticity (sig 0.05 vs 5.0)
    K <- 3L; d <- 7L; p <- 14L; n_vec <- c(50L, 50L, 50L)
    B <- matrix(0, d, d); for (j in 2:d) B[j - 1L, j] <- sample(c(-1, 1), 1) * 0.65
    A <- matrix(0, p, d); for (j in seq_len(d)) A[j, j] <- 0.7
    L <- diag(0.6, d); L[3, 1] <- 0.5; L[6, 4] <- -0.5
    gain_mat <- matrix(runif(K * d, 0.3, 1.4), K, d)
    sig_mat <- rbind(rep(0.05, d), rep(5.0, d), rep(0.25, d))
    Iz_inv <- diag(p); chol_H <- make_cholH(d, 0.35)
  } else if (idx == 9L) {
    # Unbalanced panel sizes (24, 96, 24, 96) with d=12, p=6
    K <- 4L; d <- 12L; p <- 6L; n_vec <- c(24L, 96L, 24L, 96L)
    perm <- sample.int(d); Bo <- matrix(0, d, d)
    for (j in 2:d) Bo[j - 1L, j] <- sample(c(-1, 1), 1) * 0.6
    B <- matrix(0, d, d); B[perm, perm] <- Bo
    A <- matrix(0, p, d); for (j in seq_len(d)) A[((j - 1L) %% p) + 1L, j] <- 0.6
    L <- diag(0.55, d); for (j in 2:d) L[j - 1L, j] <- -0.35
    gain_mat <- matrix(runif(K * d, 0.25, 1.45), K, d)
    sig_mat <- matrix(runif(K * d, 0.3, 1.2), K, d)
    Iz_inv <- make_Z_inv(p, 0.2); chol_H <- make_cholH(d, 0.4)
  } else if (idx == 10L) {
    # Strongly collinear Z and strongly collinear H (rho=0.92)
    K <- 4L; d <- 8L; p <- 16L; n_vec <- rep(45L, K)
    B <- matrix(0, d, d); for (j in 2:d) B[j - 1L, j] <- 0.6
    A <- matrix(0, p, d); for (j in seq_len(d)) A[c(j, j + 1L), j] <- c(0.6, -0.5)
    L <- diag(0.7, d); L[2, 1] <- -0.5; L[5, 4] <- 0.5
    gain_mat <- matrix(runif(K * d, 0.3, 1.4), K, d)
    sig_mat <- matrix(runif(K * d, 0.3, 1.0), K, d)
    Iz_inv <- make_Z_inv(p, 0.4, c(0.6, 0.88)); chol_H <- make_cholH(d, 0.92)
  } else if (idx == 11L) {
    # Tightest effective df: K=3, d=14, p=12, n=24 (n_eff = 72 - 45 + 1 = 28)
    K <- 3L; d <- 14L; p <- 12L; n_vec <- rep(24L, K)
    perm <- sample.int(d); Bo <- matrix(0, d, d)
    for (j in 2:d) Bo[j - 1L, j] <- sample(c(-1, 1), 1) * 0.55
    B <- matrix(0, d, d); B[perm, perm] <- Bo
    A <- matrix(0, p, d); for (j in seq_len(d)) A[((j - 1L) %% p) + 1L, j] <- 0.7
    L <- diag(0.6, d); L[2, 1] <- 0.4; L[14, 13] <- -0.4
    gain_mat <- matrix(runif(K * d, 0.3, 1.4), K, d)
    sig_mat <- matrix(runif(K * d, 0.3, 0.9), K, d)
    Iz_inv <- make_Z_inv(p, 0.1); chol_H <- make_cholH(d, 0.3)
  } else {
    # Reverse-sorted topological order (x14 -> x13 -> ... -> x1), K=5, d=14, p=12
    K <- 5L; d <- 14L; p <- 12L; n_vec <- rep(40L, K)
    B <- matrix(0, d, d)
    for (j in seq(d, 2L, by = -1L)) B[j, j - 1L] <- sample(c(-1, 1), 1) * runif(1, 0.45, 0.75)
    A <- matrix(0, p, d); for (j in seq_len(d)) A[((j - 1L) %% p) + 1L, j] <- 0.7
    L <- diag(0.65, d)
    for (j in 1:(d - 1L)) L[j, j + 1L] <- -0.45
    gain_mat <- matrix(runif(K * d, 0.25, 1.45), K, d)
    sig_mat <- matrix(runif(K * d, 0.25, 1.2), K, d)
    Iz_inv <- make_Z_inv(p, 0.15); chol_H <- make_cholH(d, 0.35)
  }
  simulate_panels(A, B, L, Iz_inv, chol_H, gain_mat, sig_mat, n_vec, offset_sd, return_panels)
}

# 4 Independent Hidden Regimes R1-R4 (1,000 systems each), strictly conforming to CONTRACT.md
gen_scored_system <- function(regime, idx, return_panels = TRUE) {
  rg_code <- match(regime, c("R1", "R2", "R3", "R4"))
  set.seed(1000000L * rg_code + 7919L + idx * 31L)

  if (regime == "R1") {
    # R1: Heterogeneous target gains + strong heteroscedastic noise, balanced molecular cascades
    K <- sample(3:5, 1); d <- sample(6:10, 1); p <- sample(12:24, 1)
    n_vec <- sample(34:64, K, replace = TRUE)
    z_dag_prob <- 0.15; z_coef_range <- c(0.35, 0.68)
    a_mag <- c(0.38, 0.76); a_n2_prob <- 0.52; a_n1_prob <- 0.36
    b_deg_probs <- c(0.14, 0.47, 0.28, 0.11)
    b_mag <- c(0.33, 0.73)
    h_rho <- runif(1, 0.25, 0.48)
    l_diag <- c(0.42, 0.78)
    l_off_prob <- 0.74; l_off_mag <- c(0.35, 0.66)
    l_rev_prob <- 0.34; l_dup_prob <- 0.26
    gain_lo <- 0.22; gain_hi <- 1.48
    sig_lo <- 0.23; sig_hi <- 1.40
    cancel_prob <- 0.18
    force_gain_contrast <- TRUE
  } else if (regime == "R2") {
    # R2: Upstream Z confounding (shared causes + shared Z->X) + sign-cancelling feedforward motifs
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
    sig_lo <- 0.20; sig_hi <- 1.38
    cancel_prob <- 0.45
    force_gain_contrast <- TRUE
  } else if (regime == "R3") {
    # R3: Adversarial delayed feedback (reversing/opposing/delayed cycles) + correlated H + sparse Z + compounding propagation
    K <- sample(3:5, 1); d <- sample(6:9, 1); p <- sample(12:22, 1)
    n_vec <- sample(28:54, K, replace = TRUE)
    z_dag_prob <- 0.18; z_coef_range <- c(0.35, 0.68)
    a_mag <- c(0.32, 0.68); a_n2_prob <- 0.25; a_n1_prob <- 0.40
    b_deg_probs <- c(0.14, 0.48, 0.28, 0.10)
    b_mag <- c(0.34, 0.74)
    h_rho <- runif(1, 0.60, 0.80)
    l_diag <- c(0.58, 0.88)
    l_off_prob <- 0.85; l_off_mag <- c(0.32, 0.62)
    l_rev_prob <- 0.58; l_dup_prob <- 0.28
    gain_lo <- 0.48; gain_hi <- 1.48
    sig_lo <- 0.24; sig_hi <- 1.45
    cancel_prob <- 0.25
    force_gain_contrast <- FALSE
  } else {
    # R4: High-dim scale (d=10..14, p=22..46, K=4..5) + extreme target gains [0.2, 1.5] + extreme heteroscedasticity
    K <- sample(4:5, 1); d <- sample(10:14, 1); p <- sample(22:46, 1)
    n_vec <- sample(34:60, K, replace = TRUE)
    z_dag_prob <- 0.08; z_coef_range <- c(0.25, 0.52)
    a_mag <- c(0.47, 0.87); a_n2_prob <- 0.65; a_n1_prob <- 0.31
    b_deg_probs <- c(0.10, 0.56, 0.26, 0.08)
    b_mag <- c(0.35, 0.73)
    h_rho <- runif(1, 0.22, 0.48)
    l_diag <- c(0.42, 0.78)
    l_off_prob <- 0.72; l_off_mag <- c(0.32, 0.63)
    l_rev_prob <- 0.26; l_dup_prob <- 0.26
    gain_lo <- 0.20; gain_hi <- 1.50
    sig_lo <- 0.25; sig_hi <- 1.60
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
  # Guard against rare near-singular delayed cycle
  if (abs(det(L)) < 1e-3) diag(L) <- diag(L) + 0.1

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

  simulate_panels(A, B, L, Iz_inv, chol_H, gain_mat, sig_mat, n_vec, 2.0, return_panels)
}

# Build hidden shuffled manifest of 12 boundary + 4x1000 scored systems across 8 chunks
build_manifest <- function(n_per_regime = 1000L, n_chunks = 8L) {
  b_df <- data.frame(
    kind = rep("boundary", 12L),
    regime = rep("B", 12L),
    local_idx = seq_len(12L),
    stringsAsFactors = FALSE
  )
  s_list <- lapply(c("R1", "R2", "R3", "R4"), function(rg) {
    data.frame(
      kind = rep("scored", n_per_regime),
      regime = rep(rg, n_per_regime),
      local_idx = seq_len(n_per_regime),
      stringsAsFactors = FALSE
    )
  })
  full <- rbind(b_df, do.call(rbind, s_list))
  set.seed(20261230L)
  shuf <- sample.int(nrow(full))
  full <- full[shuf, , drop = FALSE]
  rownames(full) <- NULL
  full$sys_id <- seq_len(nrow(full))
  full$chunk <- ((full$sys_id - 1L) %% n_chunks) + 1L
  full
}
