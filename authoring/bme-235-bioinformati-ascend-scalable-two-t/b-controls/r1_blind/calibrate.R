# Blind calibration script strictly from CONTRACT.md
source("/work/engine.R")

# ---- Exact metrics from CONTRACT.md ----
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
  I_set <- (R > 0L) & (A == 0L)
  list(A = (R > 0L), I = I_set)
}

prop_err_one <- function(P, Q, B, L, gains) {
  d <- nrow(B)
  K <- length(gains)
  Id <- diag(d)
  make_F <- function(W, V) {
    lapply(seq_len(K), function(g) {
      Dg <- diag(gains[[g]], d)
      V %*% Dg %*% solve(Id - W %*% Dg)
    })
  }
  F_hat <- make_F(P, Q)
  F_tru <- make_F(B, L)
  horizons <- c(1L, 3L, 5L)
  num <- numeric(3L)
  den <- numeric(3L)
  for (s in seq_len(K)) {
    Rh <- Id
    Rt <- Id
    for (h in 1:5) {
      g <- 1L + ((s + h - 2L) %% K)
      Rh <- Rh %*% F_hat[[g]]
      Rt <- Rt %*% F_tru[[g]]
      idx <- match(h, horizons)
      if (!is.na(idx)) {
        diff <- Rh - Rt
        num[idx] <- num[idx] + sum(diff * diff)
        den[idx] <- den[idx] + sum(Rt * Rt)
      }
    }
  }
  mean(sqrt(num / den))
}

eval_group <- function(preds, trues) {
  symA <- 0; totA <- 0
  symI <- 0; totI <- 0
  numB <- 0; denB <- 0
  numL <- 0; denL <- 0
  prop_sum <- 0
  N <- length(trues)
  for (m in seq_len(N)) {
    P <- preds[[m]]$P
    Q <- preds[[m]]$Q
    B <- trues[[m]]$B
    L <- trues[[m]]$L
    gains <- trues[[m]]$gains
    sP <- reach_sets(P)
    sB <- reach_sets(B)
    symA <- symA + sum(xor(sP$A, sB$A))
    totA <- totA + sum(sP$A) + sum(sB$A)
    symI <- symI + sum(xor(sP$I, sB$I))
    totI <- totI + sum(sP$I) + sum(sB$I)
    dB <- P - B
    numB <- numB + sum(dB * dB)
    denB <- denB + sum(B * B)
    dL <- Q - L; diag(dL) <- 0
    offL <- L; diag(offL) <- 0
    numL <- numL + sum(dL * dL)
    denL <- denL + sum(offL * offL)
    prop_sum <- prop_sum + prop_err_one(P, Q, B, L, gains)
  }
  c(
    anc = symA / totA,
    ind = symI / totI,
    dir = sqrt(numB / denB),
    xlag = sqrt(numL / denL),
    prop = prop_sum / N
  )
}

# ---- Parameterized Generator strictly adhering to CONTRACT.md ----
gen_system <- function(regime, seed_id) {
  set.seed(seed_id)
  if (regime == "R1") {
    # Balanced heterogeneous gains & heteroscedastic noise
    K <- sample(3:5, 1)
    d <- sample(6:10, 1)
    p <- sample(12:24, 1)
    n_vec <- sample(42:78, K, replace = TRUE)
    z_dag_prob <- 0.12; z_coef_range <- c(0.35, 0.70)
    a_mag <- c(0.45, 0.85); a_n2_prob <- 0.55; a_n1_prob <- 0.40
    b_deg_probs <- c(0.15, 0.45, 0.30, 0.10) # in-deg 0,1,2,3
    b_mag <- c(0.42, 0.82)
    h_rho <- runif(1, 0.25, 0.50)
    l_diag <- c(0.45, 0.80)
    l_off_prob <- 0.70; l_off_mag <- c(0.35, 0.65)
    l_rev_prob <- 0.30; l_dup_prob <- 0.25
    gain_lo <- 0.30; gain_hi <- 1.45
    sig_lo <- 0.35; sig_hi <- 1.05
    cancel_prob <- 0.15
  } else if (regime == "R2") {
    # Upstream confounding (shared Z causes & shared Z->X) + sign-cancelling feedforward paths
    K <- sample(3:5, 1)
    d <- sample(6:10, 1)
    p <- sample(14:28, 1)
    n_vec <- sample(40:76, K, replace = TRUE)
    z_dag_prob <- 0.25; z_coef_range <- c(0.45, 0.80)
    a_mag <- c(0.42, 0.80); a_n2_prob <- 0.65; a_n1_prob <- 0.30
    b_deg_probs <- c(0.12, 0.38, 0.35, 0.15)
    b_mag <- c(0.40, 0.80)
    h_rho <- runif(1, 0.20, 0.45)
    l_diag <- c(0.45, 0.78)
    l_off_prob <- 0.70; l_off_mag <- c(0.35, 0.65)
    l_rev_prob <- 0.35; l_dup_prob <- 0.25
    gain_lo <- 0.35; gain_hi <- 1.40
    sig_lo <- 0.35; sig_hi <- 1.00
    cancel_prob <- 0.45
  } else if (regime == "R3") {
    # Adversarial delayed feedback (reversing/opposing/cycles) + strongly correlated H + high persistence
    K <- sample(3:5, 1)
    d <- sample(6:9, 1)
    p <- sample(12:22, 1)
    n_vec <- sample(38:70, K, replace = TRUE)
    z_dag_prob <- 0.15; z_coef_range <- c(0.35, 0.70)
    a_mag <- c(0.45, 0.85); a_n2_prob <- 0.55; a_n1_prob <- 0.40
    b_deg_probs <- c(0.15, 0.45, 0.30, 0.10)
    b_mag <- c(0.45, 0.85)
    h_rho <- runif(1, 0.55, 0.78)
    l_diag <- c(0.60, 0.92)
    l_off_prob <- 0.80; l_off_mag <- c(0.28, 0.55)
    l_rev_prob <- 0.50; l_dup_prob <- 0.30
    gain_lo <- 0.35; gain_hi <- 1.40
    sig_lo <- 0.40; sig_hi <- 1.10
    cancel_prob <- 0.20
  } else {
    # R4: High-dim scale (d=10..14, p=24..44) + extreme gains + strong heteroscedasticity
    K <- sample(4:5, 1)
    d <- sample(10:14, 1)
    p <- sample(24:44, 1)
    n_vec <- sample(46:84, K, replace = TRUE)
    z_dag_prob <- 0.10; z_coef_range <- c(0.30, 0.65)
    a_mag <- c(0.55, 0.95); a_n2_prob <- 0.65; a_n1_prob <- 0.35
    b_deg_probs <- c(0.10, 0.40, 0.35, 0.15)
    b_mag <- c(0.42, 0.80)
    h_rho <- runif(1, 0.25, 0.50)
    l_diag <- c(0.45, 0.80)
    l_off_prob <- 0.65; l_off_mag <- c(0.35, 0.65)
    l_rev_prob <- 0.25; l_dup_prob <- 0.25
    gain_lo <- 0.20; gain_hi <- 1.50
    sig_lo <- 0.35; sig_hi <- 1.25
    cancel_prob <- 0.15
  }

  # True topological order (random permutation of 1..d)
  perm <- sample.int(d)
  # Build B in topological order then permute
  B_ord <- matrix(0, d, d)
  for (j in 2:d) {
    max_in <- min(3L, j - 1L)
    deg <- sample(0:max_in, 1, prob = b_deg_probs[1:(max_in + 1L)])
    if (j == 2L && deg == 0L) deg <- 1L
    if (j == 3L && deg == 0L) deg <- 1L
    if (deg > 0L) {
      pars <- sample(seq_len(j - 1L), deg)
      vals <- sample(c(-1, 1), deg, replace = TRUE) * runif(deg, b_mag[1], b_mag[2])
      # Optional partial sign cancellation on triangle motifs
      if (deg >= 2L && runif(1) < cancel_prob) {
        p_sorted <- sort(pars)
        u <- p_sorted[1]; v <- p_sorted[2]
        if (B_ord[u, v] != 0) {
          # Make direct u->j oppose u->v->j
          vals[which(pars == u)] <- -sign(B_ord[u, v] * vals[which(pars == v)]) * runif(1, b_mag[1], b_mag[2])
        }
      }
      B_ord[pars, j] <- vals
    }
  }
  # Ensure at least one indirect path
  if (sum(reach_sets(B_ord)$I) == 0L) {
    B_ord[1, 2] <- sample(c(-1, 1), 1) * runif(1, b_mag[1], b_mag[2])
    B_ord[2, 3] <- sample(c(-1, 1), 1) * runif(1, b_mag[1], b_mag[2])
    B_ord[1, 3] <- 0
  }
  B <- matrix(0, d, d)
  B[perm, perm] <- B_ord

  # Build A (p x d, at most 2 nonzeros per column)
  A <- matrix(0, p, d)
  # For R2, intentionally share some Z parents across X nodes
  shared_pool <- if (regime == "R2") sample.int(p, max(4L, floor(p / 3))) else integer(0)
  for (j in seq_len(d)) {
    u <- runif(1)
    k_z <- if (u < a_n2_prob) 2L else if (u < a_n2_prob + a_n1_prob) 1L else 0L
    if (k_z > 0L) {
      if (regime == "R2" && runif(1) < 0.6) {
        z_idx <- sample(shared_pool, min(k_z, length(shared_pool)))
      } else {
        z_idx <- sample.int(p, k_z)
      }
      A[z_idx, j] <- sample(c(-1, 1), length(z_idx), replace = TRUE) * runif(length(z_idx), a_mag[1], a_mag[2])
    }
  }

  # Build L (d x d, positive diag, at most 1 off-diag per column)
  L <- diag(runif(d, l_diag[1], l_diag[2]), d)
  for (j in seq_len(d)) {
    if (runif(1) < l_off_prob) {
      children_j <- which(B[j, ] != 0)
      parents_j <- which(B[, j] != 0)
      u <- runif(1)
      src <- NA_integer_
      sgn <- sample(c(-1, 1), 1)
      if (u < l_rev_prob && length(children_j) > 0L) {
        # Reverse an instantaneous edge: child -> j delayed
        src <- children_j[sample.int(length(children_j), 1)]
        sgn <- -sign(B[j, src]) * sample(c(1, -1), 1, prob = c(0.7, 0.3))
      } else if (u < l_rev_prob + l_dup_prob && length(parents_j) > 0L) {
        # Oppose or duplicate an instantaneous parent -> j
        src <- parents_j[sample.int(length(parents_j), 1)]
        sgn <- -sign(B[src, j]) * sample(c(1, -1), 1, prob = c(0.65, 0.35))
      } else {
        others <- setdiff(seq_len(d), j)
        src <- others[sample.int(length(others), 1)]
      }
      L[src, j] <- sgn * runif(1, l_off_mag[1], l_off_mag[2])
    }
  }
  # Ensure at least 1 off-diag nonzero
  if (sum(L != 0) - d == 0L) L[1, 2] <- 0.45

  # Upstream Z DAG (shared across panels or per system)
  Gz <- matrix(0, p, p)
  for (j in 2:p) {
    cands <- seq_len(j - 1L)
    k_par <- sum(runif(length(cands)) < z_dag_prob)
    k_par <- min(k_par, 3L)
    if (k_par > 0L) {
      pars <- sample(cands, k_par)
      Gz[pars, j] <- sample(c(-1, 1), k_par, replace = TRUE) * runif(k_par, z_coef_range[1], z_coef_range[2])
    }
  }
  Iz_inv <- solve(diag(p) - Gz)

  # H covariance matrix (correlated columns: Toeplitz + factor / exchangeable mix)
  idx_h <- sample.int(d)
  Sigma_H <- outer(idx_h, idx_h, function(a, b) h_rho ^ abs(a - b))
  if (regime == "R3") {
    # Mix with strong common factor so H columns are genuinely collinear
    Sigma_H <- 0.5 * Sigma_H + 0.5 * (matrix(h_rho, d, d) + diag(1 - h_rho, d))
  }
  chol_H <- chol(Sigma_H)

  xlabs <- paste0("x", seq_len(d))
  zlabs <- paste0("z", seq_len(p))
  dimnames(B) <- list(xlabs, xlabs)
  dimnames(L) <- list(xlabs, xlabs)

  # Target gains per panel: ensure real contrast across panels!
  gain_mat <- matrix(runif(K * d, gain_lo, gain_hi), K, d)
  # Ensure each target has meaningful spread across panels
  for (j in seq_len(d)) {
    if (diff(range(gain_mat[, j])) < 0.45) {
      pick <- sample.int(K, 2)
      gain_mat[pick[1], j] <- runif(1, gain_lo, gain_lo + 0.20)
      gain_mat[pick[2], j] <- runif(1, gain_hi - 0.25, gain_hi)
    }
  }

  # Heteroscedastic noise SDs per panel and target
  sig_mat <- matrix(exp(runif(K * d, log(sig_lo), log(sig_hi))), K, d)

  panels <- vector("list", K)
  gains <- vector("list", K)
  Id <- diag(d)
  for (g in seq_len(K)) {
    ng <- n_vec[g]
    H0 <- matrix(rnorm(ng * d), ng, d) %*% chol_H
    Z_raw <- matrix(rnorm(ng * p), ng, p) %*% Iz_inv
    # Standardize Z columns to zero sample mean and unit sample variance (divisor n-1)
    Z0 <- scale(Z_raw, center = TRUE, scale = TRUE)
    attr(Z0, "scaled:center") <- NULL
    attr(Z0, "scaled:scale") <- NULL
    dg <- gain_mat[g, ]
    Dg <- diag(dg, d)
    E <- matrix(rnorm(ng * d), ng, d) * rep(sig_mat[g, ], each = ng)
    X0 <- (Z0 %*% A + H0 %*% L) %*% Dg %*% solve(Id - B %*% Dg) + E %*% solve(Id - B %*% Dg)

    # Unknown additive offsets per cohort, variable, time point
    H <- sweep(H0, 2, rnorm(d, 0, 2), "+")
    Z <- sweep(Z0, 2, rnorm(p, 0, 2), "+")
    X <- sweep(X0, 2, rnorm(d, 0, 2), "+")

    y <- cbind(Z, X)
    colnames(y) <- c(zlabs, xlabs)
    colnames(H) <- xlabs
    attr(y, "prior") <- H
    attr(y, "gain") <- setNames(dg, xlabs)
    panels[[g]] <- y
    gains[[g]] <- dg
  }
  list(panels = panels, B = B, L = L, A = A, gains = gains)
}

# ---- Helper: Heteroscedastic IRLS WLS fit for target j ----
fit_irls <- function(Z_list, X_list, H_list, D_mat, n_vec, j, sZ, sB, sH, n_iter = 4L) {
  K <- length(n_vec)
  q <- length(sZ) + length(sB) + length(sH)
  if (q == 0L) {
    rss <- vapply(seq_len(K), function(g) sum(X_list[[g]][, j]^2), numeric(1))
    s2 <- pmax(rss / n_vec, 1e-8)
    return(list(coef = numeric(0), nll = sum(n_vec * log(s2)), s2 = s2))
  }
  # Build per-panel Gram matrices & rhs
  G_list <- vector("list", K)
  r_list <- vector("list", K)
  yy <- numeric(K)
  for (g in seq_len(K)) {
    dj <- D_mat[g, j]
    M <- cbind(
      if (length(sZ)) Z_list[[g]][, sZ, drop = FALSE] else NULL,
      if (length(sB)) X_list[[g]][, sB, drop = FALSE] else NULL,
      if (length(sH)) H_list[[g]][, sH, drop = FALSE] else NULL
    ) * dj
    yj <- X_list[[g]][, j]
    G_list[[g]] <- crossprod(M)
    r_list[[g]] <- as.vector(crossprod(M, yj))
    yy[g] <- sum(yj * yj)
  }
  w <- rep(1, K)
  beta <- numeric(q)
  for (it in seq_len(n_iter)) {
    Gtot <- matrix(0, q, q)
    rtot <- numeric(q)
    for (g in seq_len(K)) {
      Gtot <- Gtot + w[g] * G_list[[g]]
      rtot <- rtot + w[g] * r_list[[g]]
    }
    beta <- tryCatch(solve(Gtot + diag(1e-8, q), rtot), error = function(e) rep(0, q))
    s2 <- numeric(K)
    for (g in seq_len(K)) {
      rss_g <- yy[g] - 2 * sum(beta * r_list[[g]]) + as.numeric(crossprod(beta, G_list[[g]] %*% beta))
      s2[g] <- max(rss_g / n_vec[g], 1e-8)
    }
    w <- 1 / s2
  }
  list(coef = beta, nll = sum(n_vec * log(s2)), s2 = s2)
}

# ---- Blind Prototype 1: Principled Heteroscedastic Multi-Condition Joint MLE ----
prep_panels <- function(panels) {
  cn <- colnames(panels[[1]])
  zlabs <- grep("^z", cn, value = TRUE)
  xlabs <- grep("^x", cn, value = TRUE)
  p <- length(zlabs); d <- length(xlabs); K <- length(panels)
  Z_list <- vector("list", K)
  X_list <- vector("list", K)
  H_list <- vector("list", K)
  D_mat <- matrix(0, K, d)
  n_vec <- integer(K)
  for (g in seq_len(K)) {
    y <- panels[[g]]
    H <- attr(y, "prior")
    n_vec[g] <- nrow(y)
    Z_list[[g]] <- scale(y[, zlabs, drop = FALSE], center = TRUE, scale = FALSE)
    X_list[[g]] <- scale(y[, xlabs, drop = FALSE], center = TRUE, scale = FALSE)
    H_list[[g]] <- scale(H[, xlabs, drop = FALSE], center = TRUE, scale = FALSE)
    D_mat[g, ] <- as.numeric(attr(y, "gain")[xlabs])
  }
  list(Z = Z_list, X = X_list, H = H_list, D = D_mat, n = n_vec, zlabs = zlabs, xlabs = xlabs, p = p, d = d, K = K)
}

# Fast precomputed Gram for a panel
prep_gram <- function(pr) {
  K <- pr$K; p <- pr$p; d <- pr$d
  Grams <- vector("list", K)
  for (g in seq_len(K)) {
    W <- cbind(pr$Z[[g]], pr$X[[g]], pr$H[[g]])
    Grams[[g]] <- crossprod(W)
  }
  Grams
}

fit_irls_gram <- function(Grams, D_mat, n_vec, p, d, j, sZ, sB, sH, n_iter = 4L) {
  K <- length(n_vec)
  idx <- c(sZ, p + sB, p + d + sH)
  yj_idx <- p + j
  q <- length(idx)
  if (q == 0L) {
    s2 <- vapply(seq_len(K), function(g) max(Grams[[g]][yj_idx, yj_idx] / n_vec[g], 1e-8), numeric(1))
    return(list(coef = numeric(0), nll = sum(n_vec * log(s2)), s2 = s2))
  }
  yy <- vapply(seq_len(K), function(g) Grams[[g]][yj_idx, yj_idx], numeric(1))
  Gsub <- lapply(seq_len(K), function(g) {
    dj <- D_mat[g, j]
    Grams[[g]][idx, idx, drop = FALSE] * (dj * dj)
  })
  rsub <- lapply(seq_len(K), function(g) {
    dj <- D_mat[g, j]
    Grams[[g]][idx, yj_idx] * dj
  })
  w <- rep(1, K)
  beta <- numeric(q)
  for (it in seq_len(n_iter)) {
    Gtot <- matrix(0, q, q)
    rtot <- numeric(q)
    for (g in seq_len(K)) {
      Gtot <- Gtot + w[g] * Gsub[[g]]
      rtot <- rtot + w[g] * rsub[[g]]
    }
    beta <- tryCatch(solve(Gtot + diag(1e-8, q), rtot), error = function(e) rep(0, q))
    s2 <- numeric(K)
    for (g in seq_len(K)) {
      rss_g <- yy[g] - 2 * sum(beta * rsub[[g]]) + as.numeric(crossprod(beta, Gsub[[g]] %*% beta))
      s2[g] <- max(rss_g / n_vec[g], 1e-8)
    }
    w <- 1 / s2
  }
  list(coef = beta, nll = sum(n_vec * log(s2)), s2 = s2)
}

# Score a target j given allowed X predecessors S_pred (sparse selection of <=2 Z, <=3 X, diag+<=1 H)
score_node <- function(Grams, D_mat, n_vec, p, d, j, z_cand, x_cand, bic_mult = 1.0) {
  Ntot <- sum(n_vec)
  pen_z <- bic_mult * log(Ntot) + 0.5 * log(max(p, 2))
  pen_x <- bic_mult * log(Ntot)
  pen_h <- bic_mult * log(Ntot) + 0.5 * log(max(d, 2))

  # Screen top Z candidates (at most 5)
  z_use <- z_cand
  if (length(z_use) > 5L) z_use <- z_use[1:5]
  x_use <- x_cand
  # Step 1: Forward-backward greedy + small best-subset
  sZ <- integer(0); sB <- integer(0); sH <- j
  cur <- fit_irls_gram(Grams, D_mat, n_vec, p, d, j, sZ, sB, sH, 3L)
  cur_bic <- cur$nll

  # Greedy add up to 2 Z, 3 X, 1 off-diag H (coordinate-wise)
  for (step in 1:6) {
    best_bic <- cur_bic
    best_move <- NULL
    if (length(sB) < 3L && length(x_use) > length(sB)) {
      for (x in setdiff(x_use, sB)) {
        f <- fit_irls_gram(Grams, D_mat, n_vec, p, d, j, sZ, c(sB, x), sH, 3L)
        b <- f$nll + length(sZ) * pen_z + (length(sB) + 1L) * pen_x + (length(sH) - 1L) * pen_h
        if (b < best_bic - 1e-6) { best_bic <- b; best_move <- list(sZ = sZ, sB = c(sB, x), sH = sH, f = f) }
      }
    }
    if (length(sZ) < 2L && length(z_use) > length(sZ)) {
      for (z in setdiff(z_use, sZ)) {
        f <- fit_irls_gram(Grams, D_mat, n_vec, p, d, j, c(sZ, z), sB, sH, 3L)
        b <- f$nll + (length(sZ) + 1L) * pen_z + length(sB) * pen_x + (length(sH) - 1L) * pen_h
        if (b < best_bic - 1e-6) { best_bic <- b; best_move <- list(sZ = c(sZ, z), sB = sB, sH = sH, f = f) }
      }
    }
    if (length(sH) < 2L) {
      for (h in setdiff(seq_len(d), j)) {
        f <- fit_irls_gram(Grams, D_mat, n_vec, p, d, j, sZ, sB, c(j, h), 3L)
        b <- f$nll + length(sZ) * pen_z + length(sB) * pen_x + pen_h
        if (b < best_bic - 1e-6) { best_bic <- b; best_move <- list(sZ = sZ, sB = sB, sH = c(j, h), f = f) }
      }
    }
    if (is.null(best_move)) break
    sZ <- best_move$sZ; sB <- best_move$sB; sH <- best_move$sH; cur <- best_move$f; cur_bic <- best_bic
  }
  # Backward prune
  repeat {
    improved <- FALSE
    for (x in sB) {
      sB2 <- setdiff(sB, x)
      f <- fit_irls_gram(Grams, D_mat, n_vec, p, d, j, sZ, sB2, sH, 3L)
      b <- f$nll + length(sZ) * pen_z + length(sB2) * pen_x + (length(sH) - 1L) * pen_h
      if (b < cur_bic - 1e-6) { sB <- sB2; cur <- f; cur_bic <- b; improved <- TRUE; break }
    }
    if (improved) next
    for (z in sZ) {
      sZ2 <- setdiff(sZ, z)
      f <- fit_irls_gram(Grams, D_mat, n_vec, p, d, j, sZ2, sB, sH, 3L)
      b <- f$nll + length(sZ2) * pen_z + length(sB) * pen_x + (length(sH) - 1L) * pen_h
      if (b < cur_bic - 1e-6) { sZ <- sZ2; cur <- f; cur_bic <- b; improved <- TRUE; break }
    }
    if (improved) next
    if (length(sH) == 2L) {
      f <- fit_irls_gram(Grams, D_mat, n_vec, p, d, j, sZ, sB, j, 3L)
      b <- f$nll + length(sZ) * pen_z + length(sB) * pen_x
      if (b < cur_bic - 1e-6) { sH <- j; cur <- f; cur_bic <- b; improved <- TRUE }
    }
    if (!improved) break
  }
  # Refit 5 iter for final coefs
  fin <- fit_irls_gram(Grams, D_mat, n_vec, p, d, j, sZ, sB, sH, 5L)
  list(bic = cur_bic, sZ = sZ, sB = sB, sH = sH, coef = fin$coef)
}

# Pre-screen top Z candidates per X using gain-weighted correlation after H-residualization
top_z_cands <- function(pr, seed, topk = 6L) {
  d <- pr$d; p <- pr$p; K <- pr$K
  res <- vector("list", d)
  for (j in seq_len(d)) {
    # combine seed + top marginal z correlations after residualizing on H
    s_idx <- match(seed[[pr$xlabs[j]]], pr$zlabs)
    s_idx <- s_idx[!is.na(s_idx)]
    score <- numeric(p)
    for (g in seq_len(K)) {
      qrH <- qr(pr$H[[g]])
      xr <- qr.resid(qrH, pr$X[[g]][, j])
      zr <- qr.resid(qrH, pr$Z[[g]])
      sc <- as.vector(crossprod(zr, xr)) / (sqrt(colSums(zr^2) * sum(xr^2)) + 1e-12)
      score <- score + abs(sc) * pr$D[g, j]
    }
    ord_z <- order(score, decreasing = TRUE)
    res[[j]] <- unique(c(s_idx, ord_z))[seq_len(min(topk, p))]
  }
  res
}

arrange_opt <- function(panels, seed) {
  pr <- prep_panels(panels)
  Grams <- prep_gram(pr)
  d <- pr$d; p <- pr$p; K <- pr$K
  z_cands <- top_z_cands(pr, seed, 6L)
  # Backward sink peeling + adjacent swap hill climbing on exact sparse heteroscedastic BIC
  remaining <- seq_len(d)
  ord_rev <- integer(d)
  # Precompute null (no X) score for each node? No, sink has all other remaining as potential parents!
  # Better: score(j | remaining \ {j}) - score(j | empty) -> wait, for exact DAG likelihood,
  # total score of order pi is sum_k score(pi[k] | pi[1..k-1]).
  # Backward greedy: pick sink j maximizing [score(j | remaining \ {j}) - score(j | remaining \ {j, best})] or simply minimizing score(j | remaining\{j}) - best_uncond?
  # Even better: compare for every pair (i, j), does i -> j improve total BIC over j -> i!
  # Fast & accurate: pairwise + greedy sink peeling + adjacent-swap refinement!
  pair_diff <- matrix(0, d, d) # >0 means i before j preferred
  base_sc <- vapply(seq_len(d), function(j) score_node(Grams, pr$D, pr$n, p, d, j, z_cands[[j]], integer(0))$bic, numeric(1))
  # Actually, full sink peeling using exact marginal gain:
  # When j is chosen as sink (last among `remaining`), its cost is sc(j | remaining \ {j}).
  # Compare against its cost if it were placed earlier (say empty, base_sc[j]):
  # A true sink gets a HUGE reduction in BIC when allowed to regress on `remaining \ {j}`,
  # whereas a root gets ~0 reduction (and hurts its children if peeled late? Wait: a root placed LAST can regress on its children and ALSO get a big reduction, EXCEPT its regression on its children is non-invariant across D_g and heteroscedasticity!).
  # So the exact test of "is j a sink among R?" is:
  # Compare sum_{k in R} sc(k | R \ {k})? No! Just minimize the TOTAL DAG BIC directly via:
  # 1. Start with pairwise dominance: for each pair (i, j), compare sc(i|{}) + sc(j|{i}) vs sc(j|{}) + sc(i|{j}).
  for (i in seq_len(d - 1L)) {
    for (j in (i + 1L):d) {
      s_ij <- base_sc[i] + score_node(Grams, pr$D, pr$n, p, d, j, z_cands[[j]], i)$bic
      s_ji <- base_sc[j] + score_node(Grams, pr$D, pr$n, p, d, i, z_cands[[i]], j)$bic
      pair_diff[i, j] <- s_ji - s_ij # positive => i before j
      pair_diff[j, i] <- -pair_diff[i, j]
    }
  }
  ord <- order(rowSums(pair_diff), decreasing = TRUE)
  # Now do exact adjacent-swap hill climbing on FULL DAG BIC!
  node_sc <- numeric(d)
  for (pos in seq_len(d)) {
    preds <- if (pos > 1L) ord[seq_len(pos - 1L)] else integer(0)
    node_sc[pos] <- score_node(Grams, pr$D, pr$n, p, d, ord[pos], z_cands[[ord[pos]]], preds)$bic
  }
  for (pass in 1:6) {
    changed <- FALSE
    for (pos in seq_len(d - 1L)) {
      u <- ord[pos]; v <- ord[pos + 1L]
      preds <- if (pos > 1L) ord[seq_len(pos - 1L)] else integer(0)
      sc_v <- score_node(Grams, pr$D, pr$n, p, d, v, z_cands[[v]], preds)$bic
      sc_u <- score_node(Grams, pr$D, pr$n, p, d, u, z_cands[[u]], c(preds, v))$bic
      if (sc_v + sc_u < node_sc[pos] + node_sc[pos + 1L] - 1e-6) {
        ord[pos] <- v; ord[pos + 1L] <- u
        node_sc[pos] <- sc_v; node_sc[pos + 1L] <- sc_u
        changed <- TRUE
      }
    }
    if (!changed) break
  }
  pr$xlabs[ord]
}

estimate_opt <- function(panels, seed, ord, pa, allowed) {
  pr <- prep_panels(panels)
  Grams <- prep_gram(pr)
  d <- pr$d; p <- pr$p
  z_cands <- top_z_cands(pr, seed, 6L)
  P <- matrix(0, d, d, dimnames = dimnames(allowed))
  Q <- matrix(0, d, d, dimnames = dimnames(allowed))
  for (j in seq_len(d)) {
    x_all <- which(allowed[, j])
    pa_z <- match(intersect(pa[[pr$xlabs[j]]], pr$zlabs), pr$zlabs)
    zc <- unique(c(pa_z, z_cands[[j]]))[seq_len(min(7L, p))]
    zc <- zc[!is.na(zc)]
    fit <- score_node(Grams, pr$D, pr$n, p, d, j, zc, x_all, bic_mult = 0.95)
    nz <- length(fit$sZ); nb <- length(fit$sB); nh <- length(fit$sH)
    if (nb > 0L) {
      b_hat <- fit$coef[(nz + 1L):(nz + nb)]
      P[fit$sB, j] <- pmax(pmin(b_hat, 3), -3)
    }
    if (nh > 0L) {
      h_hat <- fit$coef[(nz + nb + 1L):(nz + nb + nh)]
      Q[fit$sH, j] <- pmax(pmin(h_hat, 3), -3)
    }
  }
  attr(P, "lag") <- Q
  P
}

# ---- Blind Prototype 2: Strong Competent Classical Baseline ----
# Uses Z-instrument correlation ordering + unweighted pooled OLS with BIC on pa/allowed
arrange_base <- function(panels, seed) {
  pr <- prep_panels(panels)
  d <- pr$d; K <- pr$K
  # Pool residualized X/D and Z across panels (standard competent approach, ignoring heteroscedasticity & H-cross-lag coupling)
  Xr <- do.call(rbind, lapply(seq_len(K), function(g) {
    qrH <- qr(pr$H[[g]])
    sweep(qr.resid(qrH, pr$X[[g]]), 2, pr$D[g, ], "/")
  }))
  Zr <- do.call(rbind, lapply(seq_len(K), function(g) {
    qrH <- qr(pr$H[[g]])
    qr.resid(qrH, pr$Z[[g]])
  }))
  # Pairwise IV / residual-independence ordering
  score <- matrix(0, d, d)
  for (i in seq_len(d)) {
    zi <- match(seed[[pr$xlabs[i]]], pr$zlabs)
    zi <- zi[!is.na(zi)]
    if (length(zi) == 0L) next
    for (j in setdiff(seq_len(d), i)) {
      # If i -> j, then conditioning j on i should remove correlation with zi
      r_ji <- residuals(lm.fit(cbind(1, Xr[, i]), Xr[, j]))
      r_ij <- residuals(lm.fit(cbind(1, Xr[, j]), Xr[, i]))
      c_ji <- max(abs(cor(Zr[, zi, drop = FALSE], r_ji)))
      c_ij <- max(abs(cor(Zr[, zi, drop = FALSE], r_ij)))
      score[i, j] <- score[i, j] + (c_ij - c_ji)
    }
  }
  ord <- order(rowSums(score) - colSums(score), decreasing = TRUE)
  pr$xlabs[ord]
}

estimate_base <- function(panels, seed, ord, pa, allowed) {
  pr <- prep_panels(panels)
  d <- pr$d; p <- pr$p; K <- pr$K
  P <- matrix(0, d, d, dimnames = dimnames(allowed))
  Q <- matrix(0, d, d, dimnames = dimnames(allowed))
  Ntot <- sum(pr$n)
  for (j in seq_len(d)) {
    # Unweighted pooled regression on X_g = d_g * (Z A + X B + H L)
    yj <- unlist(lapply(seq_len(K), function(g) pr$X[[g]][, j]))
    Z_all <- do.call(rbind, lapply(seq_len(K), function(g) pr$Z[[g]] * pr$D[g, j]))
    X_all <- do.call(rbind, lapply(seq_len(K), function(g) pr$X[[g]] * pr$D[g, j]))
    H_all <- do.call(rbind, lapply(seq_len(K), function(g) pr$H[[g]] * pr$D[g, j]))

    x_cand <- which(allowed[, j])
    z_cand <- match(intersect(pa[[pr$xlabs[j]]], pr$zlabs), pr$zlabs)
    z_cand <- z_cand[!is.na(z_cand)]
    if (length(z_cand) > 2L) {
      # pick top 2 by marginal corr
      z_cand <- z_cand[order(abs(cor(Z_all[, z_cand, drop = FALSE], yj)), decreasing = TRUE)[1:2]]
    }
    if (length(x_cand) > 3L) {
      x_cand <- x_cand[order(abs(cor(X_all[, x_cand, drop = FALSE], yj)), decreasing = TRUE)[1:3]]
    }
    # Pick single best off-diag H by marginal BIC on unweighted OLS
    fit_ols <- function(sZ, sB, sH) {
      M <- cbind(
        if (length(sZ)) Z_all[, sZ, drop = FALSE] else NULL,
        if (length(sB)) X_all[, sB, drop = FALSE] else NULL,
        if (length(sH)) H_all[, sH, drop = FALSE] else NULL
      )
      f <- lm.fit(M, yj)
      rss <- sum(f$residuals^2)
      list(coef = ifelse(is.na(f$coefficients), 0, f$coefficients), bic = Ntot * log(max(rss / Ntot, 1e-10)) + ncol(M) * log(Ntot))
    }
    best_h <- j
    best_f <- fit_ols(z_cand, x_cand, j)
    for (h in setdiff(seq_len(d), j)) {
      f <- fit_ols(z_cand, x_cand, c(j, h))
      if (f$bic < best_f$bic) { best_f <- f; best_h <- c(j, h) }
    }
    # Simple backward prune on x_cand
    sB <- x_cand
    repeat {
      imp <- FALSE
      for (x in sB) {
        f <- fit_ols(z_cand, setdiff(sB, x), best_h)
        if (f$bic < best_f$bic) { best_f <- f; sB <- setdiff(sB, x); imp <- TRUE; break }
      }
      if (!imp) break
    }
    nz <- length(z_cand); nb <- length(sB); nh <- length(best_h)
    if (nb > 0L) P[sB, j] <- pmax(pmin(best_f$coef[(nz + 1L):(nz + nb)], 3), -3)
    if (nh > 0L) Q[best_h, j] <- pmax(pmin(best_f$coef[(nz + nb + 1L):(nz + nb + nh)], 3), -3)
  }
  attr(P, "lag") <- Q
  P
}

# ---- Run calibration (120 systems per regime) ----
N_cal <- 120L
regimes <- c("R1", "R2", "R3", "R4")
ceilings <- list(
  Pooled = c(anc = 0.1135, ind = 0.177, dir = 0.376, xlag = 0.289, prop = 0.364),
  R1 = c(anc = 0.114, ind = 0.188, dir = 0.387, xlag = 0.257, prop = 0.338),
  R2 = c(anc = 0.123, ind = 0.188, dir = 0.380, xlag = 0.250, prop = 0.334),
  R3 = c(anc = 0.143, ind = 0.183, dir = 0.367, xlag = 0.377, prop = 0.461),
  R4 = c(anc = 0.082, ind = 0.166, dir = 0.404, xlag = 0.275, prop = 0.358)
)

all_trues <- list(); all_opt <- list(); all_base <- list()
for (rg in regimes) {
  trues <- vector("list", N_cal)
  p_opt <- vector("list", N_cal)
  p_base <- vector("list", N_cal)
  t0 <- proc.time()[3]
  for (m in seq_len(N_cal)) {
    sys <- gen_system(rg, match(rg, regimes) * 10000L + m)
    trues[[m]] <- sys
    ro <- infer(sys$panels, arrange_opt, estimate_opt)
    p_opt[[m]] <- list(P = ro, Q = attr(ro, "lag"))
    rb <- infer(sys$panels, arrange_base, estimate_base)
    p_base[[m]] <- list(P = rb, Q = attr(rb, "lag"))
  }
  dt <- proc.time()[3] - t0
  m_opt <- eval_group(p_opt, trues)
  m_base <- eval_group(p_base, trues)
  cl <- ceilings[[rg]]
  cat(sprintf("\n=== %s (N=%d, %.1fs) ===\n", rg, N_cal, dt))
  cat(sprintf("Ceiling : anc=%.4f ind=%.4f dir=%.4f xlag=%.4f prop=%.4f\n", cl[1], cl[2], cl[3], cl[4], cl[5]))
  cat(sprintf("Opt     : anc=%.4f ind=%.4f dir=%.4f xlag=%.4f prop=%.4f\n", m_opt[1], m_opt[2], m_opt[3], m_opt[4], m_opt[5]))
  cat(sprintf("Opt/Ceil: anc=%.2f   ind=%.2f   dir=%.2f   xlag=%.2f   prop=%.2f\n",
      m_opt[1]/cl[1], m_opt[2]/cl[2], m_opt[3]/cl[3], m_opt[4]/cl[4], m_opt[5]/cl[5]))
  cat(sprintf("Base    : anc=%.4f ind=%.4f dir=%.4f xlag=%.4f prop=%.4f\n", m_base[1], m_base[2], m_base[3], m_base[4], m_base[5]))
  cat(sprintf("Base/Cl : anc=%.2f   ind=%.2f   dir=%.2f   xlag=%.2f   prop=%.2f\n",
      m_base[1]/cl[1], m_base[2]/cl[2], m_base[3]/cl[3], m_base[4]/cl[4], m_base[5]/cl[5]))
  all_trues <- c(all_trues, trues); all_opt <- c(all_opt, p_opt); all_base <- c(all_base, p_base)
}
m_opt <- eval_group(all_opt, all_trues)
m_base <- eval_group(all_base, all_trues)
cl <- ceilings[["Pooled"]]
cat("\n=== POOLED ===\n")
cat(sprintf("Ceiling : anc=%.4f ind=%.4f dir=%.4f xlag=%.4f prop=%.4f\n", cl[1], cl[2], cl[3], cl[4], cl[5]))
cat(sprintf("Opt     : anc=%.4f ind=%.4f dir=%.4f xlag=%.4f prop=%.4f\n", m_opt[1], m_opt[2], m_opt[3], m_opt[4], m_opt[5]))
cat(sprintf("Opt/Ceil: anc=%.2f   ind=%.2f   dir=%.2f   xlag=%.2f   prop=%.2f\n",
    m_opt[1]/cl[1], m_opt[2]/cl[2], m_opt[3]/cl[3], m_opt[4]/cl[4], m_opt[5]/cl[5]))
cat(sprintf("Base    : anc=%.4f ind=%.4f dir=%.4f xlag=%.4f prop=%.4f\n", m_base[1], m_base[2], m_base[3], m_base[4], m_base[5]))
cat(sprintf("Base/Cl : anc=%.2f   ind=%.2f   dir=%.2f   xlag=%.2f   prop=%.2f\n",
    m_base[1]/cl[1], m_base[2]/cl[2], m_base[3]/cl[3], m_base[4]/cl[4], m_base[5]/cl[5]))
