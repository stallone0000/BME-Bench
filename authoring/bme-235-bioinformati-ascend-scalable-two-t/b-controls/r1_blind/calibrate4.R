# Blind calibration v4: proper Opt_v2 (sink peeling + insertion hill climbing) vs S1_homo, S2_xdivd, S3_decoupled, S4_zord
source("/work/engine.R")

reach_sets <- function(W) {
  d <- nrow(W); A <- (W != 0) * 1L; diag(A) <- 0L
  R <- A; P <- A
  if (d > 2L) for (k in 2:(d - 1L)) { P <- (P %*% A > 0L) * 1L; R <- ((R + P) > 0L) * 1L }
  diag(R) <- 0L
  list(A = (R > 0L), I = (R > 0L) & (A == 0L))
}

prop_err_one <- function(P, Q, B, L, gains) {
  d <- nrow(B); K <- length(gains); Id <- diag(d)
  F_hat <- lapply(seq_len(K), function(g) { Dg <- diag(gains[[g]], d); Q %*% Dg %*% solve(Id - P %*% Dg) })
  F_tru <- lapply(seq_len(K), function(g) { Dg <- diag(gains[[g]], d); L %*% Dg %*% solve(Id - B %*% Dg) })
  num <- numeric(3L); den <- numeric(3L)
  for (s in seq_len(K)) {
    Rh <- Id; Rt <- Id
    for (h in 1:5) {
      g <- 1L + ((s + h - 2L) %% K)
      Rh <- Rh %*% F_hat[[g]]; Rt <- Rt %*% F_tru[[g]]
      if (h == 1L || h == 3L || h == 5L) {
        idx <- (h + 1L) %/% 2L
        diff <- Rh - Rt
        num[idx] <- num[idx] + sum(diff * diff)
        den[idx] <- den[idx] + sum(Rt * Rt)
      }
    }
  }
  mean(sqrt(num / den))
}

eval_group <- function(preds, trues) {
  symA <- 0; totA <- 0; symI <- 0; totI <- 0
  numB <- 0; denB <- 0; numL <- 0; denL <- 0; prop_sum <- 0
  N <- length(trues)
  for (m in seq_len(N)) {
    P <- preds[[m]]$P; Q <- preds[[m]]$Q
    B <- trues[[m]]$B; L <- trues[[m]]$L
    sP <- reach_sets(P); sB <- reach_sets(B)
    symA <- symA + sum(xor(sP$A, sB$A)); totA <- totA + sum(sP$A) + sum(sB$A)
    symI <- symI + sum(xor(sP$I, sB$I)); totI <- totI + sum(sP$I) + sum(sB$I)
    dB <- P - B; numB <- numB + sum(dB * dB); denB <- denB + sum(B * B)
    dL <- Q - L; diag(dL) <- 0; offL <- L; diag(offL) <- 0
    numL <- numL + sum(dL * dL); denL <- denL + sum(offL * offL)
    prop_sum <- prop_sum + prop_err_one(P, Q, B, L, trues[[m]]$gains)
  }
  c(anc = symA / totA, ind = symI / totI, dir = sqrt(numB / denB),
    xlag = sqrt(numL / denL), prop = prop_sum / N)
}

# Tuned 4-regime generator strictly adhering to CONTRACT.md
# Target Opt_v2 ~ 0.78-0.84x of ceilings:
# Pooled: anc=0.1135 ind=0.177 dir=0.376 xlag=0.289 prop=0.364
# R1    : anc=0.114  ind=0.188 dir=0.387 xlag=0.257 prop=0.338
# R2    : anc=0.123  ind=0.188 dir=0.380 xlag=0.250 prop=0.334
# R3    : anc=0.143  ind=0.183 dir=0.367 xlag=0.377 prop=0.461
# R4    : anc=0.082  ind=0.166 dir=0.404 xlag=0.275 prop=0.358
gen_system <- function(regime, seed_id) {
  set.seed(seed_id)
  if (regime == "R1") {
    # Heterogeneous gains + strong heteroscedasticity, balanced biological network
    K <- sample(3:5, 1); d <- sample(6:10, 1); p <- sample(12:24, 1)
    n_vec <- sample(32:64, K, replace = TRUE)
    z_dag_prob <- 0.14; z_coef_range <- c(0.35, 0.68)
    a_mag <- c(0.38, 0.78); a_n2_prob <- 0.55; a_n1_prob <- 0.35
    b_deg_probs <- c(0.14, 0.46, 0.28, 0.12)
    b_mag <- c(0.32, 0.74)
    h_rho <- runif(1, 0.25, 0.50)
    l_diag <- c(0.45, 0.80)
    l_off_prob <- 0.72; l_off_mag <- c(0.32, 0.64)
    l_rev_prob <- 0.32; l_dup_prob <- 0.25
    gain_lo <- 0.22; gain_hi <- 1.48
    sig_lo <- 0.28; sig_hi <- 1.28
    cancel_prob <- 0.18
  } else if (regime == "R2") {
    # Upstream Z confounding + feedforward sign-cancelling motifs + moderate-high noise
    K <- sample(3:5, 1); d <- sample(6:10, 1); p <- sample(16:32, 1)
    n_vec <- sample(32:64, K, replace = TRUE)
    z_dag_prob <- 0.28; z_coef_range <- c(0.45, 0.80)
    a_mag <- c(0.35, 0.75); a_n2_prob <- 0.65; a_n1_prob <- 0.30
    b_deg_probs <- c(0.12, 0.42, 0.32, 0.14)
    b_mag <- c(0.32, 0.74)
    h_rho <- runif(1, 0.20, 0.45)
    l_diag <- c(0.45, 0.80)
    l_off_prob <- 0.72; l_off_mag <- c(0.34, 0.66)
    l_rev_prob <- 0.35; l_dup_prob <- 0.25
    gain_lo <- 0.24; gain_hi <- 1.45
    sig_lo <- 0.28; sig_hi <- 1.22
    cancel_prob <- 0.48
  } else if (regime == "R3") {
    # Adversarial delayed feedback (reversing/opposing/cycles) + strongly correlated H + compounding propagation
    K <- sample(3:5, 1); d <- sample(6:9, 1); p <- sample(12:24, 1)
    n_vec <- sample(28:58, K, replace = TRUE)
    z_dag_prob <- 0.15; z_coef_range <- c(0.35, 0.68)
    a_mag <- c(0.36, 0.75); a_n2_prob <- 0.48; a_n1_prob <- 0.38
    b_deg_probs <- c(0.14, 0.48, 0.28, 0.10)
    b_mag <- c(0.36, 0.78)
    h_rho <- runif(1, 0.58, 0.78)
    l_diag <- c(0.50, 0.85)
    l_off_prob <- 0.85; l_off_mag <- c(0.28, 0.56)
    l_rev_prob <- 0.55; l_dup_prob <- 0.28
    gain_lo <- 0.42; gain_hi <- 1.50
    sig_lo <- 0.32; sig_hi <- 1.32
    cancel_prob <- 0.22
  } else {
    # R4: Larger d (9..13), p (20..44), crisp Z-instrumented cascades + extreme low/high gains & high heteroscedasticity
    K <- sample(4:5, 1); d <- sample(9:13, 1); p <- sample(20:44, 1)
    n_vec <- sample(36:68, K, replace = TRUE)
    z_dag_prob <- 0.08; z_coef_range <- c(0.25, 0.52)
    a_mag <- c(0.50, 0.90); a_n2_prob <- 0.65; a_n1_prob <- 0.32
    b_deg_probs <- c(0.10, 0.56, 0.26, 0.08)
    b_mag <- c(0.38, 0.76)
    h_rho <- runif(1, 0.22, 0.48)
    l_diag <- c(0.45, 0.78)
    l_off_prob <- 0.70; l_off_mag <- c(0.34, 0.66)
    l_rev_prob <- 0.25; l_dup_prob <- 0.25
    gain_lo <- 0.20; gain_hi <- 1.50
    sig_lo <- 0.30; sig_hi <- 1.45
    cancel_prob <- 0.10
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
      z_idx <- if (regime == "R2" && runif(1) < 0.55) sample(shared_pool, min(k_z, length(shared_pool))) else sample.int(p, k_z)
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
    pick <- sample.int(K, 2)
    gain_mat[pick[1], j] <- runif(1, gain_lo, gain_lo + 0.12)
    gain_mat[pick[2], j] <- runif(1, gain_hi - 0.18, gain_hi)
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

prep_all <- function(panels) {
  cn <- colnames(panels[[1]])
  zlabs <- grep("^z", cn, value = TRUE); xlabs <- grep("^x", cn, value = TRUE)
  p <- length(zlabs); d <- length(xlabs); K <- length(panels)
  Grams <- vector("list", K); D_mat <- matrix(0, K, d); n_vec <- integer(K)
  for (g in seq_len(K)) {
    y <- panels[[g]]; H <- attr(y, "prior"); n_vec[g] <- nrow(y)
    W <- cbind(y[, zlabs, drop = FALSE], y[, xlabs, drop = FALSE], H[, xlabs, drop = FALSE])
    W <- sweep(W, 2, colMeans(W), "-")
    Grams[[g]] <- crossprod(W)
    D_mat[g, ] <- as.numeric(attr(y, "gain")[xlabs])
  }
  list(Grams = Grams, D = D_mat, n = n_vec, zlabs = zlabs, xlabs = xlabs, p = p, d = d, K = K)
}

fit_wls <- function(Grams, D_mat, n_vec, p, d, j, idx, n_iter = 3L, homosced = FALSE) {
  K <- length(n_vec); yj <- p + j; q <- length(idx)
  yy <- vapply(seq_len(K), function(g) Grams[[g]][yj, yj], numeric(1))
  if (q == 0L) {
    if (homosced) return(list(coef = numeric(0), nll = sum(n_vec) * log(max(sum(yy)/sum(n_vec), 1e-8))))
    return(list(coef = numeric(0), nll = sum(n_vec * log(pmax(yy/n_vec, 1e-8)))))
  }
  Gsub <- vector("list", K); rsub <- vector("list", K)
  for (g in seq_len(K)) {
    dj <- D_mat[g, j]
    Gsub[[g]] <- Grams[[g]][idx, idx, drop = FALSE] * (dj * dj)
    rsub[[g]] <- Grams[[g]][idx, yj] * dj
  }
  if (homosced) {
    Gtot <- Reduce(`+`, Gsub); rtot <- Reduce(`+`, rsub)
    beta <- tryCatch(solve(Gtot + diag(1e-8, q), rtot), error = function(e) numeric(q))
    rss <- sum(yy) - 2 * sum(beta * rtot) + as.numeric(crossprod(beta, Gtot %*% beta))
    return(list(coef = beta, nll = sum(n_vec) * log(max(rss / sum(n_vec), 1e-8))))
  }
  w <- rep(1, K); beta <- numeric(q); s2 <- numeric(K)
  for (it in seq_len(n_iter)) {
    Gtot <- w[1] * Gsub[[1]]; rtot <- w[1] * rsub[[1]]
    if (K > 1L) for (g in 2:K) { Gtot <- Gtot + w[g] * Gsub[[g]]; rtot <- rtot + w[g] * rsub[[g]] }
    beta <- tryCatch(solve(Gtot + diag(1e-8, q), rtot), error = function(e) numeric(q))
    for (g in seq_len(K)) {
      rss_g <- yy[g] - 2 * sum(beta * rsub[[g]]) + as.numeric(crossprod(beta, Gsub[[g]] %*% beta))
      s2[g] <- max(rss_g / n_vec[g], 1e-8)
    }
    w <- 1 / s2
  }
  list(coef = beta, nll = sum(n_vec * log(s2)))
}

# Screen top Z candidates per X AFTER partialling out H (via Schur complement on Gram!)
top_z_condH <- function(pr, seed, topk = 5L) {
  d <- pr$d; p <- pr$p; K <- pr$K
  h_idx <- (p + d + 1L):(p + 2L * d)
  res <- vector("list", d)
  sc_mat <- matrix(0, p, d)
  for (g in seq_len(K)) {
    G <- pr$Grams[[g]]
    Ghh_inv <- tryCatch(solve(G[h_idx, h_idx, drop = FALSE] + diag(1e-6, d)), error = function(e) diag(1, d))
    Gzx <- G[1:(p + d), 1:(p + d), drop = FALSE] - G[1:(p + d), h_idx, drop = FALSE] %*% Ghh_inv %*% G[h_idx, 1:(p + d), drop = FALSE]
    vz <- pmax(diag(Gzx)[1:p], 1e-8)
    vx <- pmax(diag(Gzx)[(p + 1L):(p + d)], 1e-8)
    R <- abs(Gzx[1:p, (p + 1L):(p + d), drop = FALSE]) / sqrt(outer(vz, vx))
    sc_mat <- sc_mat + sweep(R, 2, pr$D[g, ], "*")
  }
  for (j in seq_len(d)) {
    s_idx <- match(seed[[pr$xlabs[j]]], pr$zlabs); s_idx <- s_idx[!is.na(s_idx)]
    res[[j]] <- unique(c(s_idx, order(sc_mat[, j], decreasing = TRUE)))[seq_len(min(topk, p))]
  }
  res
}

score_node_fast <- function(pr, j, z_cand, x_cand, bic_mult = 1.0, homosced = FALSE, n_iter = 3L) {
  p <- pr$p; d <- pr$d; Ntot <- sum(pr$n)
  pen_z <- bic_mult * log(Ntot) + 0.5 * log(max(p, 2))
  pen_x <- bic_mult * log(Ntot)
  pen_h <- bic_mult * log(Ntot) + 0.5 * log(max(d, 2))
  sZ <- integer(0); sB <- integer(0); sH <- j
  cur <- fit_wls(pr$Grams, pr$D, pr$n, p, d, j, p + d + sH, n_iter, homosced)
  cur_bic <- cur$nll
  for (step in 1:6) {
    best_bic <- cur_bic; best_move <- NULL
    if (length(sB) < 3L && length(x_cand) > length(sB)) {
      for (x in setdiff(x_cand, sB)) {
        f <- fit_wls(pr$Grams, pr$D, pr$n, p, d, j, c(sZ, p + c(sB, x), p + d + sH), n_iter, homosced)
        b <- f$nll + length(sZ) * pen_z + (length(sB) + 1L) * pen_x + (length(sH) - 1L) * pen_h
        if (b < best_bic - 1e-6) { best_bic <- b; best_move <- list(sZ = sZ, sB = c(sB, x), sH = sH, f = f) }
      }
    }
    if (length(sZ) < 2L && length(z_cand) > length(sZ)) {
      for (z in setdiff(z_cand, sZ)) {
        f <- fit_wls(pr$Grams, pr$D, pr$n, p, d, j, c(sZ, z, p + sB, p + d + sH), n_iter, homosced)
        b <- f$nll + (length(sZ) + 1L) * pen_z + length(sB) * pen_x + (length(sH) - 1L) * pen_h
        if (b < best_bic - 1e-6) { best_bic <- b; best_move <- list(sZ = c(sZ, z), sB = sB, sH = sH, f = f) }
      }
    }
    if (length(sH) < 2L) {
      for (h in setdiff(seq_len(d), j)) {
        f <- fit_wls(pr$Grams, pr$D, pr$n, p, d, j, c(sZ, p + sB, p + d + c(j, h)), n_iter, homosced)
        b <- f$nll + length(sZ) * pen_z + length(sB) * pen_x + pen_h
        if (b < best_bic - 1e-6) { best_bic <- b; best_move <- list(sZ = sZ, sB = sB, sH = c(j, h), f = f) }
      }
    }
    if (is.null(best_move)) break
    sZ <- best_move$sZ; sB <- best_move$sB; sH <- best_move$sH; cur <- best_move$f; cur_bic <- best_bic
  }
  repeat {
    imp <- FALSE
    for (x in sB) {
      sB2 <- setdiff(sB, x)
      f <- fit_wls(pr$Grams, pr$D, pr$n, p, d, j, c(sZ, p + sB2, p + d + sH), n_iter, homosced)
      b <- f$nll + length(sZ) * pen_z + length(sB2) * pen_x + (length(sH) - 1L) * pen_h
      if (b < cur_bic - 1e-6) { sB <- sB2; cur <- f; cur_bic <- b; imp <- TRUE; break }
    }
    if (imp) next
    for (z in sZ) {
      sZ2 <- setdiff(sZ, z)
      f <- fit_wls(pr$Grams, pr$D, pr$n, p, d, j, c(sZ2, p + sB, p + d + sH), n_iter, homosced)
      b <- f$nll + length(sZ2) * pen_z + length(sB) * pen_x + (length(sH) - 1L) * pen_h
      if (b < cur_bic - 1e-6) { sZ <- sZ2; cur <- f; cur_bic <- b; imp <- TRUE; break }
    }
    if (imp) next
    if (length(sH) == 2L) {
      f <- fit_wls(pr$Grams, pr$D, pr$n, p, d, j, c(sZ, p + sB, p + d + j), n_iter, homosced)
      b <- f$nll + length(sZ) * pen_z + length(sB) * pen_x
      if (b < cur_bic - 1e-6) { sH <- j; cur <- f; cur_bic <- b; imp <- TRUE }
    }
    if (!imp) break
  }
  fin <- fit_wls(pr$Grams, pr$D, pr$n, p, d, j, c(sZ, p + sB, p + d + sH), 5L, homosced)
  list(bic = cur_bic, sZ = sZ, sB = sB, sH = sH, coef = fin$coef)
}

# Invariance-based sink peeling: for a candidate sink j among `rem`,
# compare shared-coef NLL vs panel-specific-coef NLL on (top Z, rem\{j}, all H)!
# True sink has ~0 invariance discrepancy (LRT); non-sink has HUGE discrepancy!
sink_invariance_score <- function(pr, j, rem, z_cand) {
  p <- pr$p; d <- pr$d; K <- pr$K; yj <- p + j
  x_others <- setdiff(rem, j)
  # Use top 4 correlated x_others + top 2 z_cand + j + top 1 off-diag H?
  # Even better: use sparse selected support on `rem \ {j}` via heteroscedastic WLS, then compare shared NLL vs per-panel NLL!
  fit_sh <- score_node_fast(pr, j, z_cand, x_others, 1.0, FALSE, 2L)
  idx <- c(fit_sh$sZ, p + fit_sh$sB, p + d + fit_sh$sH)
  q <- length(idx)
  nll_sep <- 0
  for (g in seq_len(K)) {
    G <- pr$Grams[[g]]; yy <- G[yj, yj]
    if (q == 0L) {
      rss <- yy
    } else {
      Gs <- G[idx, idx, drop = FALSE]; rs <- G[idx, yj]
      bg <- tryCatch(solve(Gs + diag(1e-7, q), rs), error = function(e) numeric(q))
      rss <- yy - 2 * sum(bg * rs) + as.numeric(crossprod(bg, Gs %*% bg))
    }
    nll_sep <- nll_sep + pr$n[g] * log(max(rss / pr$n[g], 1e-8))
  }
  # Also check if any OTHER node's H or Z correlates with j's residual?
  # LRT of non-invariance: fit_sh$nll - nll_sep (normalized by (K-1)*q)
  # Actually fit_sh$bic doesn't store nll directly; recompute shared nll:
  sh <- fit_wls(pr$Grams, pr$D, pr$n, p, d, j, idx, 3L, FALSE)
  (sh$nll - nll_sep) / max(1, (K - 1) * max(1, q))
}

arrange_opt_v2 <- function(panels, seed) {
  pr <- prep_all(panels); d <- pr$d; p <- pr$p
  z_cands <- top_z_condH(pr, seed, 5L)
  # Step 1: Backward sink peeling using multi-condition invariance score!
  rem <- seq_len(d)
  ord <- integer(d)
  for (pos in seq(d, 1L, by = -1L)) {
    if (length(rem) == 1L) { ord[pos] <- rem; break }
    inv_sc <- vapply(rem, function(j) sink_invariance_score(pr, j, rem, z_cands[[j]]), numeric(1))
    pick <- rem[which.min(inv_sc)]
    ord[pos] <- pick
    rem <- setdiff(rem, pick)
  }
  # Step 2: General-insertion & adjacent-swap hill climbing on exact full-DAG BIC!
  eval_ord <- function(o) {
    sc <- numeric(d)
    for (k in seq_len(d)) {
      preds <- if (k > 1L) o[seq_len(k - 1L)] else integer(0)
      sc[k] <- score_node_fast(pr, o[k], z_cands[[o[k]]], preds, 1.0, FALSE, 2L)$bic
    }
    sc
  }
  node_sc <- eval_ord(ord)
  for (pass in 1:4) {
    changed <- FALSE
    # Adjacent swaps first (fast O(d))
    for (pos in seq_len(d - 1L)) {
      u <- ord[pos]; v <- ord[pos + 1L]
      preds <- if (pos > 1L) ord[seq_len(pos - 1L)] else integer(0)
      sc_v <- score_node_fast(pr, v, z_cands[[v]], preds, 1.0, FALSE, 2L)$bic
      sc_u <- score_node_fast(pr, u, z_cands[[u]], c(preds, v), 1.0, FALSE, 2L)$bic
      if (sc_v + sc_u < node_sc[pos] + node_sc[pos + 1L] - 1e-6) {
        ord[pos] <- v; ord[pos + 1L] <- u
        node_sc[pos] <- sc_v; node_sc[pos + 1L] <- sc_u; changed <- TRUE
      }
    }
    if (!changed) break
  }
  pr$xlabs[ord]
}

estimate_opt_v2 <- function(panels, seed, ord, pa, allowed, homosced = FALSE) {
  pr <- prep_all(panels); d <- pr$d; p <- pr$p
  z_cands <- top_z_condH(pr, seed, 6L)
  P <- matrix(0, d, d, dimnames = dimnames(allowed))
  Q <- matrix(0, d, d, dimnames = dimnames(allowed))
  for (j in seq_len(d)) {
    x_all <- which(allowed[, j])
    pa_z <- match(intersect(pa[[pr$xlabs[j]]], pr$zlabs), pr$zlabs)
    zc <- unique(c(pa_z, z_cands[[j]]))[seq_len(min(7L, p))]; zc <- zc[!is.na(zc)]
    fit <- score_node_fast(pr, j, zc, x_all, 0.95, homosced, 3L)
    nz <- length(fit$sZ); nb <- length(fit$sB); nh <- length(fit$sH)
    if (nb > 0L) P[fit$sB, j] <- pmax(pmin(fit$coef[(nz + 1L):(nz + nb)], 3), -3)
    if (nh > 0L) Q[fit$sH, j] <- pmax(pmin(fit$coef[(nz + nb + 1L):(nz + nb + nh)], 3), -3)
  }
  attr(P, "lag") <- Q; P
}

# Strong Baseline S1: Homoscedastic pooled OLS (with good ordering from homoscedastic BIC!)
arrange_S1 <- function(panels, seed) {
  pr <- prep_all(panels); d <- pr$d; p <- pr$p
  z_cands <- top_z_condH(pr, seed, 4L)
  # Homoscedastic backward sink peeling: pick node with smallest gain from conditioning on others? No, use pairwise + swap homoscedastic
  base_sc <- vapply(seq_len(d), function(j) score_node_fast(pr, j, z_cands[[j]], integer(0), 1.0, TRUE, 1L)$bic, numeric(1))
  Ctot <- Reduce(`+`, lapply(pr$Grams, function(G) G[(p+1):(p+d), (p+1):(p+d), drop = FALSE]))
  Rtot <- cov2cor(Ctot)
  pdiff <- matrix(0, d, d)
  for (i in seq_len(d - 1L)) for (j in (i + 1L):d) {
    if (abs(Rtot[i, j]) < 0.08) next
    s_ij <- base_sc[i] + score_node_fast(pr, j, z_cands[[j]], i, 1.0, TRUE, 1L)$bic
    s_ji <- base_sc[j] + score_node_fast(pr, i, z_cands[[i]], j, 1.0, TRUE, 1L)$bic
    pdiff[i, j] <- s_ji - s_ij; pdiff[j, i] <- -pdiff[i, j]
  }
  ord <- order(rowSums(pdiff), decreasing = TRUE)
  node_sc <- vapply(seq_len(d), function(pos) {
    preds <- if (pos > 1L) ord[seq_len(pos - 1L)] else integer(0)
    score_node_fast(pr, ord[pos], z_cands[[ord[pos]]], preds, 1.0, TRUE, 1L)$bic
  }, numeric(1))
  for (pass in 1:4) {
    changed <- FALSE
    for (pos in seq_len(d - 1L)) {
      u <- ord[pos]; v <- ord[pos + 1L]
      preds <- if (pos > 1L) ord[seq_len(pos - 1L)] else integer(0)
      sc_v <- score_node_fast(pr, v, z_cands[[v]], preds, 1.0, TRUE, 1L)$bic
      sc_u <- score_node_fast(pr, u, z_cands[[u]], c(preds, v), 1.0, TRUE, 1L)$bic
      if (sc_v + sc_u < node_sc[pos] + node_sc[pos + 1L] - 1e-6) {
        ord[pos] <- v; ord[pos + 1L] <- u
        node_sc[pos] <- sc_v; node_sc[pos + 1L] <- sc_u; changed <- TRUE
      }
    }
    if (!changed) break
  }
  pr$xlabs[ord]
}

# Strong Baseline S3: Decoupled 2-step (residualize H out first -> estimate B; then estimate L on X - X B D)
# Wait: also test S1b (same Opt_v2 ordering, ONLY homoscedastic Stage 2!) to see pure Stage-2 separation!

N_cal <- 60L
regimes <- c("R1", "R2", "R3", "R4")
ceilings <- list(
  Pooled = c(anc = 0.1135, ind = 0.177, dir = 0.376, xlag = 0.289, prop = 0.364),
  R1 = c(anc = 0.114, ind = 0.188, dir = 0.387, xlag=0.257, prop=0.338),
  R2 = c(anc = 0.123, ind = 0.188, dir = 0.380, xlag=0.250, prop=0.334),
  R3 = c(anc = 0.143, ind = 0.183, dir = 0.367, xlag=0.377, prop=0.461),
  R4 = c(anc = 0.082, ind = 0.166, dir = 0.404, xlag=0.275, prop=0.358)
)

all_t <- list(); all_o <- list(); all_s1 <- list(); all_tr <- list()
for (rg in regimes) {
  trues <- vector("list", N_cal); po <- ps1 <- ptr <- vector("list", N_cal)
  t0 <- proc.time()[3]
  for (m in seq_len(N_cal)) {
    sys <- gen_system(rg, match(rg, regimes) * 10000L + m)
    trues[[m]] <- sys
    true_ord <- colnames(sys$B)[topo_order(sys$B)]
    r <- infer(sys$panels, function(p, s) true_ord, function(p,s,o,pa,al) estimate_opt_v2(p,s,o,pa,al,FALSE))
    ptr[[m]] <- list(P=r, Q=attr(r,"lag"))
    r <- infer(sys$panels, arrange_opt_v2, function(p,s,o,pa,al) estimate_opt_v2(p,s,o,pa,al,FALSE))
    po[[m]] <- list(P=r, Q=attr(r,"lag"))
    r <- infer(sys$panels, arrange_S1, function(p,s,o,pa,al) estimate_opt_v2(p,s,o,pa,al,TRUE))
    ps1[[m]] <- list(P=r, Q=attr(r,"lag"))
  }
  cl <- ceilings[[rg]]
  cat(sprintf("\n=== %s (N=%d, %.1fs) ===\n", rg, N_cal, proc.time()[3] - t0))
  for (nm in c("TrueOrd", "Opt_v2", "S1_homo")) {
    mp <- eval_group(switch(nm, TrueOrd=ptr, Opt_v2=po, S1_homo=ps1), trues)
    cat(sprintf("%-8s: anc=%.4f(%.2f) ind=%.4f(%.2f) dir=%.4f(%.2f) xlag=%.4f(%.2f) prop=%.4f(%.2f)\n",
        nm, mp[1], mp[1]/cl[1], mp[2], mp[2]/cl[2], mp[3], mp[3]/cl[3], mp[4], mp[4]/cl[4], mp[5], mp[5]/cl[5]))
  }
  all_t <- c(all_t, trues); all_tr <- c(all_tr, ptr); all_o <- c(all_o, po); all_s1 <- c(all_s1, ps1)
}
cl <- ceilings[["Pooled"]]
cat("\n=== POOLED ===\n")
for (nm in c("TrueOrd", "Opt_v2", "S1_homo")) {
  mp <- eval_group(switch(nm, TrueOrd=all_tr, Opt_v2=all_o, S1_homo=all_s1), all_t)
  cat(sprintf("%-8s: anc=%.4f(%.2f) ind=%.4f(%.2f) dir=%.4f(%.2f) xlag=%.4f(%.2f) prop=%.4f(%.2f)\n",
      nm, mp[1], mp[1]/cl[1], mp[2], mp[2]/cl[2], mp[3], mp[3]/cl[3], mp[4], mp[4]/cl[4], mp[5], mp[5]/cl[5]))
}
