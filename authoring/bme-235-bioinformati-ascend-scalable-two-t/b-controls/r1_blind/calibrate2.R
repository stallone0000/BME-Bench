# Fast blind calibration v2: tune R1-R4 strictly from CONTRACT.md and test Opt vs S1..S4
source("/work/engine.R")

reach_sets <- function(W) {
  d <- nrow(W)
  A <- (W != 0) * 1L
  diag(A) <- 0L
  R <- A; P <- A
  if (d > 2L) {
    for (k in 2:(d - 1L)) {
      P <- (P %*% A > 0L) * 1L
      R <- ((R + P) > 0L) * 1L
    }
  }
  diag(R) <- 0L
  list(A = (R > 0L), I = (R > 0L) & (A == 0L))
}

prop_err_one <- function(P, Q, B, L, gains) {
  d <- nrow(B); K <- length(gains); Id <- diag(d)
  F_hat <- lapply(seq_len(K), function(g) { Dg <- diag(gains[[g]], d); Q %*% Dg %*% solve(Id - P %*% Dg) })
  F_tru <- lapply(seq_len(K), function(g) { Dg <- diag(gains[[g]], d); L %*% Dg %*% solve(Id - B %*% Dg) })
  horizons <- c(1L, 3L, 5L)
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
gen_system <- function(regime, seed_id) {
  set.seed(seed_id)
  if (regime == "R1") {
    # R1: Strong heteroscedastic noise + wide gain shifts, balanced topology
    # Ceilings: anc=0.114, ind=0.188, dir=0.387, xlag=0.257, prop=0.338
    K <- sample(3:5, 1)
    d <- sample(6:9, 1)
    p <- sample(12:22, 1)
    n_vec <- sample(44:78, K, replace = TRUE)
    z_dag_prob <- 0.10; z_coef_range <- c(0.30, 0.60)
    a_mag <- c(0.55, 0.95); a_n2_prob <- 0.55; a_n1_prob <- 0.40
    b_deg_probs <- c(0.15, 0.50, 0.25, 0.10)
    b_mag <- c(0.45, 0.85)
    h_rho <- runif(1, 0.20, 0.45)
    l_diag <- c(0.45, 0.80)
    l_off_prob <- 0.72; l_off_mag <- c(0.42, 0.75)
    l_rev_prob <- 0.30; l_dup_prob <- 0.25
    gain_lo <- 0.25; gain_hi <- 1.45
    sig_lo <- 0.22; sig_hi <- 1.25   # Strong heteroscedasticity (~5.7x SD, 32x var!)
    cancel_prob <- 0.15
  } else if (regime == "R2") {
    # R2: Upstream Z confounding + feedforward sign-cancelling motifs + heteroscedastic gains
    # Ceilings: anc=0.123, ind=0.188, dir=0.380, xlag=0.250, prop=0.334
    K <- sample(3:5, 1)
    d <- sample(6:9, 1)
    p <- sample(14:26, 1)
    n_vec <- sample(46:80, K, replace = TRUE)
    z_dag_prob <- 0.22; z_coef_range <- c(0.40, 0.75)
    a_mag <- c(0.52, 0.90); a_n2_prob <- 0.65; a_n1_prob <- 0.30
    b_deg_probs <- c(0.12, 0.46, 0.30, 0.12)
    b_mag <- c(0.45, 0.85)
    h_rho <- runif(1, 0.20, 0.42)
    l_diag <- c(0.45, 0.78)
    l_off_prob <- 0.72; l_off_mag <- c(0.44, 0.76)
    l_rev_prob <- 0.35; l_dup_prob <- 0.25
    gain_lo <- 0.25; gain_hi <- 1.45
    sig_lo <- 0.22; sig_hi <- 1.20
    cancel_prob <- 0.45
  } else if (regime == "R3") {
    # R3: Adversarial delayed feedback (reversing/opposing/cycles) + strongly correlated H + high-gain propagation
    # Ceilings: anc=0.143, ind=0.183, dir=0.367, xlag=0.377, prop=0.461
    K <- sample(3:5, 1)
    d <- sample(6:9, 1)
    p <- sample(12:22, 1)
    n_vec <- sample(40:72, K, replace = TRUE)
    z_dag_prob <- 0.12; z_coef_range <- c(0.30, 0.65)
    a_mag <- c(0.48, 0.85); a_n2_prob <- 0.50; a_n1_prob <- 0.40
    b_deg_probs <- c(0.14, 0.48, 0.28, 0.10)
    b_mag <- c(0.48, 0.88)
    h_rho <- runif(1, 0.55, 0.75)
    l_diag <- c(0.55, 0.85)
    l_off_prob <- 0.82; l_off_mag <- c(0.38, 0.68)
    l_rev_prob <- 0.52; l_dup_prob <- 0.30
    gain_lo <- 0.40; gain_hi <- 1.50
    sig_lo <- 0.26; sig_hi <- 1.25
    cancel_prob <- 0.20
  } else {
    # R4: High-dim (d=9..13, p=20..40) with clean cascades + extreme low/high gains & heteroscedasticity
    # Ceilings: anc=0.082, ind=0.166, dir=0.404, xlag=0.275, prop=0.358
    K <- sample(4:5, 1)
    d <- sample(9:13, 1)
    p <- sample(20:38, 1)
    n_vec <- sample(56:90, K, replace = TRUE)
    z_dag_prob <- 0.08; z_coef_range <- c(0.25, 0.55)
    a_mag <- c(0.60, 1.00); a_n2_prob <- 0.65; a_n1_prob <- 0.35
    b_deg_probs <- c(0.10, 0.58, 0.24, 0.08)  # sparser/cleaner cascade -> crisp ordering & indirect paths!
    b_mag <- c(0.50, 0.90)
    h_rho <- runif(1, 0.20, 0.45)
    l_diag <- c(0.45, 0.78)
    l_off_prob <- 0.68; l_off_mag <- c(0.45, 0.78)
    l_rev_prob <- 0.25; l_dup_prob <- 0.25
    gain_lo <- 0.20; gain_hi <- 1.50
    sig_lo <- 0.25; sig_hi <- 1.45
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
        p_sorted <- sort(pars)
        u <- p_sorted[1]; v <- p_sorted[2]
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
      if (regime == "R2" && runif(1) < 0.55) {
        z_idx <- sample(shared_pool, min(k_z, length(shared_pool)))
      } else {
        z_idx <- sample.int(p, k_z)
      }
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
        others <- setdiff(seq_len(d), j)
        src <- others[sample.int(length(others), 1)]
      }
      L[src, j] <- sgn * runif(1, l_off_mag[1], l_off_mag[2])
    }
  }
  if (sum(L != 0) - d == 0L) L[1, 2] <- 0.5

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
  if (regime == "R3") {
    Sigma_H <- 0.55 * Sigma_H + 0.45 * (matrix(h_rho, d, d) + diag(1 - h_rho, d))
  }
  chol_H <- chol(Sigma_H)

  xlabs <- paste0("x", seq_len(d)); zlabs <- paste0("z", seq_len(p))
  dimnames(B) <- list(xlabs, xlabs); dimnames(L) <- list(xlabs, xlabs)

  # Strong gain contrast AND strong heteroscedasticity per target across panels!
  gain_mat <- matrix(runif(K * d, gain_lo, gain_hi), K, d)
  sig_mat <- matrix(exp(runif(K * d, log(sig_lo), log(sig_hi))), K, d)
  for (j in seq_len(d)) {
    pick <- sample.int(K, 2)
    gain_mat[pick[1], j] <- runif(1, gain_lo, gain_lo + 0.15)
    gain_mat[pick[2], j] <- runif(1, gain_hi - 0.20, gain_hi)
    spick <- sample.int(K, 2)
    sig_mat[spick[1], j] <- runif(1, sig_lo, sig_lo * 1.4)
    sig_mat[spick[2], j] <- runif(1, sig_hi * 0.78, sig_hi)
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

# ---- Shared fast prep ----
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
    if (homosced) {
      s2 <- max(sum(yy) / sum(n_vec), 1e-8)
      return(list(coef = numeric(0), nll = sum(n_vec) * log(s2)))
    }
    s2 <- pmax(yy / n_vec, 1e-8)
    return(list(coef = numeric(0), nll = sum(n_vec * log(s2))))
  }
  # Flatten per-panel Gsub, rsub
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
    s2 <- max(rss / sum(n_vec), 1e-8)
    return(list(coef = beta, nll = sum(n_vec) * log(s2)))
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

top_z_fast <- function(pr, seed, topk = 5L) {
  d <- pr$d; p <- pr$p; K <- pr$K
  res <- vector("list", d)
  for (j in seq_len(d)) {
    s_idx <- match(seed[[pr$xlabs[j]]], pr$zlabs)
    s_idx <- s_idx[!is.na(s_idx)]
    sc <- numeric(p)
    for (g in seq_len(K)) {
      G <- pr$Grams[[g]]
      cov_zx <- G[1:p, p + j]
      vz <- pmax(diag(G)[1:p], 1e-8); vx <- max(G[p + j, p + j], 1e-8)
      sc <- sc + abs(cov_zx / sqrt(vz * vx)) * pr$D[g, j]
    }
    res[[j]] <- unique(c(s_idx, order(sc, decreasing = TRUE)))[seq_len(min(topk, p))]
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
  # Backward prune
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

# ---- Opt: Heteroscedastic joint multi-condition MLE ----
make_solver <- function(homosced = FALSE, z_only_ord = FALSE, x_div_d = FALSE) {
  arrange_fn <- function(panels, seed) {
    pr <- prep_all(panels)
    d <- pr$d; p <- pr$p
    if (z_only_ord) {
      # Strong classical baseline: order by pairwise Z-instrument residual correlation after H-residualization
      K <- pr$K
      Xr <- do.call(rbind, lapply(seq_len(K), function(g) {
        y <- panels[[g]]; H <- attr(y, "prior"); dg <- as.numeric(attr(y, "gain")[pr$xlabs])
        sweep(qr.resid(qr(cbind(1, H)), y[, pr$xlabs, drop = FALSE]), 2, dg, "/")
      }))
      Zr <- do.call(rbind, lapply(seq_len(K), function(g) {
        y <- panels[[g]]; H <- attr(y, "prior")
        qr.resid(qr(cbind(1, H)), y[, pr$zlabs, drop = FALSE])
      }))
      sc <- matrix(0, d, d)
      for (i in seq_len(d)) {
        zi <- match(seed[[pr$xlabs[i]]], pr$zlabs); zi <- zi[!is.na(zi)]
        if (!length(zi)) next
        for (j in setdiff(seq_len(d), i)) {
          r_ji <- residuals(lm.fit(cbind(1, Xr[, i]), Xr[, j]))
          r_ij <- residuals(lm.fit(cbind(1, Xr[, j]), Xr[, i]))
          sc[i, j] <- sc[i, j] + max(abs(cor(Zr[, zi, drop = FALSE], r_ij))) - max(abs(cor(Zr[, zi, drop = FALSE], r_ji)))
        }
      }
      return(pr$xlabs[order(rowSums(sc) - colSums(sc), decreasing = TRUE)])
    }
    z_cands <- top_z_fast(pr, seed, 4L)
    # Fast pairwise init using 2-iter WLS
    base_sc <- vapply(seq_len(d), function(j) score_node_fast(pr, j, z_cands[[j]], integer(0), 1.0, homosced, 2L)$bic, numeric(1))
    # Only compare strongly correlated pairs
    Ctot <- Reduce(`+`, lapply(pr$Grams, function(G) G[(p+1):(p+d), (p+1):(p+d), drop = FALSE]))
    Rtot <- cov2cor(Ctot)
    pdiff <- matrix(0, d, d)
    for (i in seq_len(d - 1L)) {
      for (j in (i + 1L):d) {
        if (abs(Rtot[i, j]) < 0.08) next
        s_ij <- base_sc[i] + score_node_fast(pr, j, z_cands[[j]], i, 1.0, homosced, 2L)$bic
        s_ji <- base_sc[j] + score_node_fast(pr, i, z_cands[[i]], j, 1.0, homosced, 2L)$bic
        pdiff[i, j] <- s_ji - s_ij; pdiff[j, i] <- -pdiff[i, j]
      }
    }
    ord <- order(rowSums(pdiff), decreasing = TRUE)
    node_sc <- numeric(d)
    for (pos in seq_len(d)) {
      preds <- if (pos > 1L) ord[seq_len(pos - 1L)] else integer(0)
      node_sc[pos] <- score_node_fast(pr, ord[pos], z_cands[[ord[pos]]], preds, 1.0, homosced, 2L)$bic
    }
    for (pass in 1:4) {
      changed <- FALSE
      for (pos in seq_len(d - 1L)) {
        u <- ord[pos]; v <- ord[pos + 1L]
        preds <- if (pos > 1L) ord[seq_len(pos - 1L)] else integer(0)
        sc_v <- score_node_fast(pr, v, z_cands[[v]], preds, 1.0, homosced, 2L)$bic
        sc_u <- score_node_fast(pr, u, z_cands[[u]], c(preds, v), 1.0, homosced, 2L)$bic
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
  estimate_fn <- function(panels, seed, ord, pa, allowed) {
    pr <- prep_all(panels)
    d <- pr$d; p <- pr$p
    if (x_div_d) {
      # Unweighted OLS on X_{g,j}/d_{g,j} = Z A + X B + H L (classic trap: inflates low-gain panel noise by 1/d^2!)
      K <- pr$K; Ntot <- sum(pr$n)
      P <- matrix(0, d, d, dimnames = dimnames(allowed))
      Q <- matrix(0, d, d, dimnames = dimnames(allowed))
      Z_all <- do.call(rbind, lapply(seq_len(K), function(g) sweep(panels[[g]][, pr$zlabs, drop = FALSE], 2, colMeans(panels[[g]][, pr$zlabs, drop = FALSE]), "-")))
      X_all <- do.call(rbind, lapply(seq_len(K), function(g) sweep(panels[[g]][, pr$xlabs, drop = FALSE], 2, colMeans(panels[[g]][, pr$xlabs, drop = FALSE]), "-")))
      H_all <- do.call(rbind, lapply(seq_len(K), function(g) { H <- attr(panels[[g]], "prior")[, pr$xlabs, drop = FALSE]; sweep(H, 2, colMeans(H), "-") }))
      for (j in seq_len(d)) {
        yj <- unlist(lapply(seq_len(K), function(g) {
          v <- panels[[g]][, pr$xlabs[j]]
          (v - mean(v)) / pr$D[g, j]
        }))
        xc <- which(allowed[, j])
        zc <- match(intersect(pa[[pr$xlabs[j]]], pr$zlabs), pr$zlabs); zc <- zc[!is.na(zc)]
        if (length(zc) > 2L) zc <- zc[order(abs(cor(Z_all[, zc, drop = FALSE], yj)), decreasing = TRUE)[1:2]]
        if (length(xc) > 3L) xc <- xc[order(abs(cor(X_all[, xc, drop = FALSE], yj)), decreasing = TRUE)[1:3]]
        fit_o <- function(sZ, sB, sH) {
          M <- cbind(if (length(sZ)) Z_all[, sZ, drop = FALSE] else NULL,
                     if (length(sB)) X_all[, sB, drop = FALSE] else NULL,
                     if (length(sH)) H_all[, sH, drop = FALSE] else NULL)
          f <- lm.fit(M, yj); rss <- sum(f$residuals^2)
          list(coef = ifelse(is.na(f$coefficients), 0, f$coefficients), bic = Ntot * log(max(rss/Ntot, 1e-10)) + ncol(M) * log(Ntot))
        }
        bh <- j; bf <- fit_o(zc, xc, j)
        for (h in setdiff(seq_len(d), j)) { f <- fit_o(zc, xc, c(j, h)); if (f$bic < bf$bic) { bf <- f; bh <- c(j, h) } }
        sB <- xc
        repeat { imp <- FALSE; for (x in sB) { f <- fit_o(zc, setdiff(sB, x), bh); if (f$bic < bf$bic) { bf <- f; sB <- setdiff(sB, x); imp <- TRUE; break } }; if (!imp) break }
        nz <- length(zc); nb <- length(sB); nh <- length(bh)
        if (nb > 0L) P[sB, j] <- pmax(pmin(bf$coef[(nz+1L):(nz+nb)], 3), -3)
        if (nh > 0L) Q[bh, j] <- pmax(pmin(bf$coef[(nz+nb+1L):(nz+nb+nh)], 3), -3)
      }
      attr(P, "lag") <- Q; return(P)
    }
    z_cands <- top_z_fast(pr, seed, 5L)
    P <- matrix(0, d, d, dimnames = dimnames(allowed))
    Q <- matrix(0, d, d, dimnames = dimnames(allowed))
    for (j in seq_len(d)) {
      x_all <- which(allowed[, j])
      pa_z <- match(intersect(pa[[pr$xlabs[j]]], pr$zlabs), pr$zlabs)
      zc <- unique(c(pa_z, z_cands[[j]]))[seq_len(min(6L, p))]; zc <- zc[!is.na(zc)]
      fit <- score_node_fast(pr, j, zc, x_all, 0.95, homosced, 3L)
      nz <- length(fit$sZ); nb <- length(fit$sB); nh <- length(fit$sH)
      if (nb > 0L) P[fit$sB, j] <- pmax(pmin(fit$coef[(nz + 1L):(nz + nb)], 3), -3)
      if (nh > 0L) Q[fit$sH, j] <- pmax(pmin(fit$coef[(nz + nb + 1L):(nz + nb + nh)], 3), -3)
    }
    attr(P, "lag") <- Q
    P
  }
  list(arrange = arrange_fn, estimate = estimate_fn)
}

sol_opt <- make_solver(FALSE, FALSE, FALSE)
sol_S1  <- make_solver(TRUE,  FALSE, FALSE) # Homoscedastic pooled OLS (even with joint ordering!)
sol_S2  <- make_solver(TRUE,  FALSE, TRUE)  # X/d unweighted OLS
sol_S4  <- make_solver(FALSE, TRUE,  FALSE) # Z-only ordering + heteroscedastic WLS

N_cal <- 80L
regimes <- c("R1", "R2", "R3", "R4")
ceilings <- list(
  Pooled = c(anc = 0.1135, ind = 0.177, dir = 0.376, xlag = 0.289, prop = 0.364),
  R1 = c(anc = 0.114, ind = 0.188, dir = 0.387, xlag = 0.257, prop = 0.338),
  R2 = c(anc = 0.123, ind = 0.188, dir = 0.380, xlag = 0.250, prop = 0.334),
  R3 = c(anc = 0.143, ind = 0.183, dir = 0.367, xlag = 0.377, prop = 0.461),
  R4 = c(anc = 0.082, ind = 0.166, dir = 0.404, xlag = 0.275, prop = 0.358)
)

all_t <- list(); all_o <- list(); all_s1 <- list(); all_s2 <- list(); all_s4 <- list()
for (rg in regimes) {
  trues <- vector("list", N_cal); po <- ps1 <- ps2 <- ps4 <- vector("list", N_cal)
  t0 <- proc.time()[3]
  for (m in seq_len(N_cal)) {
    sys <- gen_system(rg, match(rg, regimes) * 10000L + m)
    trues[[m]] <- sys
    r <- infer(sys$panels, sol_opt$arrange, sol_opt$estimate); po[[m]] <- list(P=r, Q=attr(r,"lag"))
    r <- infer(sys$panels, sol_S1$arrange,  sol_S1$estimate);  ps1[[m]] <- list(P=r, Q=attr(r,"lag"))
    r <- infer(sys$panels, sol_S2$arrange,  sol_S2$estimate);  ps2[[m]] <- list(P=r, Q=attr(r,"lag"))
    r <- infer(sys$panels, sol_S4$arrange,  sol_S4$estimate);  ps4[[m]] <- list(P=r, Q=attr(r,"lag"))
  }
  cl <- ceilings[[rg]]
  cat(sprintf("\n=== %s (N=%d, %.1fs) ===\n", rg, N_cal, proc.time()[3] - t0))
  for (nm in c("Opt", "S1_homo", "S2_xdivd", "S4_zord")) {
    mp <- eval_group(switch(nm, Opt=po, S1_homo=ps1, S2_xdivd=ps2, S4_zord=ps4), trues)
    cat(sprintf("%-8s: anc=%.4f(%.2f) ind=%.4f(%.2f) dir=%.4f(%.2f) xlag=%.4f(%.2f) prop=%.4f(%.2f)\n",
        nm, mp[1], mp[1]/cl[1], mp[2], mp[2]/cl[2], mp[3], mp[3]/cl[3], mp[4], mp[4]/cl[4], mp[5], mp[5]/cl[5]))
  }
  all_t <- c(all_t, trues); all_o <- c(all_o, po); all_s1 <- c(all_s1, ps1); all_s2 <- c(all_s2, ps2); all_s4 <- c(all_s4, ps4)
}
cl <- ceilings[["Pooled"]]
cat("\n=== POOLED ===\n")
for (nm in c("Opt", "S1_homo", "S2_xdivd", "S4_zord")) {
  mp <- eval_group(switch(nm, Opt=all_o, S1_homo=all_s1, S2_xdivd=all_s2, S4_zord=all_s4), all_t)
  cat(sprintf("%-8s: anc=%.4f(%.2f) ind=%.4f(%.2f) dir=%.4f(%.2f) xlag=%.4f(%.2f) prop=%.4f(%.2f)\n",
      nm, mp[1], mp[1]/cl[1], mp[2], mp[2]/cl[2], mp[3], mp[3]/cl[3], mp[4], mp[4]/cl[4], mp[5], mp[5]/cl[5]))
}
