# Calibration v5: finely tuned R1-R4 generator + Opt_v3 vs S1_homo_full, S2_xdivd_full, S3_decoupled_H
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

# Finely tuned 4-regime generator strictly adhering to CONTRACT.md
gen_system <- function(regime, seed_id) {
  set.seed(seed_id)
  if (regime == "R1") {
    # R1: Heterogeneous gains + strong heteroscedastic noise, balanced molecular cascade
    # Ceilings: anc=0.114, ind=0.188, dir=0.387, xlag=0.257, prop=0.338
    K <- sample(3:5, 1); d <- sample(6:10, 1); p <- sample(12:24, 1)
    n_vec <- sample(32:62, K, replace = TRUE)
    z_dag_prob <- 0.15; z_coef_range <- c(0.35, 0.68)
    a_mag <- c(0.36, 0.74); a_n2_prob <- 0.50; a_n1_prob <- 0.35
    b_deg_probs <- c(0.14, 0.46, 0.28, 0.12)
    b_mag <- c(0.32, 0.72)
    h_rho <- runif(1, 0.25, 0.48)
    l_diag <- c(0.42, 0.78)
    l_off_prob <- 0.74; l_off_mag <- c(0.35, 0.66)
    l_rev_prob <- 0.34; l_dup_prob <- 0.26
    gain_lo <- 0.22; gain_hi <- 1.48
    sig_lo <- 0.24; sig_hi <- 1.35
    cancel_prob <- 0.20
    force_gain_contrast <- TRUE
  } else if (regime == "R2") {
    # R2: Upstream Z confounding (shared causes + shared Z->X) + sign-cancelling motifs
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
    sig_lo <- 0.22; sig_hi <- 1.25
    cancel_prob <- 0.45
    force_gain_contrast <- TRUE
  } else if (regime == "R3") {
    # R3: Adversarial delayed feedback (opposing/reversing/delayed cycles) + strongly correlated H + sparse Z + compounding propagation
    # Ceilings: anc=0.143, ind=0.183, dir=0.367, xlag=0.377, prop=0.461
    K <- sample(3:5, 1); d <- sample(6:9, 1); p <- sample(12:22, 1)
    n_vec <- sample(28:54, K, replace = TRUE)
    z_dag_prob <- 0.18; z_coef_range <- c(0.35, 0.68)
    a_mag <- c(0.32, 0.68); a_n2_prob <- 0.25; a_n1_prob <- 0.40  # 35% of nodes have 0 direct Z -> must use H & D_g!
    b_deg_probs <- c(0.14, 0.48, 0.28, 0.10)
    b_mag <- c(0.36, 0.76)
    h_rho <- runif(1, 0.60, 0.80)
    l_diag <- c(0.58, 0.88)
    l_off_prob <- 0.85; l_off_mag <- c(0.34, 0.64)
    l_rev_prob <- 0.58; l_dup_prob <- 0.28
    gain_lo <- 0.48; gain_hi <- 1.48
    sig_lo <- 0.26; sig_hi <- 1.38
    cancel_prob <- 0.25
    force_gain_contrast <- FALSE  # milder gain contrast -> harder ordering!
  } else {
    # R4: High-dim scale (d=10..14, p=22..46) + crisp Z cascades + extreme gains & heteroscedasticity
    # Ceilings: anc=0.082, ind=0.166, dir=0.404, xlag=0.275, prop=0.358
    K <- sample(4:5, 1); d <- sample(10:14, 1); p <- sample(22:46, 1)
    n_vec <- sample(30:56, K, replace = TRUE)
    z_dag_prob <- 0.08; z_coef_range <- c(0.25, 0.52)
    a_mag <- c(0.46, 0.86); a_n2_prob <- 0.65; a_n1_prob <- 0.30
    b_deg_probs <- c(0.10, 0.56, 0.26, 0.08)
    b_mag <- c(0.34, 0.72)
    h_rho <- runif(1, 0.22, 0.48)
    l_diag <- c(0.42, 0.78)
    l_off_prob <- 0.72; l_off_mag <- c(0.33, 0.65)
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

# Load Opt_v3 helpers from test_v3.R
lines_c4 <- readLines("/cal/calibrate4.R")
eval(parse(text = lines_c4[(grep("^prep_all <-", lines_c4)[1]):(grep("^sink_invariance_score <-", lines_c4)[1] - 1)]))
lines_v3 <- readLines("/cal/test_v3.R")
eval(parse(text = lines_v3[(grep("^root_invariance_score <-", lines_v3)[1]):(grep("^N_cal <-", lines_v3)[1] - 1)]))

# Strong Baseline S1_homo_full: SAME forward invariance peeling + move-to-position hill climbing, EXCEPT homoscedastic OLS!
arrange_homo_full <- function(panels, seed) {
  pr <- prep_all(panels); d <- pr$d; p <- pr$p
  z_cands <- top_z_condH(pr, seed, 5L)
  S <- integer(0); rem <- seq_len(d)
  for (pos in seq_len(d)) {
    if (length(rem) == 1L) { S <- c(S, rem); break }
    sc <- vapply(rem, function(j) root_invariance_score(pr, j, S, z_cands[[j]]), numeric(1))
    pick <- rem[which.min(sc)]; S <- c(S, pick); rem <- setdiff(rem, pick)
  }
  ord <- S
  cache <- new.env(hash = TRUE, parent = emptyenv())
  sc_node <- function(j, preds) {
    key <- paste0(j, ":", paste(sort(preds), collapse = ","))
    val <- cache[[key]]; if (!is.null(val)) return(val)
    val <- score_node_fast(pr, j, z_cands[[j]], preds, 1.0, TRUE, 1L)$bic
    cache[[key]] <- val; val
  }
  cur_tot <- sum(vapply(seq_len(d), function(k) sc_node(ord[k], if (k > 1L) ord[seq_len(k - 1L)] else integer(0)), numeric(1)))
  for (pass in 1:3) {
    changed <- FALSE
    for (i in seq_len(d)) {
      u <- ord[i]; best_tot <- cur_tot; best_ord <- NULL
      for (pos in seq_len(d)) {
        if (pos == i) next
        o2 <- append(ord[-i], u, after = pos - 1L)
        lo <- min(i, pos); hi <- max(i, pos)
        old_seg <- 0; new_seg <- 0
        for (k in lo:hi) {
          old_seg <- old_seg + sc_node(ord[k], if (k > 1L) ord[seq_len(k - 1L)] else integer(0))
          new_seg <- new_seg + sc_node(o2[k], if (k > 1L) o2[seq_len(k - 1L)] else integer(0))
        }
        cand_tot <- cur_tot - old_seg + new_seg
        if (cand_tot < best_tot - 1e-6) { best_tot <- cand_tot; best_ord <- o2 }
      }
      if (!is.null(best_ord)) { ord <- best_ord; cur_tot <- best_tot; changed <- TRUE }
    }
    if (!changed) break
  }
  pr$xlabs[ord]
}

estimate_homo_full <- function(panels, seed, ord, pa, allowed) {
  pr <- prep_all(panels); d <- pr$d; p <- pr$p
  z_cands <- top_z_condH(pr, seed, 6L)
  P <- matrix(0, d, d, dimnames = dimnames(allowed)); Q <- matrix(0, d, d, dimnames = dimnames(allowed))
  for (j in seq_len(d)) {
    x_all <- which(allowed[, j])
    pa_z <- match(intersect(pa[[pr$xlabs[j]]], pr$zlabs), pr$zlabs)
    zc <- unique(c(pa_z, z_cands[[j]]))[seq_len(min(7L, p))]; zc <- zc[!is.na(zc)]
    fit <- score_node_fast(pr, j, zc, x_all, 0.95, TRUE, 1L)
    nz <- length(fit$sZ); nb <- length(fit$sB); nh <- length(fit$sH)
    if (nb > 0L) P[fit$sB, j] <- pmax(pmin(fit$coef[(nz + 1L):(nz + nb)], 3), -3)
    if (nh > 0L) Q[fit$sH, j] <- pmax(pmin(fit$coef[(nz + nb + 1L):(nz + nb + nh)], 3), -3)
  }
  attr(P, "lag") <- Q; P
}

# Strong Baseline S2_xdivd: SAME good Opt_v3 ordering, EXCEPT unweighted OLS on X/d!
estimate_xdivd <- function(panels, seed, ord, pa, allowed) {
  pr <- prep_all(panels); d <- pr$d; p <- pr$p; K <- pr$K; Ntot <- sum(pr$n)
  z_cands <- top_z_condH(pr, seed, 6L)
  P <- matrix(0, d, d, dimnames = dimnames(allowed)); Q <- matrix(0, d, d, dimnames = dimnames(allowed))
  Z_all <- do.call(rbind, lapply(seq_len(K), function(g) sweep(panels[[g]][, pr$zlabs, drop = FALSE], 2, colMeans(panels[[g]][, pr$zlabs, drop = FALSE]), "-")))
  X_all <- do.call(rbind, lapply(seq_len(K), function(g) sweep(panels[[g]][, pr$xlabs, drop = FALSE], 2, colMeans(panels[[g]][, pr$xlabs, drop = FALSE]), "-")))
  H_all <- do.call(rbind, lapply(seq_len(K), function(g) { H <- attr(panels[[g]], "prior")[, pr$xlabs, drop = FALSE]; sweep(H, 2, colMeans(H), "-") }))
  for (j in seq_len(d)) {
    yj <- unlist(lapply(seq_len(K), function(g) { v <- panels[[g]][, pr$xlabs[j]]; (v - mean(v)) / pr$D[g, j] }))
    xc <- which(allowed[, j])
    pa_z <- match(intersect(pa[[pr$xlabs[j]]], pr$zlabs), pr$zlabs)
    zc <- unique(c(pa_z, z_cands[[j]]))[seq_len(min(6L, p))]; zc <- zc[!is.na(zc)]
    pen_z <- log(Ntot) + 0.5 * log(max(p, 2)); pen_x <- log(Ntot); pen_h <- log(Ntot) + 0.5 * log(max(d, 2))
    fit_o <- function(sZ, sB, sH) {
      M <- cbind(if (length(sZ)) Z_all[, sZ, drop = FALSE] else NULL,
                 if (length(sB)) X_all[, sB, drop = FALSE] else NULL,
                 if (length(sH)) H_all[, sH, drop = FALSE] else NULL)
      f <- lm.fit(M, yj); rss <- sum(f$residuals^2)
      list(coef = ifelse(is.na(f$coefficients), 0, f$coefficients),
           bic = Ntot * log(max(rss/Ntot, 1e-10)) + length(sZ)*pen_z + length(sB)*pen_x + (length(sH)-1L)*pen_h)
    }
    sZ <- integer(0); sB <- integer(0); sH <- j; cur <- fit_o(sZ, sB, sH)
    for (step in 1:6) {
      bm <- NULL; bb <- cur$bic
      if (length(sB) < 3L) for (x in setdiff(xc, sB)) { f <- fit_o(sZ, c(sB, x), sH); if (f$bic < bb - 1e-6) { bb <- f$bic; bm <- list(sZ=sZ, sB=c(sB,x), sH=sH, f=f) } }
      if (length(sZ) < 2L) for (z in setdiff(zc, sZ)) { f <- fit_o(c(sZ, z), sB, sH); if (f$bic < bb - 1e-6) { bb <- f$bic; bm <- list(sZ=c(sZ,z), sB=sB, sH=sH, f=f) } }
      if (length(sH) < 2L) for (h in setdiff(seq_len(d), j)) { f <- fit_o(sZ, sB, c(j, h)); if (f$bic < bb - 1e-6) { bb <- f$bic; bm <- list(sZ=sZ, sB=sB, sH=c(j,h), f=f) } }
      if (is.null(bm)) break; sZ <- bm$sZ; sB <- bm$sB; sH <- bm$sH; cur <- bm$f
    }
    nz <- length(sZ); nb <- length(sB); nh <- length(sH)
    if (nb > 0L) P[sB, j] <- pmax(pmin(cur$coef[(nz+1L):(nz+nb)], 3), -3)
    if (nh > 0L) Q[sH, j] <- pmax(pmin(cur$coef[(nz+nb+1L):(nz+nb+nh)], 3), -3)
  }
  attr(P, "lag") <- Q; P
}

N_cal <- 40L
regimes <- c("R1", "R2", "R3", "R4")
ceilings <- list(
  Pooled = c(anc = 0.1135, ind = 0.177, dir = 0.376, xlag = 0.289, prop = 0.364),
  R1 = c(anc = 0.114, ind = 0.188, dir = 0.387, xlag=0.257, prop=0.338),
  R2 = c(anc = 0.123, ind = 0.188, dir = 0.380, xlag=0.250, prop=0.334),
  R3 = c(anc = 0.143, ind = 0.183, dir = 0.367, xlag=0.377, prop=0.461),
  R4 = c(anc = 0.082, ind = 0.166, dir = 0.404, xlag=0.275, prop=0.358)
)

all_t <- list(); all_o <- list(); all_s1 <- list(); all_s2 <- list()
for (rg in regimes) {
  trues <- vector("list", N_cal); po <- ps1 <- ps2 <- vector("list", N_cal)
  t0 <- proc.time()[3]
  for (m in seq_len(N_cal)) {
    sys <- gen_system(rg, match(rg, regimes) * 10000L + m)
    trues[[m]] <- sys
    r <- infer(sys$panels, arrange_opt_v3, estimate_v3); po[[m]] <- list(P=r, Q=attr(r,"lag"))
    r <- infer(sys$panels, arrange_homo_full, estimate_homo_full); ps1[[m]] <- list(P=r, Q=attr(r,"lag"))
    r <- infer(sys$panels, arrange_opt_v3, estimate_xdivd); ps2[[m]] <- list(P=r, Q=attr(r,"lag"))
  }
  cl <- ceilings[[rg]]
  cat(sprintf("\n=== %s (N=%d, %.1fs) ===\n", rg, N_cal, proc.time()[3] - t0))
  for (nm in c("Opt_v3", "S1_homo", "S2_xdivd")) {
    mp <- eval_group(switch(nm, Opt_v3=po, S1_homo=ps1, S2_xdivd=ps2), trues)
    cat(sprintf("%-8s: anc=%.4f(%.2f) ind=%.4f(%.2f) dir=%.4f(%.2f) xlag=%.4f(%.2f) prop=%.4f(%.2f)\n",
        nm, mp[1], mp[1]/cl[1], mp[2], mp[2]/cl[2], mp[3], mp[3]/cl[3], mp[4], mp[4]/cl[4], mp[5], mp[5]/cl[5]))
  }
  all_t <- c(all_t, trues); all_o <- c(all_o, po); all_s1 <- c(all_s1, ps1); all_s2 <- c(all_s2, ps2)
}
cl <- ceilings[["Pooled"]]
cat("\n=== POOLED ===\n")
for (nm in c("Opt_v3", "S1_homo", "S2_xdivd")) {
  mp <- eval_group(switch(nm, Opt_v3=all_o, S1_homo=all_s1, S2_xdivd=all_s2), all_t)
  cat(sprintf("%-8s: anc=%.4f(%.2f) ind=%.4f(%.2f) dir=%.4f(%.2f) xlag=%.4f(%.2f) prop=%.4f(%.2f)\n",
      nm, mp[1], mp[1]/cl[1], mp[2], mp[2]/cl[2], mp[3], mp[3]/cl[3], mp[4], mp[4]/cl[4], mp[5], mp[5]/cl[5]))
}
