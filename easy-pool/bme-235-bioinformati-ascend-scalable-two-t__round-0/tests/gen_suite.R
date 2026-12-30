# Independent hidden test suite generator for matched molecular panels.
# Strictly conforms to CONTRACT.md.

SUITE_SEED <- 20261230L
N_PER_REGIME <- 144L

REGIME_IDS <- c(
  "R01_canonical_cascade",
  "R02_heteroscedastic_no_z",
  "R03_shared_z_pleiotropy",
  "R04_collinear_upstream_z",
  "R05_cancelling_diamonds",
  "R06_deep_sparse_chains",
  "R07_dense_hubs_indeg3",
  "R08_high_dim_upstream",
  "R09_large_network_d14",
  "R10_unbalanced_cohorts",
  "R11_weak_z_mixed_edges",
  "R12_compact_offset_het"
)

gen_z_panel <- function(n, p, Wz, z_sd) {
  E <- matrix(rnorm(n * p), n, p) %*% diag(z_sd, p, p)
  Z <- matrix(0, n, p)
  for (j in seq_len(p)) {
    if (j == 1L) {
      Z[, j] <- E[, j]
    } else {
      pa <- which(Wz[1:(j - 1L), j] != 0)
      if (length(pa)) {
        Z[, j] <- E[, j] + Z[, pa, drop = FALSE] %*% Wz[pa, j]
      } else {
        Z[, j] <- E[, j]
      }
    }
  }
  Z <- scale(Z, center = TRUE, scale = TRUE)
  attr(Z, "scaled:center") <- NULL
  attr(Z, "scaled:scale") <- NULL
  Z
}

make_z_dag <- function(p, edge_prob, w_lo, w_hi) {
  Wz <- matrix(0, p, p)
  for (j in 2:p) {
    cand <- seq_len(j - 1L)
    k_max <- min(length(cand), 3L)
    pa <- cand[runif(length(cand)) < edge_prob]
    if (length(pa) > k_max) pa <- sample(pa, k_max)
    if (length(pa)) {
      sgn <- sample(c(-1, 1), length(pa), replace = TRUE)
      Wz[pa, j] <- sgn * runif(length(pa), w_lo, w_hi)
    }
  }
  Wz
}

has_positive_denominators <- function(B) {
  d <- nrow(B)
  G <- (B != 0) * 1L
  R <- G
  P <- G
  for (k in seq_len(d - 1L)) {
    P <- ((P %*% G) > 0) * 1L
    R <- ((R + P) > 0) * 1L
  }
  diag(R) <- 0L
  H <- (R > 0L) & (B == 0)
  sum(R) > 0L && sum(H) > 0L && sum(B^2) > 0
}

rand_signed <- function(k, lo, hi) {
  if (k == 0L) return(numeric(0))
  sample(c(-1, 1), k, replace = TRUE) * runif(k, lo, hi)
}

build_x_dag <- function(d, style, w_lo, w_hi) {
  B <- matrix(0, d, d)
  if (style == "cascade") {
    chain_len <- min(d, sample(4:min(d, 6L), 1L))
    for (k in seq_len(chain_len - 1L)) {
      B[k, k + 1L] <- rand_signed(1L, w_lo, w_hi)
    }
    for (j in 2:d) {
      cur <- sum(B[, j] != 0)
      rem <- 3L - cur
      if (rem <= 0L) next
      cand <- setdiff(seq_len(j - 1L), which(B[, j] != 0))
      if (!length(cand)) next
      n_add <- sum(runif(length(cand)) < (1.6 / max(2, d - 1)))
      n_add <- min(n_add, rem, 2L)
      if (n_add > 0L) {
        pa <- sample(cand, n_add)
        B[pa, j] <- rand_signed(n_add, w_lo, w_hi)
      }
    }
  } else if (style == "deep_sparse") {
    len1 <- min(d, max(4L, d - 2L))
    for (k in seq_len(len1 - 1L)) {
      B[k, k + 1L] <- rand_signed(1L, w_lo, w_hi)
    }
    if (d > len1) {
      for (j in (len1 + 1L):d) {
        pa <- sample(seq_len(j - 1L), 1L)
        B[pa, j] <- rand_signed(1L, w_lo, w_hi)
      }
    }
    extra <- sample(1:2, 1L)
    for (e in seq_len(extra)) {
      j <- sample(3:d, 1L)
      if (sum(B[, j] != 0) < 2L) {
        cand <- setdiff(seq_len(j - 1L), which(B[, j] != 0))
        if (length(cand)) B[sample(cand, 1L), j] <- rand_signed(1L, w_lo, w_hi)
      }
    }
  } else if (style == "cancelling_diamond") {
    b1 <- rand_signed(1L, w_lo, w_hi)
    b2 <- rand_signed(1L, w_lo, w_hi)
    b3 <- rand_signed(1L, w_lo, w_hi)
    target_b4 <- -(b1 * b2) / b3
    target_b4 <- max(min(target_b4, w_hi), -w_hi)
    if (abs(target_b4) < w_lo) {
      target_b4 <- sign(ifelse(target_b4 == 0, 1, target_b4)) * w_lo
    }
    B[1, 2] <- b1; B[2, 4] <- b2
    B[1, 3] <- b3; B[3, 4] <- target_b4
    if (d >= 5L) B[4, 5] <- rand_signed(1L, w_lo, w_hi)
    if (d >= 8L) {
      c1 <- rand_signed(1L, w_lo, w_hi)
      c2 <- rand_signed(1L, w_lo, w_hi)
      c3 <- rand_signed(1L, w_lo, w_hi)
      c4 <- -(c1 * c2) / c3
      c4 <- max(min(c4, w_hi), -w_hi)
      if (abs(c4) < w_lo) {
        c4 <- sign(ifelse(c4 == 0, 1, c4)) * w_lo
      }
      B[5, 6] <- c1; B[6, 8] <- c2
      B[5, 7] <- c3; B[7, 8] <- c4
    }
    if (d > 8L) {
      for (j in 9:d) {
        k_pa <- sample(1:2, 1L)
        pa <- sample(seq_len(j - 1L), min(k_pa, j - 1L))
        B[pa, j] <- rand_signed(length(pa), w_lo, w_hi)
      }
    } else if (d > 5L && d < 8L) {
      for (j in 6:d) {
        pa <- sample(seq_len(j - 1L), 1L)
        B[pa, j] <- rand_signed(1L, w_lo, w_hi)
      }
    }
  } else if (style == "dense_hubs") {
    B[1, 2] <- rand_signed(1L, w_lo, w_hi)
    B[2, 3] <- rand_signed(1L, w_lo, w_hi)
    for (j in 4:d) {
      deg <- sample(c(1L, 2L, 3L), 1L, prob = c(0.25, 0.40, 0.35))
      deg <- min(deg, j - 1L, 3L)
      pa <- sample(seq_len(j - 1L), deg)
      B[pa, j] <- rand_signed(deg, w_lo, w_hi)
    }
  } else if (style == "compact") {
    B[1, 2] <- rand_signed(1L, w_lo, w_hi)
    B[2, 3] <- rand_signed(1L, w_lo, w_hi)
    if (d >= 4L) {
      deg <- sample(1:2, 1L)
      pa <- sample(1:3, deg)
      B[pa, 4] <- rand_signed(deg, w_lo, w_hi)
    }
    if (d >= 5L) {
      for (j in 5:d) {
        deg <- sample(1:2, 1L)
        pa <- sample(seq_len(j - 1L), deg)
        B[pa, j] <- rand_signed(deg, w_lo, w_hi)
      }
    }
  } else {
    B[1, 2] <- rand_signed(1L, w_lo, w_hi)
    B[2, 3] <- rand_signed(1L, w_lo, w_hi)
    for (j in 4:d) {
      deg <- sample(c(0L, 1L, 2L, 3L), 1L, prob = c(0.10, 0.50, 0.30, 0.10))
      deg <- min(deg, j - 1L, 3L)
      if (deg > 0L) {
        pa <- sample(seq_len(j - 1L), deg)
        B[pa, j] <- rand_signed(deg, w_lo, w_hi)
      }
    }
  }
  B
}

simulate_panels <- function(n_vec, p, d, Wz_base, z_shift, A_canon, B_canon, sigma, off_scale) {
  K <- length(n_vec)
  perm_z <- sample(p)
  perm_x <- sample(d)
  panels <- vector("list", K)
  for (k in seq_len(K)) {
    Wz_k <- Wz_base
    if (z_shift) {
      nz <- which(Wz_k != 0)
      if (length(nz)) Wz_k[nz] <- Wz_k[nz] * runif(length(nz), 0.6, 1.4)
    }
    z_sd <- runif(p, 0.7, 1.4)
    Zk_canon <- gen_z_panel(n_vec[k], p, Wz_k, z_sd)
    Xk_canon <- matrix(0, n_vec[k], d)
    for (j in seq_len(d)) {
      mu_j <- rep(0, n_vec[k])
      zpa <- which(A_canon[, j] != 0)
      if (length(zpa)) mu_j <- mu_j + as.vector(Zk_canon[, zpa, drop = FALSE] %*% A_canon[zpa, j])
      if (j > 1L) {
        xpa <- which(B_canon[1:(j - 1L), j] != 0)
        if (length(xpa)) mu_j <- mu_j + as.vector(Xk_canon[, xpa, drop = FALSE] %*% B_canon[xpa, j])
      }
      Xk_canon[, j] <- mu_j + rnorm(n_vec[k], 0, sigma[k, j])
    }
    Zk <- Zk_canon[, perm_z, drop = FALSE]
    Xk <- Xk_canon[, perm_x, drop = FALSE]
    Y <- cbind(Zk, Xk)
    offsets <- runif(p + d, -off_scale, off_scale)
    Y <- sweep(Y, 2L, offsets, "+")
    colnames(Y) <- c(paste0("z", seq_len(p)), paste0("x", seq_len(d)))
    storage.mode(Y) <- "double"
    panels[[k]] <- Y
  }
  names(panels) <- NULL
  B_true <- B_canon[perm_x, perm_x, drop = FALSE]
  xlabs <- paste0("x", seq_len(d))
  dimnames(B_true) <- list(xlabs, xlabs)
  list(panels = panels, B = B_true)
}

generate_regime_system <- function(regime_id) {
  repeat {
    if (regime_id == "R01_canonical_cascade") {
      K <- 4L; n_vec <- sample(26:44, K, replace = TRUE)
      p <- sample(10:18, 1L); d <- sample(7:10, 1L)
      z_edge_p <- 0.18; z_w <- c(0.25, 0.50); z_shift <- FALSE
      x_style <- "cascade"; b_w <- c(0.22, 0.48)
      z_deg_prob <- c(0.50, 0.35, 0.15); a_w <- c(0.30, 0.65); pleiotropy <- 0.35
      base_lo <- 0.45; base_hi <- 0.90; het_ratio <- c(3.2, 5.5); off_scale <- 15
    } else if (regime_id == "R02_heteroscedastic_no_z") {
      K <- 4L; n_vec <- sample(26:42, K, replace = TRUE)
      p <- sample(8:16, 1L); d <- sample(7:10, 1L)
      z_edge_p <- 0.18; z_w <- c(0.25, 0.50); z_shift <- FALSE
      x_style <- "cascade"; b_w <- c(0.22, 0.46)
      z_deg_prob <- c(0.85, 0.12, 0.03); a_w <- c(0.30, 0.62); pleiotropy <- 0.45
      base_lo <- 0.40; base_hi <- 0.85; het_ratio <- c(4.5, 7.5); off_scale <- 15
    } else if (regime_id == "R03_shared_z_pleiotropy") {
      K <- 4L; n_vec <- sample(26:44, K, replace = TRUE)
      p <- sample(10:20, 1L); d <- sample(7:10, 1L)
      z_edge_p <- 0.18; z_w <- c(0.25, 0.50); z_shift <- FALSE
      x_style <- "general"; b_w <- c(0.22, 0.46)
      z_deg_prob <- c(0.25, 0.45, 0.30); a_w <- c(0.38, 0.78); pleiotropy <- 0.90
      base_lo <- 0.42; base_hi <- 0.88; het_ratio <- c(3.8, 6.5); off_scale <- 20
    } else if (regime_id == "R04_collinear_upstream_z") {
      K <- 4L; n_vec <- sample(26:44, K, replace = TRUE)
      p <- sample(16:30, 1L); d <- sample(7:10, 1L)
      z_edge_p <- 0.38; z_w <- c(0.45, 0.78); z_shift <- TRUE
      x_style <- "cascade"; b_w <- c(0.22, 0.46)
      z_deg_prob <- c(0.50, 0.35, 0.15); a_w <- c(0.34, 0.70); pleiotropy <- 0.45
      base_lo <- 0.45; base_hi <- 0.90; het_ratio <- c(3.6, 6.2); off_scale <- 15
    } else if (regime_id == "R05_cancelling_diamonds") {
      K <- 4L; n_vec <- sample(28:46, K, replace = TRUE)
      p <- sample(10:18, 1L); d <- sample(8:11, 1L)
      z_edge_p <- 0.18; z_w <- c(0.25, 0.45); z_shift <- FALSE
      x_style <- "cancelling_diamond"; b_w <- c(0.22, 0.46)
      z_deg_prob <- c(0.60, 0.30, 0.10); a_w <- c(0.32, 0.68); pleiotropy <- 0.40
      base_lo <- 0.42; base_hi <- 0.86; het_ratio <- c(3.8, 6.4); off_scale <- 15
    } else if (regime_id == "R06_deep_sparse_chains") {
      K <- 4L; n_vec <- sample(28:46, K, replace = TRUE)
      p <- sample(10:18, 1L); d <- sample(8:12, 1L)
      z_edge_p <- 0.18; z_w <- c(0.25, 0.45); z_shift <- FALSE
      x_style <- "deep_sparse"; b_w <- c(0.24, 0.50)
      z_deg_prob <- c(0.65, 0.25, 0.10); a_w <- c(0.32, 0.68); pleiotropy <- 0.35
      base_lo <- 0.42; base_hi <- 0.86; het_ratio <- c(3.8, 6.4); off_scale <- 15
    } else if (regime_id == "R07_dense_hubs_indeg3") {
      K <- sample(4:5, 1L); n_vec <- sample(28:48, K, replace = TRUE)
      p <- sample(12:24, 1L); d <- sample(7:10, 1L)
      z_edge_p <- 0.18; z_w <- c(0.25, 0.45); z_shift <- FALSE
      x_style <- "dense_hubs"; b_w <- c(0.22, 0.46)
      z_deg_prob <- c(0.45, 0.40, 0.15); a_w <- c(0.34, 0.70); pleiotropy <- 0.45
      base_lo <- 0.42; base_hi <- 0.86; het_ratio <- c(3.6, 6.2); off_scale <- 15
    } else if (regime_id == "R08_high_dim_upstream") {
      K <- 4L; n_vec <- sample(26:44, K, replace = TRUE)
      p <- sample(32:48, 1L); d <- sample(6:10, 1L)
      z_edge_p <- 0.14; z_w <- c(0.25, 0.50); z_shift <- FALSE
      x_style <- "cascade"; b_w <- c(0.22, 0.46)
      z_deg_prob <- c(0.50, 0.35, 0.15); a_w <- c(0.36, 0.72); pleiotropy <- 0.40
      base_lo <- 0.44; base_hi <- 0.88; het_ratio <- c(3.6, 6.2); off_scale <- 15
    } else if (regime_id == "R09_large_network_d14") {
      K <- sample(4:5, 1L); n_vec <- sample(28:50, K, replace = TRUE)
      p <- sample(14:28, 1L); d <- sample(11:14, 1L)
      z_edge_p <- 0.18; z_w <- c(0.25, 0.45); z_shift <- FALSE
      x_style <- "cascade"; b_w <- c(0.22, 0.48)
      z_deg_prob <- c(0.55, 0.35, 0.10); a_w <- c(0.34, 0.70); pleiotropy <- 0.40
      base_lo <- 0.42; base_hi <- 0.86; het_ratio <- c(3.8, 6.4); off_scale <- 15
    } else if (regime_id == "R10_unbalanced_cohorts") {
      K <- sample(3:5, 1L)
      n_small <- max(1L, floor(K / 2))
      n_vec <- c(sample(24:32, n_small, replace = TRUE),
                 sample(60:96, K - n_small, replace = TRUE))
      p <- sample(10:20, 1L); d <- sample(6:9, 1L)
      z_edge_p <- 0.18; z_w <- c(0.25, 0.45); z_shift <- FALSE
      x_style <- "cascade"; b_w <- c(0.20, 0.44)
      z_deg_prob <- c(0.60, 0.30, 0.10); a_w <- c(0.30, 0.65); pleiotropy <- 0.45
      base_lo <- 0.42; base_hi <- 0.86; het_ratio <- c(4.2, 7.2); off_scale <- 20
    } else if (regime_id == "R11_weak_z_mixed_edges") {
      K <- 4L; n_vec <- sample(26:44, K, replace = TRUE)
      p <- sample(10:22, 1L); d <- sample(6:10, 1L)
      z_edge_p <- 0.18; z_w <- c(0.25, 0.45); z_shift <- FALSE
      x_style <- "general"; b_w <- c(0.20, 0.56)
      z_deg_prob <- c(0.70, 0.22, 0.08); a_w <- c(0.20, 0.46); pleiotropy <- 0.45
      base_lo <- 0.42; base_hi <- 0.86; het_ratio <- c(4.2, 7.2); off_scale <- 15
    } else {
      K <- sample(3:4, 1L); n_vec <- sample(24:44, K, replace = TRUE)
      p <- sample(6:12, 1L); d <- sample(4:6, 1L)
      z_edge_p <- 0.22; z_w <- c(0.30, 0.55); z_shift <- TRUE
      x_style <- "compact"; b_w <- c(0.22, 0.48)
      z_deg_prob <- c(0.70, 0.22, 0.08); a_w <- c(0.32, 0.66); pleiotropy <- 0.50
      base_lo <- 0.42; base_hi <- 0.86; het_ratio <- c(4.2, 7.2); off_scale <- 400
    }

    B_canon <- build_x_dag(d, x_style, b_w[1], b_w[2])
    if (!has_positive_denominators(B_canon)) next

    A_canon <- matrix(0, p, d)
    hub_pool <- sample(seq_len(p), max(2L, min(p, ceiling(d * 0.35))))
    for (j in seq_len(d)) {
      kz <- sample(0:2, 1L, prob = z_deg_prob)
      if (kz > 0L) {
        if (runif(1) < pleiotropy && length(hub_pool) >= kz) {
          zp <- sample(hub_pool, kz)
        } else {
          zp <- sample(seq_len(p), kz)
        }
        A_canon[zp, j] <- rand_signed(kz, a_w[1], a_w[2])
      }
    }

    # Independent cohort variance ordering per transcript preserves heteroscedastic identifiability
    sigma <- matrix(0, K, d)
    for (j in seq_len(d)) {
      base_sd <- runif(1, base_lo, base_hi)
      ratio <- runif(1, het_ratio[1], het_ratio[2])
      mult <- exp(seq(0, log(ratio), length.out = K))
      sigma[, j] <- base_sd * sample(mult)
    }

    perm_k <- sample(K)
    n_vec <- n_vec[perm_k]
    sigma <- sigma[perm_k, , drop = FALSE]

    Wz_base <- make_z_dag(p, z_edge_p, z_w[1], z_w[2])
    sim <- simulate_panels(n_vec, p, d, Wz_base, z_shift, A_canon, B_canon, sigma, off_scale)
    if (all(vapply(sim$panels, function(M) all(is.finite(M)) && max(abs(M)) < 1e5, logical(1)))) {
      return(list(panels = sim$panels, B = sim$B, regime = regime_id, kind = "graded"))
    }
  }
}

generate_boundary_systems <- function() {
  # 12 contract-boundary stress systems (checked strictly for interface & graph invariants)
  specs <- list(
    list(id = "B01_min_dims",      n_vec = c(24L, 24L, 24L), p = 6L,  d = 4L,  style = "compact",            zero_B = FALSE, zero_A = FALSE, off = 10,   z_p = 0.20, z_w = c(0.25, 0.45)),
    list(id = "B02_max_dims",      n_vec = rep(96L, 5L),     p = 48L, d = 14L, style = "cascade",            zero_B = FALSE, zero_A = FALSE, off = 10,   z_p = 0.15, z_w = c(0.25, 0.45)),
    list(id = "B03_unbal_ext",     n_vec = c(24L, 24L, 96L, 96L), p = 12L, d = 8L, style = "cascade",        zero_B = FALSE, zero_A = FALSE, off = 25,   z_p = 0.20, z_w = c(0.25, 0.50)),
    list(id = "B04_empty_B",       n_vec = c(40L, 42L, 38L), p = 10L, d = 6L,  style = "compact",            zero_B = TRUE,  zero_A = FALSE, off = 15,   z_p = 0.18, z_w = c(0.25, 0.45)),
    list(id = "B05_empty_A",       n_vec = c(48L, 48L, 48L, 48L), p = 10L, d = 6L, style = "cascade",        zero_B = FALSE, zero_A = TRUE,  off = 15,   z_p = 0.18, z_w = c(0.25, 0.45)),
    list(id = "B06_max_indeg",     n_vec = c(64L, 64L, 64L, 64L), p = 16L, d = 8L, style = "dense_hubs",     zero_B = FALSE, zero_A = FALSE, off = 10,   z_p = 0.20, z_w = c(0.25, 0.45)),
    list(id = "B07_huge_offsets",  n_vec = c(48L, 52L, 44L, 50L), p = 12L, d = 7L, style = "cascade",        zero_B = FALSE, zero_A = FALSE, off = 1000, z_p = 0.18, z_w = c(0.25, 0.45)),
    list(id = "B08_exact_cancel",  n_vec = c(64L, 64L, 64L, 64L), p = 10L, d = 6L, style = "cancelling_diamond", zero_B = FALSE, zero_A = FALSE, off = 15, z_p = 0.15, z_w = c(0.25, 0.45)),
    list(id = "B09_collinear_Z",   n_vec = c(50L, 50L, 50L, 50L), p = 24L, d = 7L, style = "cascade",        zero_B = FALSE, zero_A = FALSE, off = 15,   z_p = 0.45, z_w = c(0.55, 0.85)),
    list(id = "B10_high_p_low_n",  n_vec = c(24L, 24L, 24L), p = 48L, d = 6L,  style = "cascade",            zero_B = FALSE, zero_A = FALSE, off = 15,   z_p = 0.12, z_w = c(0.25, 0.45)),
    list(id = "B11_deep_chain10",  n_vec = c(52L, 52L, 52L, 52L), p = 12L, d = 10L, style = "deep_sparse",   zero_B = FALSE, zero_A = FALSE, off = 15,   z_p = 0.18, z_w = c(0.25, 0.45)),
    list(id = "B12_wide_sd_range", n_vec = rep(44L, 5L),     p = 14L, d = 8L,  style = "cascade",            zero_B = FALSE, zero_A = FALSE, off = 20,   z_p = 0.18, z_w = c(0.25, 0.45))
  )
  out <- vector("list", length(specs))
  for (i in seq_along(specs)) {
    sp <- specs[[i]]
    K <- length(sp$n_vec)
    B_canon <- if (sp$zero_B) matrix(0, sp$d, sp$d) else build_x_dag(sp$d, sp$style, 0.45, 0.85)
    A_canon <- matrix(0, sp$p, sp$d)
    if (!sp$zero_A) {
      for (j in seq_len(sp$d)) {
        kz <- if (sp$id == "B06_max_indeg") 2L else sample(0:2, 1L)
        if (kz > 0L) A_canon[sample(seq_len(sp$p), kz), j] <- rand_signed(kz, 0.45, 0.90)
      }
    }
    sigma <- matrix(0, K, sp$d)
    for (j in seq_len(sp$d)) {
      if (sp$id == "B12_wide_sd_range") {
        sigma[, j] <- sample(exp(seq(log(0.18), log(2.60), length.out = K)))
      } else {
        sigma[, j] <- runif(1, 0.35, 0.55) * sample(exp(seq(0, log(4.5), length.out = K)))
      }
    }
    Wz_base <- make_z_dag(sp$p, sp$z_p, sp$z_w[1], sp$z_w[2])
    sim <- simulate_panels(sp$n_vec, sp$p, sp$d, Wz_base, FALSE, A_canon, B_canon, sigma, sp$off)
    out[[i]] <- list(panels = sim$panels, B = sim$B, regime = sp$id, kind = "boundary")
  }
  out
}

generate_full_suite <- function() {
  RNGkind("Mersenne-Twister", "Inversion", "Rejection")
  set.seed(SUITE_SEED)
  boundary <- generate_boundary_systems()
  graded <- vector("list", length(REGIME_IDS) * N_PER_REGIME)
  idx <- 0L
  for (rid in REGIME_IDS) {
    for (r in seq_len(N_PER_REGIME)) {
      idx <- idx + 1L
      graded[[idx]] <- generate_regime_system(rid)
    }
  }
  c(boundary, graded)
}

panel_fingerprint <- function(panels) {
  # Fast deterministic scalar fingerprint for integrity matching
  s <- 0
  for (k in seq_along(panels)) {
    M <- panels[[k]]
    s <- s + k * (nrow(M) * 1e-3 + ncol(M) * 1e-5 + sum(M[1L, ]) + sum(M[nrow(M), ]))
  }
  s
}
