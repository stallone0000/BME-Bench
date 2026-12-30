# Control 4b: Strong competent homoscedastic baseline (exact X_g = d_g (Z A + X B + H L),
# forward invariance peeling + joint sparse BIC, ONLY missing heteroscedastic IRLS weighting!)
.prep_h <- function(panels) {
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

arrange <- function(panels, seed) {
  pr <- .prep_h(panels); d <- pr$d; p <- pr$p; K <- pr$K
  h_idx <- (p + d + 1L):(p + 2L * d)
  sc_z <- matrix(0, p, d)
  for (g in seq_len(K)) {
    G <- pr$Grams[[g]]
    Ghh_inv <- tryCatch(solve(G[h_idx, h_idx, drop = FALSE] + diag(1e-6, d)), error = function(e) diag(1, d))
    Gzx <- G[1:(p + d), 1:(p + d), drop = FALSE] - G[1:(p + d), h_idx, drop = FALSE] %*% Ghh_inv %*% G[h_idx, 1:(p + d), drop = FALSE]
    vz <- pmax(diag(Gzx)[1:p], 1e-8); vx <- pmax(diag(Gzx)[(p + 1L):(p + d)], 1e-8)
    sc_z <- sc_z + sweep(abs(Gzx[1:p, (p + 1L):(p + d), drop = FALSE]) / sqrt(outer(vz, vx)), 2, pr$D[g, ], "*")
  }
  z_cands <- lapply(seq_len(d), function(j) {
    si <- match(seed[[pr$xlabs[j]]], pr$zlabs); si <- si[!is.na(si)]
    unique(c(si, order(sc_z[, j], decreasing = TRUE)))[seq_len(min(3L, p))]
  })
  S <- integer(0); rem <- seq_len(d); Ntot <- sum(pr$n)
  for (pos in seq_len(d)) {
    if (length(rem) == 1L) { S <- c(S, rem); break }
    inv_sc <- vapply(rem, function(j) {
      yj <- p + j
      s_use <- S
      if (length(s_use) > 3L) {
        cc <- Reduce(`+`, lapply(pr$Grams, function(G) G[p + s_use, yj]))
        s_use <- s_use[order(abs(cc), decreasing = TRUE)[1:3]]
      }
      max_q <- max(2L, min(pr$n) - 5L)
      zu <- z_cands[[j]][seq_len(min(length(z_cands[[j]]), max(0L, max_q - d - length(s_use))))]
      idx <- c(zu, p + s_use, h_idx); q <- length(idx)
      Gtot <- matrix(0, q, q); rtot <- numeric(q); yy_tot <- 0; rss_sep_tot <- 0
      for (g in seq_len(K)) {
        G <- pr$Grams[[g]]; dj <- pr$D[g, j]
        yy <- G[yj, yj]; yy_tot <- yy_tot + yy
        Gs <- G[idx, idx, drop = FALSE] * (dj * dj); rs <- G[idx, yj] * dj
        Gtot <- Gtot + Gs; rtot <- rtot + rs
        bg <- tryCatch(solve(Gs + diag(1e-6, q), rs), error = function(e) numeric(q))
        rss_sep_tot <- rss_sep_tot + max(yy - 2 * sum(bg * rs) + as.numeric(crossprod(bg, Gs %*% bg)), 1e-8)
      }
      bsh <- tryCatch(solve(Gtot + diag(1e-6, q), rtot), error = function(e) numeric(q))
      rss_sh <- max(yy_tot - 2 * sum(bsh * rtot) + as.numeric(crossprod(bsh, Gtot %*% bsh)), 1e-8)
      Ntot * (log(rss_sh / Ntot) - log(rss_sep_tot / Ntot))
    }, numeric(1))
    pick <- rem[which.min(inv_sc)]; S <- c(S, pick); rem <- setdiff(rem, pick)
  }
  pr$xlabs[S]
}
