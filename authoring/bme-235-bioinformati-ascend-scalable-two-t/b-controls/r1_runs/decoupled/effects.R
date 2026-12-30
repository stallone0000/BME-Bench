# Control 3: Decoupled 2-step classical estimator
# Step 1: estimate L from X on H alone (ignoring instantaneous B coupling!)
# Step 2: residualize H and estimate B on allowed mask via pooled OLS
estimate <- function(panels, seed, ord, pa, allowed) {
  xlabs <- colnames(allowed); zlabs <- grep("^z", colnames(panels[[1]]), value = TRUE)
  d <- length(xlabs); K <- length(panels)
  P <- matrix(0, d, d, dimnames = dimnames(allowed))
  Q <- matrix(0, d, d, dimnames = dimnames(allowed))
  Ntot <- sum(vapply(panels, nrow, integer(1)))

  Xc <- lapply(panels, function(y) sweep(y[, xlabs, drop = FALSE], 2, colMeans(y[, xlabs, drop = FALSE]), "-"))
  Zc <- lapply(panels, function(y) sweep(y[, zlabs, drop = FALSE], 2, colMeans(y[, zlabs, drop = FALSE]), "-"))
  Hc <- lapply(panels, function(y) { H <- attr(y, "prior")[, xlabs, drop = FALSE]; sweep(H, 2, colMeans(H), "-") })
  Dmat <- do.call(rbind, lapply(panels, function(y) as.numeric(attr(y, "gain")[xlabs])))

  for (j in seq_len(d)) {
    yj <- unlist(lapply(seq_len(K), function(g) Xc[[g]][, j]))
    Hj <- do.call(rbind, lapply(seq_len(K), function(g) Hc[[g]] * Dmat[g, j]))
    # Decoupled L fit: X_j ~ d_j * H_j + optional single off-diag H_k (ignoring X B!)
    f0 <- lm.fit(Hj[, j, drop = FALSE], yj)
    best_bic <- Ntot * log(max(sum(f0$residuals^2) / Ntot, 1e-10))
    best_h <- j; best_coef <- f0$coefficients
    for (h in setdiff(seq_len(d), j)) {
      fh <- lm.fit(Hj[, c(j, h), drop = FALSE], yj)
      b <- Ntot * log(max(sum(fh$residuals^2) / Ntot, 1e-10)) + log(Ntot)
      if (b < best_bic) { best_bic <- b; best_h <- c(j, h); best_coef <- fh$coefficients }
    }
    best_coef[is.na(best_coef)] <- 0
    Q[best_h, j] <- pmax(pmin(best_coef, 3), -3)

    # Decoupled B fit: regress (X_j - d_j H L_j) on d_j * (Z_pa, X_allowed)
    yj_res <- yj - as.vector(Hj[, best_h, drop = FALSE] %*% best_coef)
    xc <- which(allowed[, j])
    if (length(xc) > 0L) {
      Xj <- do.call(rbind, lapply(seq_len(K), function(g) Xc[[g]][, xc, drop = FALSE] * Dmat[g, j]))
      if (length(xc) > 3L) {
        cc <- abs(as.vector(cor(Xj, yj_res))); cc[is.na(cc)] <- 0
        xc <- xc[order(cc, decreasing = TRUE)[1:3]]
        Xj <- do.call(rbind, lapply(seq_len(K), function(g) Xc[[g]][, xc, drop = FALSE] * Dmat[g, j]))
      }
      fb <- lm.fit(Xj, yj_res)
      bc <- fb$coefficients; bc[is.na(bc)] <- 0
      P[xc, j] <- pmax(pmin(bc, 3), -3)
    }
  }
  attr(P, "lag") <- Q
  P
}
