# Control 4a: Strong competent baseline - Stage 2 unweighted OLS on X_{g,j} / d_{g,j} = Z A + X B + H L
estimate <- function(panels, seed, ord, pa, allowed) {
  pr <- .prep(panels); d <- pr$d; p <- pr$p; K <- pr$K; Ntot <- sum(pr$n)
  P <- matrix(0, d, d, dimnames = dimnames(allowed))
  Q <- matrix(0, d, d, dimnames = dimnames(allowed))
  pen_z <- log(Ntot) + 0.5 * log(max(p, 2)); pen_x <- log(Ntot); pen_h <- log(Ntot) + 0.5 * log(max(d, 2))

  # Precompute pooled Gram of [Z, X, H] (unweighted on X/d!)
  Gpool <- Reduce(`+`, pr$Grams)
  for (j in seq_len(d)) {
    yj <- p + j
    # rhs for X_{g,j} / d_{g,j}
    rtot <- numeric(p + 2L * d)
    yy <- 0
    for (g in seq_len(K)) {
      dj <- pr$D[g, j]
      rtot <- rtot + pr$Grams[[g]][, yj] / dj
      yy <- yy + pr$Grams[[g]][yj, yj] / (dj * dj)
    }
    xc <- which(allowed[, j])
    pa_z <- match(intersect(pa[[pr$xlabs[j]]], pr$zlabs), pr$zlabs)
    sd_z <- match(seed[[pr$xlabs[j]]], pr$zlabs)
    zc <- unique(c(pa_z, sd_z)); zc <- zc[!is.na(zc)]
    if (length(zc) > 6L) zc <- zc[1:6]

    fit_o <- function(sZ, sB, sH) {
      idx <- c(sZ, p + sB, p + d + sH); q <- length(idx)
      Gs <- Gpool[idx, idx, drop = FALSE]; rs <- rtot[idx]
      beta <- tryCatch(solve(Gs + diag(1e-7, q), rs), error = function(e) numeric(q))
      rss <- yy - 2 * sum(beta * rs) + as.numeric(crossprod(beta, Gs %*% beta))
      list(coef = beta, bic = Ntot * log(max(rss / Ntot, 1e-10)) + length(sZ) * pen_z + length(sB) * pen_x + (length(sH) - 1L) * pen_h)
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
    if (nb > 0L) P[sB, j] <- pmax(pmin(cur$coef[(nz + 1L):(nz + nb)], 3), -3)
    if (nh > 0L) Q[sH, j] <- pmax(pmin(cur$coef[(nz + nb + 1L):(nz + nb + nh)], 3), -3)
  }
  attr(P, "lag") <- Q
  P
}
