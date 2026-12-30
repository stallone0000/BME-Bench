# Control 5: Round-0 winning strategy Stage 2 (shared-slope cohort-heteroscedastic OLS on Z & X only, zero lag)
estimate <- function(panels, seed, ord, pa, allowed) {
  pr <- .prep_r0(panels); d <- pr$d; p <- pr$p; Ntot <- sum(pr$n)
  P <- matrix(0, d, d, dimnames = dimnames(allowed))
  pen <- log(Ntot)
  for (j in seq_len(d)) {
    xc <- which(allowed[, j])
    zc <- match(intersect(pa[[pr$xlabs[j]]], pr$zlabs), pr$zlabs); zc <- zc[!is.na(zc)]
    if (length(zc) > 2L) zc <- zc[1:2]
    sB <- integer(0); cur <- .fit_r0(pr, j, zc); cur_bic <- cur$nll
    for (step in 1:3) {
      bm <- NULL; bb <- cur_bic
      for (x in setdiff(xc, sB)) {
        f <- .fit_r0(pr, j, c(zc, p + c(sB, x)))
        b <- f$nll + (length(sB) + 1L) * pen
        if (b < bb - 1e-6) { bb <- b; bm <- list(sB = c(sB, x), f = f) }
      }
      if (is.null(bm)) break; sB <- bm$sB; cur <- bm$f; cur_bic <- bb
    }
    if (length(sB) > 0L) {
      nz <- length(zc)
      P[sB, j] <- pmax(pmin(cur$coef[(nz + 1L):(nz + length(sB))], 3), -3)
    }
  }
  # R0 had no delayed lag attribute (or zero Q)
  P
}
