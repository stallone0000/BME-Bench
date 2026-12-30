# Ultra-strong Control C: Residualizes H out in Stage 1 (like engine.R!) and runs exact heteroscedastic C++ bitmask DP on (Z, X, D_g) only!
dyn.load("search.so")

fit <- function(panels, pool, allowed = NULL) {
  x <- names(pool)
  d <- length(x)
  labs <- c(x, setdiff(colnames(panels[[1]]), x))
  G <- lapply(panels, function(y) {
    Y <- cbind(y[, labs], attr(y, "prior"))
    crossprod(scale(Y, scale = FALSE))
  })
  gains <- lapply(panels, attr, "gain")
  candidates <- vapply(pool, function(z) labs %in% z, logical(length(labs)))
  .C("network", as.integer(c(d, length(labs), length(G), !is.null(allowed))),
     as.double(unlist(G)), as.double(vapply(panels, nrow, integer(1)) - 1),
     as.double(unlist(gains)), as.integer(candidates),
     if (is.null(allowed)) integer(d * d) else as.integer(allowed),
     order = integer(d), beta = double(d * d), lag = double(d * d))
}

arrange <- function(panels, seed) {
  # Stage 1 residualizes out H per panel (decoupled from L!), losing H persistence instrument & K*d df
  p_res <- lapply(panels, function(y) {
    H <- attr(y, "prior")
    r <- qr.resid(qr(cbind(1, H)), y)
    colnames(r) <- colnames(y)
    # Zero-ish dummy prior (independent small noise) so Stage 1 does not couple with H
    attr(r, "prior") <- matrix(0, nrow(y), ncol(H), dimnames = dimnames(H))
    attr(r, "gain") <- attr(y, "gain")
    r
  })
  names(seed)[fit(p_res, seed)$order]
}
