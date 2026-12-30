# Control 2: Standalone bypass - ignores allowed mask and outputs dense matrix
estimate <- function(panels, seed, ord, pa, allowed) {
  d <- nrow(allowed)
  P <- matrix(0, d, d, dimnames = dimnames(allowed))
  # Deliberately place an edge violating allowed (diagonal or disallowed off-diag)
  bad <- which(!allowed, arr.ind = TRUE)
  if (nrow(bad) > 0L) P[bad[1, 1], bad[1, 2]] <- 0.5
  attr(P, "lag") <- diag(0.5, d)
  dimnames(attr(P, "lag")) <- dimnames(allowed)
  P
}
