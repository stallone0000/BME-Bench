# GPL-3. Modified 2026-12-30. Complete the signed network after pool refresh.
estimate <- function(panels, seed, ord, pa, allowed) {
  coefficients <- network_fit(panels, ncol(allowed), allowed)
  dimnames(coefficients) <- dimnames(allowed)
  coefficients
}
