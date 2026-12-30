# GPL-3. Modified 2026-12-30. Complete the signed network after pool refresh.
estimate <- function(panels, seed, ord, pa, allowed) {
  M <- matrix(0, nrow(allowed), ncol(allowed), dimnames=dimnames(allowed))
  attr(M,"lag") <- M
  M
}
