# Control 5: Strong Hybrid (Pooled Homoscedastic BIC Order + Full Heteroscedastic IRLS Estimation)
if (!is.loaded("best_parents_ctrl")) dyn.load("/workspace/ctrl_core.so")

estimate <- function(panels, seed, ord, pa, allowed) {
  st <- .ctrl_prep_stats(panels)
  xlabs <- rownames(allowed)
  d <- length(xlabs)
  p <- st$M - d
  pen <- 0.65 * log(st$N)
  z_cands <- .ctrl_select_z(st, p, d, seed, L = 6L)

  B <- matrix(0, d, d, dimnames = dimnames(allowed))
  for (j in seq_len(d)) {
    pa_z <- match(grep("^z", pa[[j]], value = TRUE), paste0("z", seq_len(p)))
    pa_z <- pa_z[!is.na(pa_z)]
    zc <- unique(c(pa_z, z_cands[[j]]))
    if (length(zc) > 7L) zc <- zc[seq_len(7L)]
    xc <- which(allowed[, j])
    if (!length(xc)) next
    res <- .Call("best_parents_ctrl",
                 st$S_all, st$n_vec, as.integer(st$M), as.integer(p + j),
                 as.integer(sort(zc)), as.integer(p + xc),
                 2L, 3L, 1L, as.numeric(pen))
    sel_pa <- res[[2L]]
    sel_be <- res[[3L]]
    for (idx in seq_along(sel_pa)) {
      if (sel_pa[idx] > p) {
        i <- sel_pa[idx] - p
        B[i, j] <- max(min(sel_be[idx], 3.0), -3.0)
      }
    }
  }
  B
}
