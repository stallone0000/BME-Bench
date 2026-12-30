# Control 3: Decoupled 2-step classical baseline (Z-instrument ordering on H-residualized X/D)
arrange <- function(panels, seed) {
  xlabs <- names(seed)
  zlabs <- grep("^z", colnames(panels[[1]]), value = TRUE)
  d <- length(xlabs); K <- length(panels)
  Xr <- do.call(rbind, lapply(seq_len(K), function(g) {
    y <- panels[[g]]; H <- attr(y, "prior"); dg <- as.numeric(attr(y, "gain")[xlabs])
    sweep(qr.resid(qr(cbind(1, H)), y[, xlabs, drop = FALSE]), 2, dg, "/")
  }))
  Zr <- do.call(rbind, lapply(seq_len(K), function(g) {
    y <- panels[[g]]; H <- attr(y, "prior")
    qr.resid(qr(cbind(1, H)), y[, zlabs, drop = FALSE])
  }))
  sc <- matrix(0, d, d)
  for (i in seq_len(d)) {
    zi <- match(seed[[xlabs[i]]], zlabs); zi <- zi[!is.na(zi)]
    if (!length(zi)) next
    for (j in setdiff(seq_len(d), i)) {
      r_ji <- residuals(lm.fit(cbind(1, Xr[, i]), Xr[, j]))
      r_ij <- residuals(lm.fit(cbind(1, Xr[, j]), Xr[, i]))
      sc[i, j] <- sc[i, j] + max(abs(cor(Zr[, zi, drop = FALSE], r_ij))) - max(abs(cor(Zr[, zi, drop = FALSE], r_ji)))
    }
  }
  xlabs[order(rowSums(sc) - colSums(sc), decreasing = TRUE)]
}
