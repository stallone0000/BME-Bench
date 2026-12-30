# Control 3: decoupled/static pooled OLS on allowed (ignores Z confounding & heteroscedasticity)
estimate <- function(panels, seed, ord, pa, allowed) {
  Y <- do.call(rbind, lapply(panels, function(y) scale(y, scale = FALSE)))
  xlabs <- rownames(allowed)
  d <- length(xlabs)
  B <- matrix(0, d, d, dimnames = dimnames(allowed))
  for (j in seq_len(d)) {
    xc <- which(allowed[, j])
    if (!length(xc)) next
    if (length(xc) > 3L) {
      cors <- abs(cor(Y[, xlabs[xc], drop = FALSE], Y[, xlabs[j]]))
      xc <- xc[order(cors, decreasing = TRUE)[1:3]]
    }
    fit <- lm.fit(Y[, xlabs[xc], drop = FALSE], Y[, xlabs[j]])
    co <- fit$coefficients
    co[!is.finite(co)] <- 0
    co <- pmax(pmin(co, 3.0), -3.0)
    B[xc, j] <- co
  }
  B
}
