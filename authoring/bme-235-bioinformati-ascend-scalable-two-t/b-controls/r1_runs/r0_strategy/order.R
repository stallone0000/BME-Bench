# Control 5: Round-0 winning strategy (shared-slope cohort-heteroscedastic Gaussian BIC on Z & X only,
# ignoring prior H, target gains D_g, and delayed feedback L!)
.prep_r0 <- function(panels) {
  cn <- colnames(panels[[1]])
  zlabs <- grep("^z", cn, value = TRUE); xlabs <- grep("^x", cn, value = TRUE)
  p <- length(zlabs); d <- length(xlabs); K <- length(panels)
  Grams <- vector("list", K); n_vec <- integer(K)
  for (g in seq_len(K)) {
    y <- panels[[g]]; n_vec[g] <- nrow(y)
    W <- sweep(y[, c(zlabs, xlabs), drop = FALSE], 2, colMeans(y[, c(zlabs, xlabs), drop = FALSE]), "-")
    Grams[[g]] <- crossprod(W)
  }
  list(Grams = Grams, n = n_vec, zlabs = zlabs, xlabs = xlabs, p = p, d = d, K = K)
}

.fit_r0 <- function(pr, j, idx) {
  K <- pr$K; yj <- pr$p + j; q <- length(idx)
  yy <- vapply(seq_len(K), function(g) pr$Grams[[g]][yj, yj], numeric(1))
  if (q == 0L) return(list(coef = numeric(0), nll = sum(pr$n * log(pmax(yy / pr$n, 1e-8)))))
  Gsub <- lapply(seq_len(K), function(g) pr$Grams[[g]][idx, idx, drop = FALSE])
  rsub <- lapply(seq_len(K), function(g) pr$Grams[[g]][idx, yj])
  w <- rep(1, K); beta <- numeric(q); s2 <- numeric(K)
  for (it in 1:3) {
    Gtot <- w[1] * Gsub[[1]]; rtot <- w[1] * rsub[[1]]
    if (K > 1L) for (g in 2:K) { Gtot <- Gtot + w[g] * Gsub[[g]]; rtot <- rtot + w[g] * rsub[[g]] }
    beta <- tryCatch(solve(Gtot + diag(1e-7, q), rtot), error = function(e) numeric(q))
    for (g in seq_len(K)) {
      rss <- yy[g] - 2 * sum(beta * rsub[[g]]) + as.numeric(crossprod(beta, Gsub[[g]] %*% beta))
      s2[g] <- max(rss / pr$n[g], 1e-8)
    }
    w <- 1 / s2
  }
  list(coef = beta, nll = sum(pr$n * log(s2)))
}

arrange <- function(panels, seed) {
  pr <- .prep_r0(panels); d <- pr$d; p <- pr$p; Ntot <- sum(pr$n)
  z_cands <- lapply(seq_len(d), function(j) {
    si <- match(seed[[pr$xlabs[j]]], pr$zlabs); si <- si[!is.na(si)]
    if (length(si) > 3L) si <- si[1:3]
    si
  })
  # Greedy forward root selection using R0 cohort-heteroscedastic BIC (no gain, no prior)
  S <- integer(0); rem <- seq_len(d)
  for (pos in seq_len(d)) {
    if (length(rem) == 1L) { S <- c(S, rem); break }
    sc <- vapply(rem, function(j) {
      .fit_r0(pr, j, c(z_cands[[j]], p + S))$nll
    }, numeric(1))
    pick <- rem[which.min(sc)]; S <- c(S, pick); rem <- setdiff(rem, pick)
  }
  pr$xlabs[S]
}
