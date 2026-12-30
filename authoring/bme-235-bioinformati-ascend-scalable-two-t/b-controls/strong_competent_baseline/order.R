# Control 4: Strong Competent Baseline (Pooled Homoscedastic BIC Order Search)
if (!is.loaded("best_parents_ctrl")) dyn.load("/workspace/ctrl_core.so")

.ctrl_prep_stats <- function(panels) {
  K <- length(panels)
  M <- ncol(panels[[1L]])
  n_vec <- as.numeric(vapply(panels, nrow, integer(1)))
  S_all <- numeric(K * M * M)
  S_pool <- matrix(0, M, M)
  for (k in seq_len(K)) {
    Yc <- scale(panels[[k]], center = TRUE, scale = FALSE)
    Sk <- crossprod(Yc)
    S_all[((k - 1L) * M * M + 1L):(k * M * M)] <- as.numeric(Sk)
    S_pool <- S_pool + Sk
  }
  list(K = K, M = M, n_vec = n_vec, S_all = S_all, S_pool = S_pool, N = sum(n_vec))
}

.ctrl_select_z <- function(st, p, d, seed, L = 6L) {
  C <- cov2cor(st$S_pool)
  out <- vector("list", d)
  for (j in seq_len(d)) {
    xj <- p + j
    s_idx <- match(seed[[j]], paste0("z", seq_len(p)))
    s_idx <- s_idx[!is.na(s_idx)]
    top_z <- order(abs(C[seq_len(p), xj]), decreasing = TRUE)[seq_len(min(p, L))]
    cands <- unique(c(s_idx, top_z))
    if (length(cands) > L) cands <- cands[seq_len(L)]
    out[[j]] <- as.integer(sort(cands))
  }
  out
}

arrange <- function(panels, seed) {
  st <- .ctrl_prep_stats(panels)
  xlabs <- names(seed)
  d <- length(xlabs)
  p <- st$M - d
  pen <- 0.65 * log(st$N)
  z_cands <- .ctrl_select_z(st, p, d, seed, L = 6L)
  C <- cov2cor(st$S_pool)
  x_top <- lapply(seq_len(d), function(j) {
    cx <- abs(C[p + seq_len(d), p + j])
    cx[j] <- -1
    order(cx, decreasing = TRUE)[seq_len(min(d - 1L, 7L))]
  })

  cache <- new.env(hash = TRUE, parent = emptyenv())
  node_score <- function(j, preds) {
    xc <- intersect(preds, x_top[[j]])
    key <- paste(j, paste(sort(xc), collapse = ","), sep = "|")
    v <- cache[[key]]
    if (!is.null(v)) return(v)
    res <- .Call("best_parents_ctrl",
                 st$S_all, st$n_vec, as.integer(st$M), as.integer(p + j),
                 z_cands[[j]], as.integer(p + xc),
                 2L, 3L, 0L, as.numeric(pen))
    cache[[key]] <- res[[1L]]
    res[[1L]]
  }

  rem <- seq_len(d)
  ord <- integer(0)
  for (pos in seq_len(d)) {
    sc <- vapply(rem, function(j) node_score(j, ord) - node_score(j, setdiff(seq_len(d), j)), numeric(1))
    pick <- rem[which.min(sc)]
    ord <- c(ord, pick)
    rem <- setdiff(rem, pick)
  }

  total_sc <- function(o) {
    s <- 0
    for (pos in seq_len(d)) {
      preds <- if (pos == 1L) integer(0) else o[seq_len(pos - 1L)]
      s <- s + node_score(o[pos], preds)
    }
    s
  }

  cur_sc <- total_sc(ord)
  improved <- TRUE
  iter <- 0L
  while (improved && iter < 15L) {
    improved <- FALSE
    iter <- iter + 1L
    for (pos in seq_len(d - 1L)) {
      o2 <- ord
      o2[c(pos, pos + 1L)] <- o2[c(pos + 1L, pos)]
      preds_before <- if (pos == 1L) integer(0) else ord[seq_len(pos - 1L)]
      old2 <- node_score(ord[pos], preds_before) + node_score(ord[pos + 1L], c(preds_before, ord[pos]))
      new2 <- node_score(o2[pos], preds_before) + node_score(o2[pos + 1L], c(preds_before, o2[pos]))
      if (new2 < old2 - 1e-6) {
        ord <- o2
        cur_sc <- cur_sc + (new2 - old2)
        improved <- TRUE
      }
    }
    if (!improved) {
      best_o <- ord; best_s <- cur_sc
      for (i in seq_len(d)) {
        node <- ord[i]; rest <- ord[-i]
        for (pos in seq_len(d)) {
          if (pos == i) next
          o2 <- append(rest, node, after = pos - 1L)
          s2 <- total_sc(o2)
          if (s2 < best_s - 1e-6) { best_s <- s2; best_o <- o2 }
        }
      }
      if (best_s < cur_sc - 1e-6) { ord <- best_o; cur_sc <- best_s; improved <- TRUE }
    }
  }
  xlabs[ord]
}
