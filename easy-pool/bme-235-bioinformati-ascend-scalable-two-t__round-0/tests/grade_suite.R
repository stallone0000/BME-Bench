# Independent trusted grader.
# Regenerates truth deterministically in RAM, independently recomputes allowed
# eligibility masks from panels + returned ord, verifies all interface/graph
# invariants, and computes all 5 CONTRACT.md losses pooled and per regime.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3L) stop("Usage: grade_suite.R <inputs.rds> <outputs.rds> <out_json>")
in_path <- args[1L]
out_path <- args[2L]
json_path <- args[3L]

library(parallel)
source("/tests/gen_suite.R")

# Clean independent copy of CONTRACT.md / engine.R eligibility & DAG checks
g_topo_order <- function(A) {
  A <- (A != 0) * 1
  A[is.na(A)] <- 0
  k <- nrow(A)
  if (k == 0L) return(integer(0))
  indeg <- colSums(A)
  ord <- integer(0)
  zeros <- which(indeg == 0)
  while (length(zeros)) {
    v <- zeros[1L]
    zeros <- zeros[-1L]
    ord <- c(ord, v)
    nb <- which(A[v, ] != 0)
    for (u in nb) {
      indeg[u] <- indeg[u] - 1
      if (indeg[u] == 0) zeros <- c(zeros, u)
    }
    A[v, nb] <- 0
  }
  if (length(ord) != k) NULL else ord
}

g_is_dag <- function(A) !is.null(g_topo_order(A))

g_ci_pval <- function(x, y, S, C, n) {
  S <- S[S != x & S != y]
  df <- n - length(S) - 3
  if (df < 1) return(NA_real_)
  m <- C[c(x, y, S), c(x, y, S), drop = FALSE]
  P <- tryCatch(
    solve(m),
    error = function(e) tryCatch(solve(m + diag(1e-8, nrow(m))), error = function(e2) NULL)
  )
  if (is.null(P)) return(NA_real_)
  den <- sqrt(P[1, 1] * P[2, 2])
  if (!is.finite(den) || den <= 0) return(NA_real_)
  rho <- max(min(-P[1, 2] / den, 1 - 1e-10), -1 + 1e-10)
  2 * pnorm(-abs(sqrt(df) * atanh(rho)))
}

g_screen <- function(target, rest, mb, C, n) {
  v <- c(target, rest)
  cross <- C[v, target]
  vari <- rep(1, length(v))
  if (length(mb)) {
    L <- C[v, mb, drop = FALSE]
    Q <- L %*% solve(C[mb, mb, drop = FALSE])
    cross <- cross - Q %*% L[1, ]
    vari <- vari - rowSums(Q * L)
  }
  r <- as.vector(cross[-1]) / sqrt(vari[-1] * vari[1])
  2 * pnorm(-sqrt(n - length(mb) - 3) * atanh(pmin(abs(r), 1 - 1e-10)))
}

g_iamb <- function(target, pool, C, n, alpha, max_cond) {
  pool <- setdiff(pool, target)
  mb <- character(0)
  repeat {
    rest <- setdiff(pool, mb)
    if (!length(rest) || length(mb) >= max_cond) break
    pv <- g_screen(target, rest, mb, C, n)
    pv[is.na(pv)] <- 1
    k <- which.min(pv)
    if (pv[k] <= alpha) mb <- c(mb, rest[k]) else break
  }
  changed <- TRUE
  while (changed && length(mb)) {
    changed <- FALSE
    for (w in mb) {
      p <- g_ci_pval(target, w, setdiff(mb, w), C, n)
      if (!is.na(p) && p > alpha) {
        mb <- setdiff(mb, w)
        changed <- TRUE
        break
      }
    }
  }
  mb
}

recompute_allowed <- function(panels, ord) {
  zlabs <- grep("^z", colnames(panels[[1L]]), value = TRUE)
  xlabs <- grep("^x", colnames(panels[[1L]]), value = TRUE)
  is_z <- setNames(c(rep(TRUE, length(zlabs)), rep(FALSE, length(xlabs))), c(zlabs, xlabs))
  d <- length(xlabs)
  Y <- do.call(rbind, lapply(panels, function(y) scale(y, scale = FALSE)))
  n <- nrow(Y) - length(panels) + 1L
  C <- cov2cor(crossprod(Y))
  ord <- unname(ord)
  M <- outer(match(xlabs, ord), match(xlabs, ord), "<") * 0.5
  pa <- setNames(lapply(xlabs, function(xi) {
    pool <- c(zlabs, xlabs[which(M[, match(xi, xlabs)] == 0.5)])
    g_iamb(xi, pool, C, n, 0.12, 10)
  }), xlabs)
  build_S <- function(i, j) {
    cand <- setdiff(union(pa[[xlabs[i]]], pa[[xlabs[j]]]), xlabs[c(i, j)])
    keep <- vapply(cand, function(w) {
      if (is_z[w]) return(TRUE)
      wi <- match(w, xlabs)
      (!is.na(M[wi, i]) && M[wi, i] %in% c(0.5, 1)) &&
        (!is.na(M[wi, j]) && M[wi, j] %in% c(0.5, 1))
    }, logical(1))
    cand[keep]
  }
  allowed <- matrix(FALSE, d, d, dimnames = list(xlabs, xlabs))
  for (j in seq_len(d)) {
    for (xi in intersect(pa[[j]], xlabs)) {
      i <- match(xi, xlabs)
      allowed[i, j] <- g_ci_pval(xi, xlabs[j], build_S(i, j), C, n) <= 0.25
    }
  }
  allowed
}

reachability <- function(W) {
  d <- nrow(W)
  G <- (W != 0) * 1L
  R <- G
  P <- G
  for (k in seq_len(d - 1L)) {
    P <- ((P %*% G) > 0) * 1L
    R <- ((R + P) > 0) * 1L
  }
  diag(R) <- 0L
  R > 0L
}

total_response <- function(W) {
  d <- nrow(W)
  solve(diag(d) - W) - diag(d)
}

check_one_system <- function(idx) {
  item <- suite[[idx]]
  res <- outputs[[idx]]
  panels <- item$panels
  xlabs <- grep("^x", colnames(panels[[1L]]), value = TRUE)
  d <- length(xlabs)

  # Verify input fingerprint matches what worker received
  if (abs(panel_fingerprint(panels) - panel_fingerprint(inputs[[idx]])) > 1e-9) {
    return(list(ok = FALSE, reason = "input_fingerprint_mismatch"))
  }
  if (!is.null(res$error)) {
    return(list(ok = FALSE, reason = paste0("worker_error: ", res$error)))
  }
  if (!isTRUE(res$estimate_called)) {
    return(list(ok = FALSE, reason = "estimate_not_called"))
  }
  ord <- res$ord
  if (!is.character(ord) || !is.null(dim(ord)) ||
      length(ord) != d || !identical(sort(unname(ord)), sort(xlabs))) {
    return(list(ok = FALSE, reason = "invalid_ord"))
  }
  P <- res$P
  if (!is.matrix(P) || !is.numeric(P) || is.logical(P) || is.complex(P)) {
    return(list(ok = FALSE, reason = "invalid_P_type"))
  }
  allowed <- recompute_allowed(panels, ord)
  if (!identical(dimnames(P), dimnames(allowed))) {
    return(list(ok = FALSE, reason = "invalid_dimnames"))
  }
  if (!all(is.finite(P))) {
    return(list(ok = FALSE, reason = "non_finite_P"))
  }
  if (!all(abs(P) <= 3)) {
    return(list(ok = FALSE, reason = "abs_P_exceeds_3"))
  }
  if (!all(P[!allowed] == 0)) {
    return(list(ok = FALSE, reason = "ineligible_edge_nonzero"))
  }
  if (!all(colSums(P != 0) <= 3L)) {
    return(list(ok = FALSE, reason = "indegree_exceeds_3"))
  }
  if (!g_is_dag(P)) {
    return(list(ok = FALSE, reason = "cycle_detected"))
  }

  if (item$kind == "boundary") {
    return(list(ok = TRUE, kind = "boundary", regime = item$regime))
  }

  # Graded metrics contribution
  B <- item$B
  AB <- reachability(B)
  AP <- reachability(P)
  TB <- total_response(B)
  TPm <- total_response(P)
  HB <- AB & (B == 0)
  HP <- AP & (P == 0)
  list(
    ok = TRUE,
    kind = "graded",
    regime = item$regime,
    tp = sum(AB & AP),
    fp = sum((!AB) & AP),
    fn = sum(AB & (!AP)),
    d_num = sum((P - B)^2),
    d_den = sum(B^2),
    t_num = sum((TPm - TB)^2),
    t_den = sum(TB^2),
    h_sym = sum(HB != HP),
    h_den = sum(HB) + sum(HP)
  )
}

suite <- generate_full_suite()
inputs <- readRDS(in_path)
outputs <- readRDS(out_path)

if (length(outputs) != length(suite)) {
  stop(sprintf("Output count mismatch: got %d, expected %d", length(outputs), length(suite)))
}

checked <- mclapply(seq_along(suite), check_one_system, mc.cores = 2L)

# Aggregate results
boundary_total <- 0L
boundary_pass <- 0L
boundary_fails <- character(0)

graded_total <- 0L
graded_inv_pass <- 0L
graded_inv_fails <- character(0)

init_acc <- function() {
  list(tp = 0, fp = 0, fn = 0, d_num = 0, d_den = 0, t_num = 0, t_den = 0, h_sym = 0, h_den = 0, n = 0L)
}
pool_acc <- init_acc()
reg_accs <- setNames(lapply(REGIME_IDS, function(x) init_acc()), REGIME_IDS)

for (i in seq_along(checked)) {
  ch <- checked[[i]]
  item <- suite[[i]]
  if (item$kind == "boundary") {
    boundary_total <- boundary_total + 1L
    if (isTRUE(ch$ok)) {
      boundary_pass <- boundary_pass + 1L
    } else {
      boundary_fails <- c(boundary_fails, paste0(item$regime, ":", ch$reason))
    }
  } else {
    graded_total <- graded_total + 1L
    if (isTRUE(ch$ok)) {
      graded_inv_pass <- graded_inv_pass + 1L
      r <- ch$regime
      for (fld in c("tp", "fp", "fn", "d_num", "d_den", "t_num", "t_den", "h_sym", "h_den")) {
        pool_acc[[fld]] <- pool_acc[[fld]] + ch[[fld]]
        reg_accs[[r]][[fld]] <- reg_accs[[r]][[fld]] + ch[[fld]]
      }
      pool_acc$n <- pool_acc$n + 1L
      reg_accs[[r]]$n <- reg_accs[[r]]$n + 1L
    } else {
      if (length(graded_inv_fails) < 20L) {
        graded_inv_fails <- c(graded_inv_fails, paste0(item$regime, "#", i, ":", ch$reason))
      }
    }
  }
}

compute_losses <- function(acc) {
  if (acc$n == 0L || (acc$tp + acc$fn) <= 0 || acc$d_den <= 0 || acc$t_den <= 0 || acc$h_den <= 0) {
    return(list(
      missed_ancestry = 1.0,
      false_ancestry = 1.0,
      direct_coef_error = 10.0,
      total_response_error = 10.0,
      indirect_f1_loss = 1.0
    ))
  }
  list(
    missed_ancestry = acc$fn / (acc$tp + acc$fn),
    false_ancestry = acc$fp / max(1, acc$tp + acc$fp),
    direct_coef_error = sqrt(acc$d_num / acc$d_den),
    total_response_error = sqrt(acc$t_num / acc$t_den),
    indirect_f1_loss = acc$h_sym / acc$h_den
  )
}

# Serialize clean JSON (no external packages needed)
j_str <- function(x) {
  x <- gsub("\\\\", "\\\\\\\\", as.character(x))
  x <- gsub("\"", "\\\\\"", x)
  x <- gsub("\n", "\\\\n", x)
  paste0("\"", x, "\"")
}
j_num <- function(x) {
  if (!is.finite(x)) return("null")
  sprintf("%.12g", as.numeric(x))
}
j_bool <- function(x) if (isTRUE(x)) "true" else "false"
j_vec_str <- function(v) {
  if (!length(v)) return("[]")
  paste0("[", paste(vapply(v, j_str, character(1)), collapse = ", "), "]")
}
j_losses <- function(ls) {
  paste0(
    "{",
    "\"missed_ancestry\": ", j_num(ls$missed_ancestry), ", ",
    "\"false_ancestry\": ", j_num(ls$false_ancestry), ", ",
    "\"direct_coef_error\": ", j_num(ls$direct_coef_error), ", ",
    "\"total_response_error\": ", j_num(ls$total_response_error), ", ",
    "\"indirect_f1_loss\": ", j_num(ls$indirect_f1_loss),
    "}"
  )
}

pooled_losses <- compute_losses(pool_acc)
reg_json_parts <- vapply(REGIME_IDS, function(rid) {
  ls <- compute_losses(reg_accs[[rid]])
  paste0(j_str(rid), ": {\"n\": ", reg_accs[[rid]]$n, ", \"losses\": ", j_losses(ls), "}")
}, character(1))

json_out <- paste0(
  "{\n",
  "  \"boundary\": {\"total\": ", boundary_total, ", \"pass\": ", boundary_pass,
  ", \"fails\": ", j_vec_str(boundary_fails), "},\n",
  "  \"graded_invariants\": {\"total\": ", graded_total, ", \"pass\": ", graded_inv_pass,
  ", \"fails\": ", j_vec_str(graded_inv_fails), "},\n",
  "  \"pooled\": {\"n\": ", pool_acc$n, ", \"losses\": ", j_losses(pooled_losses), "},\n",
  "  \"regimes\": {\n    ", paste(reg_json_parts, collapse = ",\n    "), "\n  }\n",
  "}\n"
)

writeLines(json_out, con = json_path)
