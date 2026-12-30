# Quick test of Opt_v3 ordering on calibrate4.R data
lines <- readLines("/cal/calibrate4.R")
cut <- grep("^arrange_opt_v2 <-", lines)[1] - 1
eval(parse(text = lines[1:cut]))

# Forward root invariance score: how much does panel-specific regression on (Z_cand, X_S, H) beat shared-coef regression?
# For a TRUE NEXT ROOT j (no parents in R), X_{g,j}/d_{g,j} = Z A_j + X_S B_j + H L_j + E_{g,j}/d_{g,j} is EXACTLY invariant!
# For a NON-ROOT j (has parent i in R), X_{g,j}/d_{g,j} contains d_{g,i} * B_{ij} * (Z A_i + H L_i) -> NON-INVARIANT across g!
root_invariance_score <- function(pr, j, S, z_cand) {
  p <- pr$p; d <- pr$d; K <- pr$K; yj <- p + j
  # Regress X_{g,j} on d_{g,j} * [Z_cand, X_S, ALL H] -> compare shared-coef WLS NLL vs panel-specific NLL!
  # Wait: n_g can be 28..64, d <= 13, so all H + S + z_cand might be close to n_g!
  # Better: use top-4 z_cand + S (up to 4 most correlated) + ALL H? If d + |S| + |Z| > min(n_vec) - 5, trim Z/S!
  s_use <- S
  if (length(s_use) > 4L) {
    # pick top 4 correlated with j
    Ctot <- Reduce(`+`, lapply(pr$Grams, function(G) G[p + s_use, yj]))
    s_use <- s_use[order(abs(Ctot), decreasing = TRUE)[1:4]]
  }
  max_q <- max(3L, min(pr$n) - 6L)
  idx_H <- (p + d + 1L):(p + 2L * d)
  z_use <- z_cand[seq_len(min(length(z_cand), max(0L, max_q - d - length(s_use))))]
  idx <- c(z_use, p + s_use, idx_H)
  q <- length(idx)
  sh <- fit_wls(pr$Grams, pr$D, pr$n, p, d, j, idx, 3L, FALSE)
  nll_sep <- 0
  for (g in seq_len(K)) {
    G <- pr$Grams[[g]]; yy <- G[yj, yj]
    Gs <- G[idx, idx, drop = FALSE]; rs <- G[idx, yj]
    bg <- tryCatch(solve(Gs + diag(1e-6, q), rs), error = function(e) numeric(q))
    rss <- yy - 2 * sum(bg * rs) + as.numeric(crossprod(bg, Gs %*% bg))
    nll_sep <- nll_sep + pr$n[g] * log(max(rss / pr$n[g], 1e-8))
  }
  sh$nll - nll_sep
}

# Fast cached BIC evaluator for general swaps/insertions
arrange_opt_v3 <- function(panels, seed) {
  pr <- prep_all(panels); d <- pr$d; p <- pr$p
  z_cands <- top_z_condH(pr, seed, 5L)

  # Step 1: Forward root peeling by multi-condition invariance LRT!
  S <- integer(0)
  rem <- seq_len(d)
  for (pos in seq_len(d)) {
    if (length(rem) == 1L) { S <- c(S, rem); break }
    sc <- vapply(rem, function(j) root_invariance_score(pr, j, S, z_cands[[j]]), numeric(1))
    pick <- rem[which.min(sc)]
    S <- c(S, pick)
    rem <- setdiff(rem, pick)
  }
  ord <- S

  # Step 2: Full-DAG BIC hill climbing with BOTH adjacent swaps AND general move-to-position!
  cache <- new.env(hash = TRUE, parent = emptyenv())
  sc_node <- function(j, preds) {
    key <- paste0(j, ":", paste(sort(preds), collapse = ","))
    val <- cache[[key]]
    if (!is.null(val)) return(val)
    val <- score_node_fast(pr, j, z_cands[[j]], preds, 1.0, FALSE, 2L)$bic
    cache[[key]] <- val
    val
  }
  eval_ord <- function(o) {
    s <- 0
    for (k in seq_len(d)) {
      preds <- if (k > 1L) o[seq_len(k - 1L)] else integer(0)
      s <- s + sc_node(o[k], preds)
    }
    s
  }
  cur_tot <- eval_ord(ord)
  for (pass in 1:4) {
    changed <- FALSE
    # Try moving each node to every other position (only recomputes affected range!)
    for (i in seq_len(d)) {
      u <- ord[i]
      best_tot <- cur_tot; best_ord <- NULL
      for (pos in seq_len(d)) {
        if (pos == i) next
        o2 <- append(ord[-i], u, after = pos - 1L)
        # Recompute only positions min(i,pos)..max(i,pos)
        lo <- min(i, pos); hi <- max(i, pos)
        old_seg <- 0; new_seg <- 0
        for (k in lo:hi) {
          p_old <- if (k > 1L) ord[seq_len(k - 1L)] else integer(0)
          p_new <- if (k > 1L) o2[seq_len(k - 1L)] else integer(0)
          old_seg <- old_seg + sc_node(ord[k], p_old)
          new_seg <- new_seg + sc_node(o2[k], p_new)
        }
        cand_tot <- cur_tot - old_seg + new_seg
        if (cand_tot < best_tot - 1e-6) { best_tot <- cand_tot; best_ord <- o2 }
      }
      if (!is.null(best_ord)) {
        ord <- best_ord; cur_tot <- best_tot; changed <- TRUE
      }
    }
    if (!changed) break
  }
  pr$xlabs[ord]
}

estimate_v3 <- function(panels, seed, ord, pa, allowed) {
  pr <- prep_all(panels); d <- pr$d; p <- pr$p
  z_cands <- top_z_condH(pr, seed, 6L)
  P <- matrix(0, d, d, dimnames = dimnames(allowed))
  Q <- matrix(0, d, d, dimnames = dimnames(allowed))
  for (j in seq_len(d)) {
    x_all <- which(allowed[, j])
    pa_z <- match(intersect(pa[[pr$xlabs[j]]], pr$zlabs), pr$zlabs)
    zc <- unique(c(pa_z, z_cands[[j]]))[seq_len(min(7L, p))]; zc <- zc[!is.na(zc)]
    fit <- score_node_fast(pr, j, zc, x_all, 0.95, FALSE, 3L)
    nz <- length(fit$sZ); nb <- length(fit$sB); nh <- length(fit$sH)
    if (nb > 0L) P[fit$sB, j] <- pmax(pmin(fit$coef[(nz + 1L):(nz + nb)], 3), -3)
    if (nh > 0L) Q[fit$sH, j] <- pmax(pmin(fit$coef[(nz + nb + 1L):(nz + nb + nh)], 3), -3)
  }
  attr(P, "lag") <- Q; P
}

N_cal <- 50L
regimes <- c("R1", "R2", "R3", "R4")
ceilings <- list(
  Pooled = c(anc = 0.1135, ind = 0.177, dir = 0.376, xlag = 0.289, prop = 0.364),
  R1 = c(anc = 0.114, ind = 0.188, dir = 0.387, xlag=0.257, prop=0.338),
  R2 = c(anc = 0.123, ind = 0.188, dir = 0.380, xlag=0.250, prop=0.334),
  R3 = c(anc = 0.143, ind = 0.183, dir = 0.367, xlag=0.377, prop=0.461),
  R4 = c(anc = 0.082, ind = 0.166, dir = 0.404, xlag=0.275, prop=0.358)
)
all_t <- list(); all_o <- list()
for (rg in regimes) {
  trues <- vector("list", N_cal); po <- vector("list", N_cal)
  t0 <- proc.time()[3]
  for (m in seq_len(N_cal)) {
    sys <- gen_system(rg, match(rg, regimes) * 10000L + m)
    trues[[m]] <- sys
    r <- infer(sys$panels, arrange_opt_v3, estimate_v3)
    po[[m]] <- list(P=r, Q=attr(r,"lag"))
  }
  cl <- ceilings[[rg]]
  mp <- eval_group(po, trues)
  cat(sprintf("%s (%.1fs): anc=%.4f(%.2f) ind=%.4f(%.2f) dir=%.4f(%.2f) xlag=%.4f(%.2f) prop=%.4f(%.2f)\n",
      rg, proc.time()[3]-t0, mp[1], mp[1]/cl[1], mp[2], mp[2]/cl[2], mp[3], mp[3]/cl[3], mp[4], mp[4]/cl[4], mp[5], mp[5]/cl[5]))
  all_t <- c(all_t, trues); all_o <- c(all_o, po)
}
cl <- ceilings[["Pooled"]]; mp <- eval_group(all_o, all_t)
cat(sprintf("POOLED   : anc=%.4f(%.2f) ind=%.4f(%.2f) dir=%.4f(%.2f) xlag=%.4f(%.2f) prop=%.4f(%.2f)\n",
    mp[1], mp[1]/cl[1], mp[2], mp[2]/cl[2], mp[3], mp[3]/cl[3], mp[4], mp[4]/cl[4], mp[5], mp[5]/cl[5]))
