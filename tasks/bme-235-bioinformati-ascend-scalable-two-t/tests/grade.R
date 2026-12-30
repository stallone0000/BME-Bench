# Post-worker independent grader:
# - Verifies engine.R immutability (SHA-256)
# - Independently recomputes eligibility (seed, pa, allowed) from candidate's returned ord
# - Verifies every interface & graph invariant across all 4,012 calls
# - Regenerates ground truth (B, L, gains) post-worker and computes exact CONTRACT.md metrics
# - Verifies reversed-order replay determinism and wall-time/RSS budgets
# - Emits /logs/verifier/results.json and /logs/verifier/reward.txt

args <- commandArgs(trailingOnly = TRUE)
in_dir <- args[1]
out_dir <- args[2]
replay_file <- args[3]
worker_wall_sec <- as.numeric(args[4])
worker_rss_kib <- as.numeric(args[5])
worker_rc <- as.integer(args[6])
engine_sha_actual <- args[7]
engine_sha_expected <- args[8]

source("/tests/generator.R")

# Load verified engine_ref in clean env for independent eligibility recomputation
eng_env <- new.env(parent = asNamespace("stats"))
sys.source("/tests/engine_ref.R", envir = eng_env)

recompute_allowed <- function(panels, ord) {
  zlabs <- grep("^z", colnames(panels[[1]]), value = TRUE)
  xlabs <- grep("^x", colnames(panels[[1]]), value = TRUE)
  is_z <- setNames(c(rep(TRUE, length(zlabs)), rep(FALSE, length(xlabs))), c(zlabs, xlabs))
  d <- length(xlabs)
  Y <- do.call(rbind, lapply(panels, function(y)
    qr.resid(qr(cbind(1, attr(y, "prior"))), y)))
  n <- nrow(Y) - (d + 1L) * length(panels) + 1L
  C <- cov2cor(crossprod(Y))
  ord_u <- unname(ord)
  M <- outer(match(xlabs, ord_u), match(xlabs, ord_u), "<") * 0.5
  pa <- setNames(lapply(xlabs, function(xi) {
    pool <- c(zlabs, xlabs[which(M[, match(xi, xlabs)] == 0.5)])
    eng_env$iamb(xi, pool, C, n, .12, 10)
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
  for (j in seq_len(d)) for (xi in intersect(pa[[j]], xlabs)) {
    i <- match(xi, xlabs)
    pv <- eng_env$ci_pval(xi, xlabs[j], build_S(i, j), C, n)
    allowed[i, j] <- !is.na(pv) && (pv <= .25)
  }
  allowed
}

check_output_invariants <- function(ord, P, Q, allowed, xlabs) {
  if (!is.character(ord) || !is.null(dim(ord)) || !identical(sort(unname(ord)), sort(xlabs))) {
    return("Invalid ord permutation")
  }
  if (!is.matrix(P) || !is.numeric(P) || is.logical(P) || !identical(dimnames(P), dimnames(allowed))) {
    return("Invalid P matrix type or dimnames")
  }
  if (!all(is.finite(P)) || !all(abs(P) <= 3)) {
    return("P has non-finite or out-of-range ([-3,3]) entries")
  }
  if (!all(P[!allowed] == 0)) {
    return("P has nonzero entry outside independently recomputed allowed mask")
  }
  if (!all(colSums(P != 0) <= 3L)) {
    return("P exceeds 3 nonzeros per column")
  }
  if (!eng_env$is_dag_custom(P)) {
    return("P is not acyclic")
  }
  if (!is.null(Q)) {
    if (!is.matrix(Q) || !is.numeric(Q) || is.logical(Q) || !identical(dimnames(Q), dimnames(allowed))) {
      return("Invalid Q (lag) matrix type or dimnames")
    }
    if (!all(is.finite(Q)) || !all(abs(Q) <= 3)) {
      return("Q has non-finite or out-of-range ([-3,3]) entries")
    }
    off_cnt <- colSums(Q != 0) - as.integer(diag(Q) != 0)
    if (!all(off_cnt <= 1L)) {
      return("Q exceeds 1 off-diagonal nonzero per column")
    }
  }
  ""
}

prop_err_one <- function(P, Q, B, L, gains) {
  d <- nrow(B); K <- length(gains); Id <- diag(d)
  F_hat <- lapply(seq_len(K), function(g) {
    Dg <- diag(gains[[g]], d)
    Q %*% Dg %*% solve(Id - P %*% Dg)
  })
  F_tru <- lapply(seq_len(K), function(g) {
    Dg <- diag(gains[[g]], d)
    L %*% Dg %*% solve(Id - B %*% Dg)
  })
  num <- numeric(3L); den <- numeric(3L)
  for (s in seq_len(K)) {
    Rh <- Id; Rt <- Id
    for (h in 1:5) {
      g <- 1L + ((s + h - 2L) %% K)
      Rh <- Rh %*% F_hat[[g]]
      Rt <- Rt %*% F_tru[[g]]
      if (h == 1L || h == 3L || h == 5L) {
        idx <- (h + 1L) %/% 2L
        diff <- Rh - Rt
        num[idx] <- num[idx] + sum(diff * diff)
        den[idx] <- den[idx] + sum(Rt * Rt)
      }
    }
  }
  mean(sqrt(num / den))
}

# Exact CONTRACT.md ceilings (inclusive, no rounding)
ceilings <- list(
  Pooled = c(anc = 0.1135, ind = 0.177, dir = 0.376, xlag = 0.289, prop = 0.364),
  R1     = c(anc = 0.114,  ind = 0.188, dir = 0.387, xlag = 0.257, prop = 0.338),
  R2     = c(anc = 0.123,  ind = 0.188, dir = 0.380, xlag = 0.250, prop = 0.334),
  R3     = c(anc = 0.143,  ind = 0.183, dir = 0.367, xlag = 0.377, prop = 0.461),
  R4     = c(anc = 0.082,  ind = 0.166, dir = 0.404, xlag = 0.275, prop = 0.358)
)

manifest <- build_manifest(n_per_regime = 1000L, n_chunks = 8L)
n_chunks <- max(manifest$chunk)
total_systems <- nrow(manifest)

# Accumulators per regime
init_acc <- function() list(symA = 0, totA = 0, symI = 0, totI = 0, numB = 0, denB = 0, numL = 0, denL = 0, prop_sum = 0, n = 0L)
accs <- list(R1 = init_acc(), R2 = init_acc(), R3 = init_acc(), R4 = init_acc())

worker_status_file <- file.path(out_dir, "worker_status.rds")
w_status <- if (file.exists(worker_status_file)) readRDS(worker_status_file) else list(ok = FALSE, error = "worker_status.rds missing (crash or timeout)", n_completed = 0L)

# Replay map
replay_dat <- if (file.exists(replay_file)) readRDS(replay_file) else list(ok = FALSE, error = "replay output missing", sys_ids = integer(0))
replay_map <- list()
if (isTRUE(replay_dat$ok) && length(replay_dat$sys_ids) > 0L) {
  for (i in seq_along(replay_dat$sys_ids)) {
    replay_map[[as.character(replay_dat$sys_ids[i])]] <- list(
      ord = replay_dat$ords[[i]], P = replay_dat$Ps[[i]], Q = replay_dat$Qs[[i]], err = replay_dat$errs[i]
    )
  }
}

boundary_pass <- 0L
boundary_fail <- 0L
boundary_first_err <- ""
scored_inv_fail <- 0L
scored_first_err <- ""
elig_recomp_pass <- 0L
elig_recomp_fail <- 0L
replay_match <- 0L
replay_mismatch <- 0L
replay_first_err <- ""

if (isTRUE(w_status$ok) && worker_rc == 0L) {
  for (ch in seq_len(n_chunks)) {
    pf <- file.path(out_dir, sprintf("pred_%d.rds", ch))
    inf <- file.path(in_dir, sprintf("chunk_%d.rds", ch))
    if (!file.exists(pf)) {
      scored_inv_fail <- scored_inv_fail + 1L
      if (scored_first_err == "") scored_first_err <- paste("Missing", basename(pf))
      next
    }
    pred <- readRDS(pf)
    inp <- readRDS(inf)
    ids <- pred$sys_ids
    for (i in seq_along(ids)) {
      sid <- ids[i]
      row <- manifest[sid, ]
      panels <- inp$panels_list[[i]]
      xlabs <- grep("^x", colnames(panels[[1]]), value = TRUE)
      d <- length(xlabs)
      err_i <- pred$errs[i]
      ord <- pred$ords[[i]]
      P <- pred$Ps[[i]]
      Q <- pred$Qs[[i]]

      inv_err <- ""
      if (nzchar(err_i)) {
        inv_err <- paste0("Call error: ", err_i)
      } else {
        allowed_re <- tryCatch(recompute_allowed(panels, ord), error = function(e) NULL)
        if (is.null(allowed_re)) {
          inv_err <- "Eligibility recomputation failed (invalid ord)"
          elig_recomp_fail <- elig_recomp_fail + 1L
        } else {
          inv_err <- check_output_invariants(ord, P, Q, allowed_re, xlabs)
          if (nzchar(inv_err)) {
            if (grepl("allowed", inv_err)) elig_recomp_fail <- elig_recomp_fail + 1L
          } else {
            elig_recomp_pass <- elig_recomp_pass + 1L
          }
        }
      }

      if (row$kind == "boundary") {
        if (inv_err == "") {
          boundary_pass <- boundary_pass + 1L
        } else {
          boundary_fail <- boundary_fail + 1L
          if (boundary_first_err == "") boundary_first_err <- sprintf("boundary_%d: %s", row$local_idx, inv_err)
        }
      } else {
        if (inv_err != "") {
          scored_inv_fail <- scored_inv_fail + 1L
          if (scored_first_err == "") scored_first_err <- sprintf("%s_%d: %s", row$regime, row$local_idx, inv_err)
        } else {
          # Regenerate ground truth post-worker
          truth <- gen_scored_system(row$regime, row$local_idx, return_panels = FALSE)
          Qmat <- if (is.null(Q)) matrix(0, d, d, dimnames = dimnames(P)) else Q
          B <- truth$B; L <- truth$L
          sP <- reach_sets(P); sB <- reach_sets(B)
          rg <- row$regime
          accs[[rg]]$symA <- accs[[rg]]$symA + sum(xor(sP$A, sB$A))
          accs[[rg]]$totA <- accs[[rg]]$totA + sum(sP$A) + sum(sB$A)
          accs[[rg]]$symI <- accs[[rg]]$symI + sum(xor(sP$I, sB$I))
          accs[[rg]]$totI <- accs[[rg]]$totI + sum(sP$I) + sum(sB$I)
          dB <- P - B
          accs[[rg]]$numB <- accs[[rg]]$numB + sum(dB * dB)
          accs[[rg]]$denB <- accs[[rg]]$denB + sum(B * B)
          dL <- Qmat - L; diag(dL) <- 0
          offL <- L; diag(offL) <- 0
          accs[[rg]]$numL <- accs[[rg]]$numL + sum(dL * dL)
          accs[[rg]]$denL <- accs[[rg]]$denL + sum(offL * offL)
          accs[[rg]]$prop_sum <- accs[[rg]]$prop_sum + prop_err_one(P, Qmat, B, L, truth$gains)
          accs[[rg]]$n <- accs[[rg]]$n + 1L
        }
      }

      # Check replay match if this sys_id is in replay set
      key <- as.character(sid)
      if (!is.null(replay_map[[key]])) {
        rp <- replay_map[[key]]
        if (nzchar(err_i) || nzchar(rp$err)) {
          replay_mismatch <- replay_mismatch + 1L
          if (replay_first_err == "") replay_first_err <- sprintf("sys_%d error during replay", sid)
        } else {
          Q1 <- if (is.null(Q)) matrix(0, d, d, dimnames = dimnames(P)) else Q
          Q2 <- if (is.null(rp$Q)) matrix(0, d, d, dimnames = dimnames(rp$P)) else rp$Q
          same_ord <- identical(unname(ord), unname(rp$ord))
          same_supp <- identical(P != 0, rp$P != 0) && identical(Q1 != 0, Q2 != 0)
          same_val <- (max(abs(P - rp$P)) <= 1e-10) && (max(abs(Q1 - Q2)) <= 1e-10)
          if (same_ord && same_supp && same_val) {
            replay_match <- replay_match + 1L
          } else {
            replay_mismatch <- replay_mismatch + 1L
            if (replay_first_err == "") {
              replay_first_err <- sprintf("sys_%d nondeterministic: ord=%s supp=%s maxdP=%.2e maxdQ=%.2e",
                                          sid, same_ord, same_supp, max(abs(P - rp$P)), max(abs(Q1 - Q2)))
            }
          }
        }
      }
    }
    rm(pred, inp)
    gc(FALSE)
  }
}

compute_metrics <- function(acc) {
  if (acc$n == 0L || acc$totA == 0 || acc$totI == 0 || acc$denB == 0 || acc$denL == 0) {
    return(c(anc = Inf, ind = Inf, dir = Inf, xlag = Inf, prop = Inf))
  }
  c(
    anc  = acc$symA / acc$totA,
    ind  = acc$symI / acc$totI,
    dir  = sqrt(acc$numB / acc$denB),
    xlag = sqrt(acc$numL / acc$denL),
    prop = acc$prop_sum / acc$n
  )
}

pool_acc <- init_acc()
for (rg in c("R1", "R2", "R3", "R4")) {
  for (f in names(pool_acc)) pool_acc[[f]] <- pool_acc[[f]] + accs[[rg]][[f]]
}

metrics <- list(
  Pooled = compute_metrics(pool_acc),
  R1 = compute_metrics(accs$R1),
  R2 = compute_metrics(accs$R2),
  R3 = compute_metrics(accs$R3),
  R4 = compute_metrics(accs$R4)
)

# Build structured cases across 7 families
cases <- list()
add_case <- function(id, family, passed, detail) {
  cases[[length(cases) + 1L]] <<- list(id = id, family = family, pass = isTRUE(passed), detail = detail)
}

# Family 1: integrity_and_anti_bypass
sha_ok <- identical(engine_sha_actual, engine_sha_expected)
add_case("engine_sha256_immutable", "integrity_and_anti_bypass", sha_ok,
         sprintf("actual=%s expected=%s", engine_sha_actual, engine_sha_expected))
worker_ok <- isTRUE(w_status$ok) && worker_rc == 0L && (w_status$n_completed == total_systems)
add_case("worker_clean_completion", "integrity_and_anti_bypass", worker_ok,
         sprintf("rc=%d ok=%s completed=%d/%d err=%s", worker_rc, w_status$ok, w_status$n_completed, total_systems, w_status$error))
elig_ok <- worker_ok && (elig_recomp_pass == total_systems) && (elig_recomp_fail == 0L) && (scored_inv_fail == 0L)
add_case("independent_eligibility_and_invariants", "integrity_and_anti_bypass", elig_ok,
         sprintf("elig_pass=%d/%d elig_fail=%d scored_inv_fail=%d first_err=%s",
                 elig_recomp_pass, total_systems, elig_recomp_fail, scored_inv_fail, scored_first_err))

# Family 2: boundary_and_invariants
bnd_ok <- worker_ok && (boundary_pass == 12L) && (boundary_fail == 0L)
add_case("boundary_12_systems_invariants", "boundary_and_invariants", bnd_ok,
         sprintf("pass=%d/12 fail=%d first_err=%s", boundary_pass, boundary_fail, boundary_first_err))

# Families 3-6: Regimes R1-R4 (5 metrics each)
rg_fams <- c(R1 = "regime_R1_hetero_gain", R2 = "regime_R2_upstream_confound",
             R3 = "regime_R3_delayed_feedback", R4 = "regime_R4_highdim_scale")
m_names <- c("anc", "ind", "dir", "xlag", "prop")
for (rg in c("R1", "R2", "R3", "R4")) {
  fam <- rg_fams[[rg]]
  mv <- metrics[[rg]]
  cv <- ceilings[[rg]]
  complete_rg <- worker_ok && (accs[[rg]]$n == 1000L) && (scored_inv_fail == 0L)
  for (mn in m_names) {
    ok <- complete_rg && is.finite(mv[[mn]]) && (mv[[mn]] <= cv[[mn]])
    hr <- if (is.finite(mv[[mn]])) 100 * (1 - mv[[mn]] / cv[[mn]]) else -Inf
    add_case(sprintf("%s_%s", rg, mn), fam, ok,
             sprintf("value=%.6f ceiling=%.6f headroom=%.2f%% n=%d", mv[[mn]], cv[[mn]], hr, accs[[rg]]$n))
  }
}

# Family 7: pooled_sla_and_determinism_resources
complete_pool <- worker_ok && (pool_acc$n == 4000L) && (scored_inv_fail == 0L)
mv_p <- metrics[["Pooled"]]; cv_p <- ceilings[["Pooled"]]
for (mn in m_names) {
  ok <- complete_pool && is.finite(mv_p[[mn]]) && (mv_p[[mn]] <= cv_p[[mn]])
  hr <- if (is.finite(mv_p[[mn]])) 100 * (1 - mv_p[[mn]] / cv_p[[mn]]) else -Inf
  add_case(sprintf("Pooled_%s", mn), "pooled_sla_and_determinism_resources", ok,
           sprintf("value=%.6f ceiling=%.6f headroom=%.2f%% n=%d", mv_p[[mn]], cv_p[[mn]], hr, pool_acc$n))
}
rep_ok <- worker_ok && isTRUE(replay_dat$ok) && (replay_match == 16L) && (replay_mismatch == 0L)
add_case("reversed_order_replay_determinism", "pooled_sla_and_determinism_resources", rep_ok,
         sprintf("match=%d/16 mismatch=%d first_err=%s", replay_match, replay_mismatch, replay_first_err))
time_ok <- is.finite(worker_wall_sec) && (worker_wall_sec <= 480.0)
add_case("worker_wall_time_budget", "pooled_sla_and_determinism_resources", time_ok,
         sprintf("wall_sec=%.3f limit=480.0", worker_wall_sec))
rss_mib <- worker_rss_kib / 1024.0
rss_ok <- is.finite(rss_mib) && (rss_mib <= 3072.0)
add_case("worker_peak_rss_budget", "pooled_sla_and_determinism_resources", rss_ok,
         sprintf("peak_rss_mib=%.2f limit=3072.0", rss_mib))

# Aggregate counts & family summaries
n_total <- length(cases)
n_pass <- sum(vapply(cases, function(x) x$pass, logical(1)))
n_fail <- n_total - n_pass
reward <- if (n_fail == 0L && n_total > 0L) 1.0 else 0.0

fams <- unique(vapply(cases, function(x) x$family, character(1)))
fam_summary <- setNames(lapply(fams, function(fm) {
  sub <- Filter(function(x) x$family == fm, cases)
  p_cnt <- sum(vapply(sub, function(x) x$pass, logical(1)))
  list(total = length(sub), pass = p_cnt, fail = length(sub) - p_cnt, status = if (p_cnt == length(sub)) "pass" else "fail")
}), fams)

# Zero-dependency strict JSON serializer
json_escape <- function(s) {
  s <- gsub("\\\\", "\\\\\\\\", as.character(s))
  s <- gsub("\"", "\\\\\"", s)
  s <- gsub("\n", "\\\\n", s)
  s <- gsub("\r", "\\\\r", s)
  s <- gsub("\t", "\\\\t", s)
  paste0("\"", s, "\"")
}
to_json <- function(x) {
  if (is.null(x)) return("null")
  if (is.logical(x) && length(x) == 1L) return(if (is.na(x)) "null" else if (x) "true" else "false")
  if (is.numeric(x) && length(x) == 1L) {
    if (!is.finite(x)) return("null")
    return(formatC(x, digits = 10, format = "fg"))
  }
  if (is.character(x) && length(x) == 1L) return(json_escape(x))
  if (is.list(x)) {
    nms <- names(x)
    if (!is.null(nms)) {
      parts <- vapply(seq_along(x), function(i) paste0(json_escape(nms[i]), ": ", to_json(x[[i]])), character(1))
      return(paste0("{", paste(parts, collapse = ", "), "}"))
    } else {
      parts <- vapply(x, to_json, character(1))
      return(paste0("[", paste(parts, collapse = ", "), "]"))
    }
  }
  if (is.numeric(x) && !is.null(names(x))) {
    parts <- vapply(seq_along(x), function(i) paste0(json_escape(names(x)[i]), ": ", to_json(x[[i]])), character(1))
    return(paste0("{", paste(parts, collapse = ", "), "}"))
  }
  json_escape(paste(x, collapse = ","))
}

res_obj <- list(
  reward = reward,
  counts = list(total = n_total, pass = n_pass, fail = n_fail),
  families = fam_summary,
  resources = list(worker_wall_sec = worker_wall_sec, worker_peak_rss_mib = rss_mib, worker_rc = worker_rc),
  metrics = lapply(metrics, function(v) as.list(v)),
  ceilings = lapply(ceilings, function(v) as.list(v)),
  cases = cases
)

dir.create("/logs/verifier", recursive = TRUE, showWarnings = FALSE)
writeLines(to_json(res_obj), "/logs/verifier/results.json")
writeLines(sprintf("%.1f", reward), "/logs/verifier/reward.txt")

cat(sprintf("VERIFIER SUMMARY: reward=%.1f pass=%d/%d fail=%d wall=%.2fs rss=%.1fMiB\n",
            reward, n_pass, n_total, n_fail, worker_wall_sec, rss_mib))
for (g in c("Pooled", "R1", "R2", "R3", "R4")) {
  mv <- metrics[[g]]; cv <- ceilings[[g]]
  cat(sprintf("  %-6s: anc=%.4f/%.4f ind=%.4f/%.4f dir=%.4f/%.4f xlag=%.4f/%.4f prop=%.4f/%.4f\n",
              g, mv[1], cv[1], mv[2], cv[2], mv[3], cv[3], mv[4], cv[4], mv[5], cv[5]))
}
