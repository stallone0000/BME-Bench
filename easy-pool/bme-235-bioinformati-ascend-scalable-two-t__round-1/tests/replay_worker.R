# Fresh second worker for reversed-order determinism & call-order independence replay
args <- commandArgs(trailingOnly = TRUE)
in_file <- args[1]
out_file <- args[2]

status <- list(ok = FALSE, error = "")

run_replay <- function() {
  setwd("/workspace")
  sys.source("/workspace/order.R", envir = .GlobalEnv)
  sys.source("/workspace/effects.R", envir = .GlobalEnv)
  cand_arrange <- get("arrange", envir = .GlobalEnv, mode = "function")
  cand_estimate <- get("estimate", envir = .GlobalEnv, mode = "function")

  eng_env <- new.env(parent = asNamespace("stats"))
  sys.source("/tests/engine_ref.R", envir = eng_env)
  lockEnvironment(eng_env, bindings = TRUE)

  dat <- readRDS(in_file)
  ids <- dat$sys_ids
  plist <- dat$panels_list
  n_sub <- length(ids)
  ords <- vector("list", n_sub)
  Ps <- vector("list", n_sub)
  Qs <- vector("list", n_sub)
  errs <- character(n_sub)

  for (i in seq_len(n_sub)) {
    cap_ord <- NULL
    arr_wrap <- function(panels, seed) {
      res <- cand_arrange(panels, seed)
      cap_ord <<- res
      res
    }
    res_call <- tryCatch({
      P <- eng_env$infer(plist[[i]], arr_wrap, cand_estimate)
      Q <- attr(P, "lag", exact = TRUE)
      attr(P, "lag") <- NULL
      list(ok = TRUE, P = P, Q = Q, ord = cap_ord, err = "")
    }, error = function(e) {
      list(ok = FALSE, P = NULL, Q = NULL, ord = cap_ord, err = conditionMessage(e))
    })
    if (!is.null(res_call$ord)) ords[[i]] <- res_call$ord
    if (!is.null(res_call$P)) Ps[[i]] <- res_call$P
    if (!is.null(res_call$Q)) Qs[[i]] <- res_call$Q
    errs[i] <- res_call$err
  }
  saveRDS(list(ok = TRUE, error = "", sys_ids = ids, ords = ords, Ps = Ps, Qs = Qs, errs = errs),
          file = out_file, compress = FALSE)
  status$ok <<- TRUE
}

tryCatch(run_replay(), error = function(e) {
  saveRDS(list(ok = FALSE, error = conditionMessage(e), sys_ids = integer(0)),
          file = out_file, compress = FALSE)
})
