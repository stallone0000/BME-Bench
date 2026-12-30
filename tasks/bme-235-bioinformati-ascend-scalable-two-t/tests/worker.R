# Isolated candidate worker: sources order.R and effects.R once in .GlobalEnv,
# runs fixed engine_ref.R in a separate locked environment with stats as parent.
args <- commandArgs(trailingOnly = TRUE)
in_dir <- args[1]
out_dir <- args[2]
n_chunks <- as.integer(args[3])
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

status <- list(ok = FALSE, error = "", n_completed = 0L)

run_worker <- function() {
  setwd("/workspace")
  if (!file.exists("/workspace/order.R")) stop("Missing /workspace/order.R")
  if (!file.exists("/workspace/effects.R")) stop("Missing /workspace/effects.R")

  # Source candidate files once in .GlobalEnv per CONTRACT.md
  sys.source("/workspace/order.R", envir = .GlobalEnv)
  sys.source("/workspace/effects.R", envir = .GlobalEnv)

  if (!exists("arrange", envir = .GlobalEnv, mode = "function")) {
    stop("Function 'arrange' not defined after sourcing /workspace/order.R")
  }
  if (!exists("estimate", envir = .GlobalEnv, mode = "function")) {
    stop("Function 'estimate' not defined after sourcing /workspace/effects.R")
  }
  cand_arrange <- get("arrange", envir = .GlobalEnv, mode = "function")
  cand_estimate <- get("estimate", envir = .GlobalEnv, mode = "function")

  # Fixed engine in a separate locked environment with stats namespace as parent
  eng_env <- new.env(parent = asNamespace("stats"))
  sys.source("/tests/engine_ref.R", envir = eng_env)
  lockEnvironment(eng_env, bindings = TRUE)

  n_done <- 0L
  for (ch in seq_len(n_chunks)) {
    dat <- readRDS(file.path(in_dir, sprintf("chunk_%d.rds", ch)))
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
      if (res_call$ok) n_done <- n_done + 1L
    }
    saveRDS(list(sys_ids = ids, ords = ords, Ps = Ps, Qs = Qs, errs = errs),
            file = file.path(out_dir, sprintf("pred_%d.rds", ch)),
            compress = FALSE)
    rm(dat, plist, ords, Ps, Qs, errs)
    gc(FALSE)
  }
  status$ok <<- TRUE
  status$n_completed <<- n_done
}

tryCatch(run_worker(), error = function(e) {
  status$ok <<- FALSE
  status$error <<- conditionMessage(e)
})

saveRDS(status, file = file.path(out_dir, "worker_status.rds"), compress = FALSE)
