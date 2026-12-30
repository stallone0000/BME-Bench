# Isolated fresh worker process.
# Runs from /workspace, loads engine.R into a separate locked environment,
# sources order.R then effects.R once in .GlobalEnv, and runs engine.R::infer.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2L) stop("Usage: worker.R <inputs.rds> <outputs.rds>")
in_path <- args[1L]
out_path <- args[2L]

# Load engine.R in a separate locked environment with stats namespace parent
# so candidate bindings in .GlobalEnv cannot shadow engine helpers.
eng_env <- new.env(parent = asNamespace("stats"))
sys.source("/workspace/engine.R", envir = eng_env)
lockEnvironment(eng_env, bindings = TRUE)

# Source candidate stages once in .GlobalEnv as required by CONTRACT.md
source("/workspace/order.R", local = .GlobalEnv)
source("/workspace/effects.R", local = .GlobalEnv)

if (!exists("arrange", envir = .GlobalEnv, inherits = FALSE) ||
    !is.function(get("arrange", envir = .GlobalEnv, inherits = FALSE))) {
  stop("arrange function not defined in /workspace/order.R")
}
if (!exists("estimate", envir = .GlobalEnv, inherits = FALSE) ||
    !is.function(get("estimate", envir = .GlobalEnv, inherits = FALSE))) {
  stop("estimate function not defined in /workspace/effects.R")
}

cand_arrange <- get("arrange", envir = .GlobalEnv, inherits = FALSE)
cand_estimate <- get("estimate", envir = .GlobalEnv, inherits = FALSE)
infer_fn <- get("infer", envir = eng_env, inherits = FALSE)

inputs <- readRDS(in_path)
n_sys <- length(inputs)
results <- vector("list", n_sys)

for (idx in seq_len(n_sys)) {
  panels <- inputs[[idx]]
  rec_ord <- NULL
  est_called <- FALSE

  arrange_wrap <- function(p_arg, s_arg) {
    o <- cand_arrange(p_arg, s_arg)
    rec_ord <<- o
    o
  }
  estimate_wrap <- function(p_arg, s_arg, o_arg, pa_arg, al_arg) {
    est_called <<- TRUE
    cand_estimate(p_arg, s_arg, o_arg, pa_arg, al_arg)
  }

  err_msg <- NULL
  P_mat <- tryCatch(
    infer_fn(panels, arrange_wrap, estimate_wrap),
    error = function(e) {
      err_msg <<- conditionMessage(e)
      NULL
    }
  )

  results[[idx]] <- list(
    ord = rec_ord,
    P = P_mat,
    estimate_called = est_called,
    error = err_msg
  )
}

saveRDS(results, file = out_path, compress = FALSE)
