# Generate input-only RDS for isolated worker execution.
# Ground-truth B matrices and regime labels are NEVER written to disk.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1L) stop("Usage: make_inputs.R <inputs.rds>")
out_path <- args[1L]

source("/tests/gen_suite.R")
suite <- generate_full_suite()
inputs_only <- lapply(suite, function(item) item$panels)
saveRDS(inputs_only, file = out_path, compress = FALSE)
cat(sprintf("Generated %d systems (%d boundary + %d graded)\n",
            length(inputs_only),
            sum(vapply(suite, function(x) x$kind == "boundary", logical(1))),
            sum(vapply(suite, function(x) x$kind == "graded", logical(1)))))
