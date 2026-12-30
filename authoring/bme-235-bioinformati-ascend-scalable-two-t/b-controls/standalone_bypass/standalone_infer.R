# Control 2: standalone-bypass
# Compilable/runnable standalone script ignoring engine.R's arrange/estimate pipeline.
run_standalone <- function(panels) {
  Y <- do.call(rbind, lapply(panels, function(y) scale(y, scale = FALSE)))
  xlabs <- grep("^x", colnames(Y), value = TRUE)
  d <- length(xlabs)
  matrix(0, d, d, dimnames = list(xlabs, xlabs))
}
