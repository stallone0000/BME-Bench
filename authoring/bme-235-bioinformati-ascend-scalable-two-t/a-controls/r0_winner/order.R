# GPL-3. Modified 2026-12-30. Extend the first sweep with cohort data.
network_native <- local({
  source_file <- normalizePath("network.cpp", mustWork = TRUE)
  build_dir <- tempfile("network-build-")
  dir.create(build_dir)
  if (!file.copy(source_file, build_dir)) {
    stop("Could not copy network.cpp to the temporary build directory")
  }
  old_dir <- setwd(build_dir)
  on.exit(setwd(old_dir))
  status <- system2(file.path(R.home("bin"), "R"),
                    c("CMD", "SHLIB", "network.cpp"),
                    stdout = TRUE, stderr = TRUE)
  if (!is.null(attr(status, "status"))) {
    stop(paste(c("Could not compile network.cpp", status), collapse = "\n"))
  }
  dll <- dyn.load(file.path(build_dir, paste0("network", .Platform$dynlib.ext)))
  getNativeSymbolInfo("network_search", dll)
})

network_fit <- function(panels, d, eligible = NULL) {
  cross <- lapply(panels, function(panel) crossprod(scale(panel, scale = FALSE)))
  df <- vapply(panels, nrow, integer(1)) - 1L
  .Call(network_native, unlist(cross, use.names = FALSE), df,
        ncol(panels[[1L]]) - d, d, eligible)
}

arrange <- function(panels, seed) {
  names(seed)[network_fit(panels, length(seed))]
}
