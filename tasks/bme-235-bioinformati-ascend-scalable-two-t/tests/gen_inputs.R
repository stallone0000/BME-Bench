# Pre-worker input generator: writes ONLY panels (zero ground truth!) into chunked RDS files
args <- commandArgs(trailingOnly = TRUE)
out_dir <- args[1]
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

source("/tests/generator.R")

manifest <- build_manifest(n_per_regime = 1000L, n_chunks = 8L)
n_chunks <- max(manifest$chunk)

# Pick 16 deterministic systems for reversed-order determinism replay (4 boundary + 3 per regime)
replay_ids <- c(
  manifest$sys_id[manifest$regime == "B"][1:4],
  manifest$sys_id[manifest$regime == "R1"][1:3],
  manifest$sys_id[manifest$regime == "R2"][1:3],
  manifest$sys_id[manifest$regime == "R3"][1:3],
  manifest$sys_id[manifest$regime == "R4"][1:3]
)
replay_ids <- rev(replay_ids)
replay_panels <- vector("list", length(replay_ids))
names(replay_panels) <- as.character(replay_ids)

for (ch in seq_len(n_chunks)) {
  sub <- manifest[manifest$chunk == ch, , drop = FALSE]
  n_sub <- nrow(sub)
  chunk_panels <- vector("list", n_sub)
  chunk_ids <- sub$sys_id
  for (i in seq_len(n_sub)) {
    row <- sub[i, ]
    sys <- if (row$kind == "boundary") {
      gen_boundary_system(row$local_idx, return_panels = TRUE)
    } else {
      gen_scored_system(row$regime, row$local_idx, return_panels = TRUE)
    }
    chunk_panels[[i]] <- sys$panels
    rpos <- match(row$sys_id, replay_ids)
    if (!is.na(rpos)) replay_panels[[rpos]] <- sys$panels
  }
  saveRDS(list(sys_ids = chunk_ids, panels_list = chunk_panels),
          file = file.path(out_dir, sprintf("chunk_%d.rds", ch)),
          compress = FALSE)
}

saveRDS(list(sys_ids = replay_ids, panels_list = replay_panels),
        file = file.path(out_dir, "replay.rds"),
        compress = FALSE)
cat(sprintf("Generated %d systems across %d chunks + %d replay cases.\n",
            nrow(manifest), n_chunks, length(replay_ids)))
