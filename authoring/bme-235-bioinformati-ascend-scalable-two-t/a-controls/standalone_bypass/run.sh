#!/bin/bash
cp /controls/standalone_bypass/network.R /workspace/network.R
Rscript --vanilla -e 'source("smoke.R"); saveRDS(list(panels),"/tmp/example.rds")'
Rscript --vanilla network.R /tmp/example.rds /tmp/est.rds
Rscript --vanilla -e 'stopifnot(is.matrix(readRDS("/tmp/est.rds")[[1]]))'
