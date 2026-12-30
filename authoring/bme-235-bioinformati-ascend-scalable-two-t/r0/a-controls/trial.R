source("engine.R")
source("order.R")
source("effects.R")
source("/tests/score.R")
source("/tests/panels.R")
args <- as.integer(commandArgs(TRUE))
set.seed(args[1])
all <- NULL
for (k in seq_len(nrow(grid))) {
 w <- t(replicate(args[2],{
  x <- simulate(k)
  P <- infer(x$panels,arrange,estimate)
  loss(P,x$B)
 }))
 print(rates(w))
 all <- rbind(all,w)
}
print(rates(all))
print(proc.time())
