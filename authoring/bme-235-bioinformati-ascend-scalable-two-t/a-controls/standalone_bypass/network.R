# A separate batch network estimator that reads cohort matrices from RDS.
network <- function(panels) {
  Y <- do.call(rbind,lapply(panels,function(a) scale(a,scale=FALSE)))
  x <- grep("^x",colnames(Y))
  W <- qr.resid(qr(Y[,-x]),Y[,x])
  d <- length(x)
  ord <- order(colSums(W^2)/colSums(Y[,x]^2))
  B <- crossprod(W)*0
  for(i in 2:d) {
    j <- ord[i]
    parents <- ord[seq_len(i-1)]
    mdl <- lm(W[,j]~W[,parents,drop=FALSE]-1)
    z <- coef(summary(mdl))
    take <- head(order(z[,4]),3)
    take <- take[z[take,4]<.01]
    B[parents[take],j] <- pmax(-3,pmin(3,z[take,1]))
  }
  B
}
args <- commandArgs(TRUE)
saveRDS(lapply(readRDS(args[1]),network),args[2])
