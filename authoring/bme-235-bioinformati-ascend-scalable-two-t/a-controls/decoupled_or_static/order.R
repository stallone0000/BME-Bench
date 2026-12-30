# Prominence of the measured upstream signal.
combine <- function(panels) do.call(rbind,lapply(panels,function(y) scale(y,scale=FALSE)))
arrange <- function(panels,seed) {
  Y <- combine(panels)
  x <- names(seed)
  rss <- colSums(qr.resid(qr(Y[,grep("^z",colnames(Y))]),Y[,x])^2)
  x[order(rss/colSums(Y[,x]^2))]
}
