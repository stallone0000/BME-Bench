estimate <- function(panels,seed,ord,pa,allowed) {
  Y <- combine(panels)
  x <- names(seed)
  W <- qr.resid(qr(Y[,grep("^z",colnames(Y))]),Y[,x])
  B <- allowed*0
  for(j in seq_along(x)){
    p <- which(allowed[,j])
    if(!length(p)) next
    r <- cor(W[,p,drop=FALSE],W[,j])[,1]
    p <- head(p[order(abs(r),decreasing=TRUE)],3)
    b <- qr.solve(W[,p,drop=FALSE],W[,j])
    keep <- abs(b)*sqrt(colSums(W[,p,drop=FALSE]^2)/sum(W[,j]^2)) > 2/sqrt(nrow(Y))
    B[p,j] <- pmax(-3,pmin(3,b*keep))
  }
  B
}
