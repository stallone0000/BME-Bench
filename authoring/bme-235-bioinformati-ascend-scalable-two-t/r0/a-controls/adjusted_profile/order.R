dyn.load("search.so")
fit <- function(panels,pool,allowed=NULL) {
  x <- names(pool)
  d <- length(x)
  labs <- c(x,setdiff(colnames(panels[[1]]),x))
  G <- lapply(panels,function(y) crossprod(scale(y[,labs],scale=FALSE)))
  candidates <- vapply(pool,function(z) labs %in% z,logical(length(labs)))
  .C("network",as.integer(c(d,length(labs),length(G),!is.null(allowed),0L)),
     as.double(unlist(G)),as.double(vapply(panels,nrow,integer(1))-1),
     as.integer(candidates),if(is.null(allowed)) integer(d*d) else as.integer(allowed),
     order=integer(d),beta=double(d*d))
}
# Eliminate unrestricted background coefficients jointly before order search.
arrange <- function(panels,seed) {
  x <- names(seed)
  Y <- do.call(rbind,lapply(panels,function(y) scale(y,scale=FALSE)))
  Z <- Y[,setdiff(colnames(Y),x)]
  Y[,x] <- qr.resid(qr(Z),Y[,x])
  groups <- rep(seq_along(panels),vapply(panels,nrow,integer(1)))
  ys <- lapply(seq_along(panels),function(i) Y[groups==i,,drop=FALSE])
  x[fit(ys,lapply(seed,function(z) character(0)))$order]
}
