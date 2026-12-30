dyn.load("search.so")

fit <- function(panels,pool,allowed=NULL) {
  x <- names(pool)
  d <- length(x)
  labs <- c(x,setdiff(colnames(panels[[1]]),x))
  G <- lapply(panels,function(y) {
    Y <- cbind(y[,labs],attr(y,"prior"))
    crossprod(scale(Y,scale=FALSE))
  })
  gains <- lapply(panels,attr,"gain")
  candidates <- vapply(pool,function(z) labs %in% z,logical(length(labs)))
  .C("network",as.integer(c(d,length(labs),length(G),!is.null(allowed))),
     as.double(unlist(G)),as.double(vapply(panels,nrow,integer(1))-1),
     as.double(unlist(gains)),as.integer(candidates),
     if(is.null(allowed)) integer(d*d) else as.integer(allowed),
     order=integer(d),beta=double(d*d),lag=double(d*d))
}
arrange <- function(panels,seed) names(seed)[fit(panels,seed)$order]
