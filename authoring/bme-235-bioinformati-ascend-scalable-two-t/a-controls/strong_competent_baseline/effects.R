estimate <- function(panels,seed,ord,pa,allowed) {
  z <- Map(function(a,b) grep("^z",union(a,b),value=TRUE),seed,pa)
  model <- fit(panels,z,allowed)
  mat <- function(v) matrix(v,length(ord),dimnames=dimnames(allowed))
  P <- mat(model$beta)
  attr(P,"lag") <- mat(model$lag)
  P
}
