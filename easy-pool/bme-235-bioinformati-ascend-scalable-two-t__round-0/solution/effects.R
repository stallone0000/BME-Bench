estimate <- function(panels,seed,ord,pa,allowed) {
  z <- Map(function(a,b) grep("^z",union(a,b),value=TRUE),seed,pa)
  b <- fit(panels,z,allowed)$beta
  matrix(b,length(ord),dimnames=dimnames(allowed))
}
