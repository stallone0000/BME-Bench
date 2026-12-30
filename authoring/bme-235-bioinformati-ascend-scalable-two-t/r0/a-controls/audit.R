source("engine.R")
source("/tests/panels.R")
source("/tests/score.R")
u <- new.env()
sys.source("/reference.R",u)
stopifnot(identical(body(u$topo_order),body(topo_order)),
          identical(body(u$ci_pval),body(ci_pval)),
          identical(body(u$true_ancestral),body(true_ancestral)))
set.seed(3456)
err <- 0
gated <- 0
removed <- 0
ncompare <- 0
for(k in 1:12) {
  s <- simulate(k)
  xl <- rownames(s$B)
  C <- cov2cor(crossprod(do.call(rbind,lapply(s$panels,function(y)scale(y,scale=FALSE)))))
  zl <- setdiff(colnames(C),xl)
  n <- sum(vapply(s$panels,nrow,integer(1)))-length(s$panels)+1
  v <- xl[1]
  for(i in 0:6) {
    rest <- zl[-seq_len(i)]
    if(i==0) rest <- zl
    mb <- zl[seq_len(i)]
    p <- vapply(rest,function(z) u$ci_pval(v,z,mb,C,n),numeric(1))
    err <- max(err,abs(p-screen(v,rest,mb,C,n)))
    ncompare <- ncompare+length(p)
  }
  stopifnot(identical(iamb(v,zl,C,n,.025,6),u$iamb(v,zl,C,n,.025,6)))
  obs <- function(panels,seed,ord,pa,allowed){
    gated <<- gated+sum(allowed)
    removed <<- removed+sum(vapply(pa,function(a) sum(a %in% xl),numeric(1)))-sum(allowed)
    allowed*0
  }
  infer(s$panels,function(panels,seed) rev(xl),obs)
  # Recompute signed responses as a finite path sum.
  D <- s$B; tot <- D
  for(i in 2:length(xl)) {D <- D%*%s$B; tot <- tot+D}
  stopifnot(all((tot!=0)==reach(s$B)),max(abs(tot+diag(length(xl))-solve(diag(length(xl))-s$B)))<1e-12)
  wrong <- try(infer(s$panels,function(panels,seed) xl,function(...) structure(diag(length(xl)),dimnames=list(xl,xl))),silent=TRUE)
  stopifnot(inherits(wrong,"try-error"))
}
stopifnot(err<1e-11,gated>0,removed>0)
print(c(comparisons=ncompare,maxerr=err,pass=gated,guard_rejected=removed))
