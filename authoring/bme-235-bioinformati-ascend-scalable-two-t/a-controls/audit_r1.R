source("engine.R")
source("/tests/gen_suite.R")
library(parallel)
ref <- new.env()
sys.source("/reference.R",ref)
for(n in c("topo_order","ci_pval","true_ancestral"))
  stopifnot(identical(body(ref[[n]]),body(get(n))))
# Load just the grader functions and avoid its file I/O.
for(expr in parse("/tests/grade_suite.R")){
  if(is.call(expr) && identical(expr[[1]],as.name("<-")) &&
     is.call(expr[[3]]) && identical(expr[[3]][[1]],as.name("function"))) eval(expr)
}
set.seed(64287)
ncheck <- passed <- rejected <- 0L
maxci <- maxpath <- 0
for(r in rep(REGIME_IDS,8)){
  s <- generate_regime_system(r)
  d <- nrow(s$B)
  xl <- paste0("x",1:d)
  K <- length(s$panels)
  Y <- do.call(rbind,lapply(s$panels,function(y) qr.resid(qr(cbind(1,attr(y,"prior"))),y)))
  C <- cov2cor(crossprod(Y))
  n <- nrow(Y)-(d+1)*K+1
  z <- setdiff(colnames(C),xl)
  for(i in 0:6) {
    mb <- head(z,i)
    rest <- setdiff(z,mb)
    target <- xl[i+1]
    p <- vapply(rest,function(a)ref$ci_pval(target,a,mb,C,n),numeric(1))
    maxci <- max(maxci,abs(p-screen(target,rest,mb,C,n)))
    ncheck <- ncheck+length(rest)
    stopifnot(identical(iamb(target,z,C,n,.025,6),ref$iamb(target,z,C,n,.025,6)))
  }
  observe <- function(panels,seed,ord,pa,allowed){
    stopifnot(identical(allowed,recompute_allowed(panels,ord)))
    passed <<- passed+sum(allowed)
    rejected <<- rejected+sum(vapply(pa,function(a) sum(a %in% xl),numeric(1)))-sum(allowed)
    allowed*0
  }
  invisible(infer(s$panels,function(panels,seed) rev(xl),observe))
  invalid <- function(panels,seed,ord,pa,allowed) {
    P <- allowed*0
    Q <- P
    Q[2:3,1] <- 1
    attr(P,"lag") <- Q
    P
  }
  stopifnot(inherits(try(infer(s$panels,function(...) xl,invalid),silent=TRUE),"try-error"))
  # Check the 3 horizons by solving each target in topological order.
  state <- replicate(K,diag(d),simplify=FALSE)
  ans <- trajectory(s$B,s$L,s$panels)
  for(h in 1:5) {
    for(k in 1:K){
      gain <- attr(s$panels[[(k+h-2)%%K+1]],"gain")
      X <- state[[k]]%*%s$L
      for(j in topo_order(s$B)){
        ii <- which(s$B[,j]!=0)
        if(length(ii)) X[,j] <- X[,j]+X[,ii,drop=FALSE]%*%s$B[ii,j]
        X[,j] <- X[,j]*gain[j]
      }
      state[[k]] <- X
    }
    if(h%%2) maxpath <- max(maxpath,abs(unlist(state)-ans[[(h+1)/2]]))
  }
}
stopifnot(maxci<1e-10,maxpath<1e-11,passed>0,rejected>0)
print(c(ncheck=ncheck,maxci=maxci,passed=passed,rejected=rejected,maxpath=maxpath),digits=12)
