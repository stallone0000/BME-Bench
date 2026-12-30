# Numerical cross-check of the specialized optimizer with dense R QR fits.
source("order.R")
source("effects.R")
subs <- function(v,k) {
  out <- list(character())
  for (i in seq_len(min(k,length(v)))) out <- c(out,combn(v,i,simplify=FALSE))
  out
}
perms <- function(v) {
  if(length(v)==1) return(list(v))
  do.call(c,lapply(v,function(z) lapply(perms(setdiff(v,z)),function(o) c(z,o))))
}
set.seed(213)
maxerr <- 0
for (i in 1:6) {
  x <- paste0("x",1:4)
  z <- paste0("z",1:3)
  seed <- setNames(rep(list(z),length(x)),x)
  W <- diag(7)
  W[upper.tri(W)] <- rnorm(21,sd=.4)
  panels <- lapply(1:3,function(g) {
    Y <- sweep(matrix(rnorm(280),40,7),2,exp(runif(7,-.7,.7)),"*")%*%W
    colnames(Y) <- c(z,x)
    Y
  })
  a <- arrange(panels,seed)
  ok <- outer(match(x,a),match(x,a),"<")
  dimnames(ok) <- list(x,x)
  B <- estimate(panels,seed,a,seed,ok)
  D <- do.call(rbind,lapply(panels,function(y)scale(y,scale=FALSE)))
  N <- 117
  g <- rep(1:3,each=40)
  models <- setNames(lapply(x,function(j) {
    lapply(subs(setdiff(x,j),3),function(P){
      fit_one <- function(Z){
        S <- c(P,Z)
        w <- rep(1,120)
        cost <- numeric(9)
        for(t in seq_len(9)){
          r <- D[,j]
          beta <- numeric()
          if(length(S)){
            beta <- lm.wfit(D[,S,drop=FALSE],r,w)$coefficients
            r <- r-D[,S,drop=FALSE]%*%beta
          }
          ss <- as.numeric(rowsum(as.matrix(r*r),g))
          cost[t] <- if(t==1) N*log(sum(ss)/N) else sum(39*log(ss/39))
          w <- 39/ss[g]
        }
        cost <- cost+length(S)*log(N)+length(Z)*1.5
        list(P=P,pooled=cost[1],profile=cost[5],beta=beta[P])
      }
      options <- lapply(subs(z,2),fit_one)
      options[[which.min(sapply(options,`[[`,"pooled"))]]
    })
  }),x)
  evalord <- function(ord) {
    score <- 0; est <- B*0; prev <- character()
    for(j in ord){
      opts <- Filter(function(m) all(m$P %in% prev),models[[j]])
      best <- opts[[which.min(sapply(opts,`[[`,"profile"))]]
      score <- score+best$profile
      est[best$P,j] <- pmax(-3,pmin(3,best$beta))
      prev <- c(prev,j)
    }
    list(s=score,B=est)
  }
  ref <- evalord(a)
  gap <- ref$s-min(vapply(perms(x),function(o) evalord(o)$s,numeric(1)))
  maxerr <- max(maxerr,abs(B-ref$B))
  stopifnot(gap<1e-9,maxerr<1e-10)
}
print(c(exhaustive_orders=6*24,coefficient_maxerr=maxerr))
