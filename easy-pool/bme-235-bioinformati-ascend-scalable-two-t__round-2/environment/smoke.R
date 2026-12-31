source("engine.R")
source("order.R")
source("effects.R")
set.seed(74)
panels <- lapply(c(46,48,41),function(n){
  y <- matrix(rnorm(n*10),n)
  colnames(y) <- c(paste0("z",1:6),paste0("x",1:4))
  attr(y,"prior") <- matrix(rnorm(n*4),n,dimnames=list(NULL,colnames(y)[7:10]))
  attr(y,"gain") <- setNames(rep(1,4),colnames(y)[7:10])
  y
})
print(infer(panels,arrange,estimate))
