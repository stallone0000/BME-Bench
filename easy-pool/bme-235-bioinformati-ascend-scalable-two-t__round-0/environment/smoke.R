source("engine.R")
source("order.R")
source("effects.R")
set.seed(74)
panels <- lapply(c(46,48,41),function(n){
  y <- matrix(rnorm(n*10),n)
  colnames(y) <- c(paste0("z",1:6),paste0("x",1:4))
  y
})
print(infer(panels,arrange,estimate))
