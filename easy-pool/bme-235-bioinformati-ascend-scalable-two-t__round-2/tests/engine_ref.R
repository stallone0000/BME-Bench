# GPL-3. Modified 2026-12-30 for paired assays and delayed effects.
topo_order <- function(A) {
  A <- (A != 0) * 1; A[is.na(A)] <- 0
  k <- nrow(A); if (k == 0) return(integer(0))
  indeg <- colSums(A); ord <- integer(0)
  zeros <- which(indeg == 0)
  while (length(zeros)) {
    v <- zeros[1]; zeros <- zeros[-1]; ord <- c(ord, v)
    nb <- which(A[v, ] != 0)
    for (u in nb) { indeg[u] <- indeg[u] - 1; if (indeg[u] == 0) zeros <- c(zeros, u) }
    A[v, nb] <- 0
  }
  if (length(ord) != k) NULL else ord
}

is_dag_custom <- function(A) !is.null(topo_order(A))
ci_pval <- function(x, y, S, C, n) {
  S  <- S[S != x & S != y]
  df <- n - length(S) - 3
  if (df < 1) return(NA_real_)
  m <- C[c(x, y, S), c(x, y, S), drop = FALSE]
  P <- tryCatch(solve(m),
                error = function(e) tryCatch(solve(m + diag(1e-8, nrow(m))),
                                             error = function(e2) NULL))
  if (is.null(P)) return(NA_real_)
  den <- sqrt(P[1, 1] * P[2, 2])
  if (!is.finite(den) || den <= 0) return(NA_real_)
  rho <- max(min(-P[1, 2] / den, 1 - 1e-10), -1 + 1e-10)
  2 * pnorm(-abs(sqrt(df) * atanh(rho)))
}
iamb <- function(target, pool, C, n, alpha, max_cond, ci = ci_pval) {
  pool <- setdiff(pool, target)
  mb <- character(0)
  repeat {                                        # grow: add the strongest associate
    rest <- setdiff(pool, mb)
    if (!length(rest) || length(mb) >= max_cond) break
    pv <- screen(target, rest, mb, C, n)
    pv[is.na(pv)] <- 1
    k <- which.min(pv)
    if (pv[k] <= alpha) mb <- c(mb, rest[k]) else break
  }
  changed <- TRUE                                 # shrink: drop now-redundant members
  while (changed && length(mb)) {
    changed <- FALSE
    for (w in mb) {
      p <- ci(target, w, setdiff(mb, w), C, n)
      if (!is.na(p) && p > alpha) { mb <- setdiff(mb, w); changed <- TRUE; break }
    }
  }
  mb
}
true_ancestral <- function(adj_xx) {
  d <- nrow(adj_xx); A <- t(adj_xx); diag(A) <- 0; A[is.na(A)] <- 0  # A[parent, child] = 1
  reach <- (A > 0) * 1; P <- A
  for (k in seq_len(d - 1)) { P <- ((P %*% A) > 0) * 1; reach <- ((reach + P) > 0) * 1 }
  dimnames(reach) <- dimnames(adj_xx); diag(reach) <- NA
  ord <- topo_order(reach); if (!is.null(ord)) reach <- reach[ord, ord]
  reach
}

# Batch the grow step on a shared conditioning block.
screen <- function(target, rest, mb, C, n) {
  v <- c(target, rest)
  cross <- C[v,target]
  vari <- rep(1,length(v))
  if(length(mb)) {
    L <- C[v,mb,drop=FALSE]
    Q <- L %*% solve(C[mb,mb,drop=FALSE])
    cross <- cross - Q %*% L[1,]
    vari <- vari - rowSums(Q*L)
  }
  r <- as.vector(cross[-1])/sqrt(vari[-1]*vari[1])
  2*pnorm(-sqrt(n-length(mb)-3)*atanh(pmin(abs(r),1-1e-10)))
}

infer <- function(panels, arrange, estimate) {
  zlabs <- grep("^z", colnames(panels[[1]]), value=TRUE)
  xlabs <- grep("^x", colnames(panels[[1]]), value=TRUE)
  is_z <- setNames(c(rep(TRUE,length(zlabs)),rep(FALSE,length(xlabs))),c(zlabs,xlabs))
  d <- length(xlabs)
  # Screen within each condition after conditioning on the previous state.
  Y <- do.call(rbind,lapply(panels,function(y)
    qr.resid(qr(cbind(1,attr(y,"prior"))),y)))
  n <- nrow(Y)-(d+1L)*length(panels)+1L
  C <- cov2cor(crossprod(Y))
  seed <- setNames(lapply(xlabs,function(xi) iamb(xi,zlabs,C,n,.025,6)),xlabs)
  ord <- arrange(panels,seed)
  stopifnot(is.character(ord),is.null(dim(ord)),identical(sort(unname(ord)),sort(xlabs)))
  ord <- unname(ord)
  M <- outer(match(xlabs,ord),match(xlabs,ord),"<") * 0.5
  pa <- setNames(lapply(xlabs,function(xi) {
    pool <- c(zlabs,xlabs[which(M[,match(xi,xlabs)]==0.5)])
    iamb(xi,pool,C,n,.12,10)
  }),xlabs)
  build_S <- function(i, j) {
    cand <- setdiff(union(pa[[xlabs[i]]], pa[[xlabs[j]]]), xlabs[c(i, j)])
    keep <- vapply(cand, function(w) {
      if (is_z[w]) return(TRUE)
      wi <- match(w, xlabs)
      (!is.na(M[wi, i]) && M[wi, i] %in% c(0.5, 1)) &&
        (!is.na(M[wi, j]) && M[wi, j] %in% c(0.5, 1))
    }, logical(1))
    cand[keep]
  }
  allowed <- matrix(FALSE,d,d,dimnames=list(xlabs,xlabs))
  for(j in seq_len(d)) for(xi in intersect(pa[[j]],xlabs)) {
    i <- match(xi,xlabs)
    allowed[i,j] <- ci_pval(xi,xlabs[j],build_S(i,j),C,n) <= .25
  }
  B <- estimate(panels,seed,ord,pa,allowed)
  stopifnot(is.matrix(B),is.numeric(B),identical(dimnames(B),dimnames(allowed)),
            all(is.finite(B)),all(abs(B)<=3),all(B[!allowed]==0),
            all(colSums(B!=0)<=3),is_dag_custom(B))
  L <- attr(B,"lag",exact=TRUE)
  if(!is.null(L)) {
    stopifnot(is.matrix(L),is.numeric(L),identical(dimnames(L),dimnames(allowed)),
              all(is.finite(L)),all(abs(L)<=3),all(colSums(L!=0)-as.integer(diag(L)!=0)<=1))
  }
  B
}
