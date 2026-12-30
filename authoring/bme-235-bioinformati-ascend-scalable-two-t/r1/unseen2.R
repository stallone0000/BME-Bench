# Paired two-tier structural systems
SUITE_SEED <- 938724451L
N_PER_REGIME <- 1000L
REGIME_IDS <- c("R1","R2","R3","R4")

gen_z_panel <- function(n, p, Wz, z_sd) {
  E <- matrix(rnorm(n * p), n, p) %*% diag(z_sd, p, p)
  Z <- matrix(0, n, p)
  for (j in seq_len(p)) {
    if (j == 1L) {
      Z[, j] <- E[, j]
    } else {
      pa <- which(Wz[1:(j - 1L), j] != 0)
      if (length(pa)) {
        Z[, j] <- E[, j] + Z[, pa, drop = FALSE] %*% Wz[pa, j]
      } else {
        Z[, j] <- E[, j]
      }
    }
  }
  Z <- scale(Z, center = TRUE, scale = TRUE)
  attr(Z, "scaled:center") <- NULL
  attr(Z, "scaled:scale") <- NULL
  Z
}

make_z_dag <- function(p, edge_prob, w_lo, w_hi) {
  Wz <- matrix(0, p, p)
  for (j in 2:p) {
    cand <- seq_len(j - 1L)
    k_max <- min(length(cand), 3L)
    pa <- cand[runif(length(cand)) < edge_prob]
    if (length(pa) > k_max) pa <- sample(pa, k_max)
    if (length(pa)) {
      sgn <- sample(c(-1, 1), length(pa), replace = TRUE)
      Wz[pa, j] <- sgn * runif(length(pa), w_lo, w_hi)
    }
  }
  Wz
}

rand_signed <- function(k, lo, hi) {
  if (k == 0L) return(numeric(0))
  sample(c(-1, 1), k, replace = TRUE) * runif(k, lo, hi)
}

build_x_dag <- function(d, style, w_lo, w_hi) {
  B <- matrix(0, d, d)
  if (style == "cascade") {
    chain_len <- min(d, sample(4:min(d, 6L), 1L))
    for (k in seq_len(chain_len - 1L)) {
      B[k, k + 1L] <- rand_signed(1L, w_lo, w_hi)
    }
    for (j in 2:d) {
      cur <- sum(B[, j] != 0)
      rem <- 3L - cur
      if (rem <= 0L) next
      cand <- setdiff(seq_len(j - 1L), which(B[, j] != 0))
      if (!length(cand)) next
      n_add <- sum(runif(length(cand)) < (1.6 / max(2, d - 1)))
      n_add <- min(n_add, rem, 2L)
      if (n_add > 0L) {
        pa <- cand[sample.int(length(cand), n_add)]
        B[pa, j] <- rand_signed(n_add, w_lo, w_hi)
      }
    }
  } else if (style == "deep_sparse") {
    len1 <- min(d, max(4L, d - 2L))
    for (k in seq_len(len1 - 1L)) {
      B[k, k + 1L] <- rand_signed(1L, w_lo, w_hi)
    }
    if (d > len1) {
      for (j in (len1 + 1L):d) {
        pa <- sample(seq_len(j - 1L), 1L)
        B[pa, j] <- rand_signed(1L, w_lo, w_hi)
      }
    }
    extra <- sample(1:2, 1L)
    for (e in seq_len(extra)) {
      j <- sample(3:d, 1L)
      if (sum(B[, j] != 0) < 2L) {
        cand <- setdiff(seq_len(j - 1L), which(B[, j] != 0))
        if (length(cand)) B[cand[sample.int(length(cand), 1L)], j] <- rand_signed(1L, w_lo, w_hi)
      }
    }
  } else if (style == "cancelling_diamond") {
    b1 <- rand_signed(1L, w_lo, w_hi)
    b2 <- rand_signed(1L, w_lo, w_hi)
    b3 <- rand_signed(1L, w_lo, w_hi)
    target_b4 <- -(b1 * b2) / b3
    target_b4 <- max(min(target_b4, w_hi), -w_hi)
    if (abs(target_b4) < w_lo) {
      target_b4 <- sign(ifelse(target_b4 == 0, 1, target_b4)) * w_lo
    }
    B[1, 2] <- b1; B[2, 4] <- b2
    B[1, 3] <- b3; B[3, 4] <- target_b4
    if (d >= 5L) B[4, 5] <- rand_signed(1L, w_lo, w_hi)
    if (d >= 8L) {
      c1 <- rand_signed(1L, w_lo, w_hi)
      c2 <- rand_signed(1L, w_lo, w_hi)
      c3 <- rand_signed(1L, w_lo, w_hi)
      c4 <- -(c1 * c2) / c3
      c4 <- max(min(c4, w_hi), -w_hi)
      if (abs(c4) < w_lo) {
        c4 <- sign(ifelse(c4 == 0, 1, c4)) * w_lo
      }
      B[5, 6] <- c1; B[6, 8] <- c2
      B[5, 7] <- c3; B[7, 8] <- c4
    }
    if (d > 8L) {
      for (j in 9:d) {
        k_pa <- sample(1:2, 1L)
        pa <- sample(seq_len(j - 1L), min(k_pa, j - 1L))
        B[pa, j] <- rand_signed(length(pa), w_lo, w_hi)
      }
    } else if (d > 5L && d < 8L) {
      for (j in 6:d) {
        pa <- sample(seq_len(j - 1L), 1L)
        B[pa, j] <- rand_signed(1L, w_lo, w_hi)
      }
    }
  } else if (style == "dense_hubs") {
    B[1, 2] <- rand_signed(1L, w_lo, w_hi)
    B[2, 3] <- rand_signed(1L, w_lo, w_hi)
    for (j in 4:d) {
      deg <- sample(c(1L, 2L, 3L), 1L, prob = c(0.25, 0.40, 0.35))
      deg <- min(deg, j - 1L, 3L)
      pa <- sample(seq_len(j - 1L), deg)
      B[pa, j] <- rand_signed(deg, w_lo, w_hi)
    }
  } else {
    B[1, 2] <- rand_signed(1L, w_lo, w_hi)
    B[2, 3] <- rand_signed(1L, w_lo, w_hi)
    for (j in 4:d) {
      deg <- sample(c(0L, 1L, 2L, 3L), 1L, prob = c(0.10, 0.50, 0.30, 0.10))
      deg <- min(deg, j - 1L, 3L)
      if (deg > 0L) {
        pa <- sample(seq_len(j - 1L), deg)
        B[pa, j] <- rand_signed(deg, w_lo, w_hi)
      }
    }
  }
  B
}

simulate_panels <- function(n_vec,p,d,Wz,A,B,sigma,off,profile=1L) {
  K <- length(n_vec)
  x <- sample.int(d)
  z <- sample.int(p)
  # Persistent activity plus signed feedback across consecutive states.
  L <- diag(runif(d,.26,.56))
  for(j in seq_len(d)) if(runif(1)<.82) {
    i <- sample(setdiff(seq_len(d),j),1)
    L[i,j] <- rand_signed(1,.16,.44)
  }
  if(profile==4L) {
    # Reciprocal feedback at a delay is consistent with instant acyclicity.
    L[1,2] <- .32
    L[-c(1,2),2] <- 0
    L[2,1] <- -.34
    L[-c(1,2),1] <- 0
  }
  gain <- replicate(d,sample(seq(.26,1.38,length.out=K))*runif(1,.92,1.06))
  labels <- paste0("x",seq_len(d))
  hload <- matrix(rnorm(3*d),3)
  hload <- sweep(hload,2,sqrt(colSums(hload^2)),"/")
  rho <- if(profile==3L) .82 else .55
  panels <- lapply(seq_len(K),function(k){
    n <- n_vec[k]
    offset <- function(m) sweep(m,2,runif(ncol(m),-off,off),"+")
    Z <- gen_z_panel(n,p,Wz,runif(p,.65,1.35))
    H <- (sqrt(rho)*matrix(rnorm(n*3),n)%*%hload +
          sqrt(1-rho)*matrix(rnorm(n*d),n))*1.6
    X <- sweep(Z%*%A+H%*%L,2,gain[k,],"*") +
         sweep(matrix(rnorm(n*d),n),2,sigma[k,],"*")
    for (j in 2:d) {
      i <- which(B[,j]!=0)
      if(length(i)) X[,j] <- X[,j]+gain[k,j]*(X[,i,drop=FALSE]%*%B[i,j])
    }
    y <- offset(cbind(Z[,z],X[,x]))
    colnames(y) <- c(paste0("z",seq_len(p)),labels)
    history <- offset(H[,x])
    colnames(history) <- labels
    attr(y,"prior") <- history
    attr(y,"gain") <- setNames(gain[k,x],labels)
    y
  })
  list(panels=panels,B=B[x,x],L=L[x,x])
}

generate_regime_system <- function(rid) {
  r <- match(rid,REGIME_IDS)
  d <- sample(8:11,1)
  p <- if(r==2L) sample(30:48,1) else sample(10:22,1)
  ns <- if(r==3L) sample(c(28L,36L,64L,86L)) else sample(42:68,4,replace=TRUE)
  style <- switch(r,"mixed","cascade","cancelling_diamond","dense_hubs")
  B <- build_x_dag(d,style,.18,.60)
  A <- matrix(0,p,d)
  for(j in seq_len(d)){
    k <- sample(0:2,1,prob=c(.3,.45,.25))
    pool <- if(r==1L) 4L else p
    A[sample.int(pool,k),j] <- rand_signed(k,.28,.75)
  }
  W <- make_z_dag(p,if(r==2L) .42 else .16,.24,if(r==2L) .88 else .58)
  sigma <- replicate(d,sample(exp(seq(0,log(runif(1,3,6)),length.out=4)))*runif(1,.29,.47))
  c(simulate_panels(ns,p,d,W,A,B,sigma,120,r),list(kind="graded",regime=rid))
}

generate_boundary_systems <- function() {
  # 12 contract-boundary stress systems (checked strictly for interface & graph invariants)
  specs <- list(
    list(id = "B01_min_dims",      n_vec = c(24L, 24L, 24L), p = 6L,  d = 4L,  style = "compact",            zero_B = FALSE, zero_A = FALSE, off = 10,   z_p = 0.20, z_w = c(0.25, 0.45)),
    list(id = "B02_max_dims",      n_vec = rep(96L, 5L),     p = 48L, d = 14L, style = "cascade",            zero_B = FALSE, zero_A = FALSE, off = 10,   z_p = 0.15, z_w = c(0.25, 0.45)),
    list(id = "B03_unbal_ext",     n_vec = c(24L, 24L, 96L, 96L), p = 12L, d = 8L, style = "cascade",        zero_B = FALSE, zero_A = FALSE, off = 25,   z_p = 0.20, z_w = c(0.25, 0.50)),
    list(id = "B04_empty_B",       n_vec = c(40L, 42L, 38L), p = 10L, d = 6L,  style = "compact",            zero_B = TRUE,  zero_A = FALSE, off = 15,   z_p = 0.18, z_w = c(0.25, 0.45)),
    list(id = "B05_empty_A",       n_vec = c(48L, 48L, 48L, 48L), p = 10L, d = 6L, style = "cascade",        zero_B = FALSE, zero_A = TRUE,  off = 15,   z_p = 0.18, z_w = c(0.25, 0.45)),
    list(id = "B06_max_indeg",     n_vec = c(64L, 64L, 64L, 64L), p = 16L, d = 8L, style = "dense_hubs",     zero_B = FALSE, zero_A = FALSE, off = 10,   z_p = 0.20, z_w = c(0.25, 0.45)),
    list(id = "B07_huge_offsets",  n_vec = c(48L, 52L, 44L, 50L), p = 12L, d = 7L, style = "cascade",        zero_B = FALSE, zero_A = FALSE, off = 1000, z_p = 0.18, z_w = c(0.25, 0.45)),
    list(id = "B08_exact_cancel",  n_vec = c(64L, 64L, 64L, 64L), p = 10L, d = 6L, style = "cancelling_diamond", zero_B = FALSE, zero_A = FALSE, off = 15, z_p = 0.15, z_w = c(0.25, 0.45)),
    list(id = "B09_collinear_Z",   n_vec = c(50L, 50L, 50L, 50L), p = 24L, d = 7L, style = "cascade",        zero_B = FALSE, zero_A = FALSE, off = 15,   z_p = 0.45, z_w = c(0.55, 0.85)),
    list(id = "B10_high_p_low_n",  n_vec = c(24L, 24L, 24L), p = 48L, d = 6L,  style = "cascade",            zero_B = FALSE, zero_A = FALSE, off = 15,   z_p = 0.12, z_w = c(0.25, 0.45)),
    list(id = "B11_deep_chain10",  n_vec = c(52L, 52L, 52L, 52L), p = 12L, d = 10L, style = "deep_sparse",   zero_B = FALSE, zero_A = FALSE, off = 15,   z_p = 0.18, z_w = c(0.25, 0.45)),
    list(id = "B12_wide_sd_range", n_vec = rep(44L, 5L),     p = 14L, d = 8L,  style = "cascade",            zero_B = FALSE, zero_A = FALSE, off = 20,   z_p = 0.18, z_w = c(0.25, 0.45))
  )
  out <- vector("list", length(specs))
  for (i in seq_along(specs)) {
    sp <- specs[[i]]
    K <- length(sp$n_vec)
    B_canon <- if (sp$zero_B) matrix(0, sp$d, sp$d) else build_x_dag(sp$d, sp$style, 0.45, 0.85)
    A_canon <- matrix(0, sp$p, sp$d)
    if (!sp$zero_A) {
      for (j in seq_len(sp$d)) {
        kz <- if (sp$id == "B06_max_indeg") 2L else sample(0:2, 1L)
        if (kz > 0L) A_canon[sample(seq_len(sp$p), kz), j] <- rand_signed(kz, 0.45, 0.90)
      }
    }
    sigma <- matrix(0, K, sp$d)
    for (j in seq_len(sp$d)) {
      if (sp$id == "B12_wide_sd_range") {
        sigma[, j] <- sample(exp(seq(log(0.18), log(2.60), length.out = K)))
      } else {
        sigma[, j] <- runif(1, 0.35, 0.55) * sample(exp(seq(0, log(4.5), length.out = K)))
      }
    }
    Wz_base <- make_z_dag(sp$p, sp$z_p, sp$z_w[1], sp$z_w[2])
    sim <- simulate_panels(sp$n_vec, sp$p, sp$d, Wz_base, A_canon, B_canon, sigma, sp$off)
    out[[i]] <- list(panels = sim$panels, B = sim$B, L = sim$L, regime = sp$id, kind = "boundary")
  }
  out
}

generate_full_suite <- function() {
  RNGkind("Mersenne-Twister", "Inversion", "Rejection")
  set.seed(SUITE_SEED)
  boundary <- generate_boundary_systems()
  graded <- vector("list", length(REGIME_IDS) * N_PER_REGIME)
  idx <- 0L
  for (rid in REGIME_IDS) {
    for (r in seq_len(N_PER_REGIME)) {
      idx <- idx + 1L
      graded[[idx]] <- generate_regime_system(rid)
    }
  }
  c(boundary, graded)
}

