# ==============================================================================
# Domain-profile mixture IRT model ("shape" latent classes)
# ==============================================================================
# For student j in latent class k, the probability of score c on item i
# (domain d(i), categories 0..m_i) follows a generalized partial credit model:
#
#   P(X_ij = c | theta_j, k) ∝ exp( c * a_i * (theta_j + delta_{k,d(i)}) + D_ic ),  D_i0 = 0
#
#   theta_j ~ N(0, 1)        common to all classes   -> absorbs overall LEVEL
#   delta_{k,d}              class-specific domain offsets, sum_d delta_{k,d} = 0
#                            -> classes can differ only in the SHAPE of the
#                               domain profile, never in overall level
#   sum_k pi_k delta_{k,d} = 0  (identification: delta is relative to the
#                               average student; item intercepts absorb the rest)
#
# With m_i = 1 this is the 2PL model; K = 1 gives the ordinary unidimensional model.
# Estimation: marginal maximum likelihood via EM (full information: items not
# administered are simply skipped, i.e. FIML under the booklet design).
# ==============================================================================

dm_prep <- function(R, maxpts, dom) {
  X <- lapply(0:2, function(c) { m <- (R == c); m[is.na(m)] <- FALSE; storage.mode(m) <- "double"; m })
  list(X = X, maxpts = maxpts, dom = as.integer(factor(dom, levels = sort(unique(dom)))),
       dom_levels = sort(unique(dom)), N = nrow(R), I = ncol(R), items = colnames(R))
}

dm_nodes <- function(Q = 21, lim = 4) {
  th <- seq(-lim, lim, length.out = Q); w <- dnorm(th); list(theta = th, w = w / sum(w))
}

# log-probabilities for every item x (class, node) column; returns list of 3 I x KQ matrices
dm_logp <- function(par, P, nd) {
  K <- nrow(par$delta); Q <- length(nd$theta)
  th <- rep(nd$theta, times = K)                                # column = (k - 1) * Q + q
  dl <- par$delta[rep(seq_len(K), each = Q), P$dom, drop = FALSE] # KQ x I
  eta <- par$a * t(th + dl)                                     # I x KQ
  z1 <- eta + par$D1
  two <- P$maxpts == 2
  z2 <- 2 * eta + par$D2                                        # used only where two == TRUE
  z2[!two, ] <- -Inf
  mx <- pmax(0, z1, z2)
  lse <- mx + log(exp(-mx) + exp(z1 - mx) + exp(z2 - mx))
  lp2 <- z2 - lse; lp2[!two, ] <- 0
  list(-lse, z1 - lse, lp2)
}

dm_estep <- function(par, P, nd) {
  K <- nrow(par$delta); Q <- length(nd$theta)
  lp <- dm_logp(par, P, nd)
  L <- P$X[[1]] %*% lp[[1]] + P$X[[2]] %*% lp[[2]] + P$X[[3]] %*% lp[[3]]
  L <- sweep(L, 2, rep(log(par$pi), each = Q) + rep(log(nd$w), times = K), "+")
  m <- L[cbind(seq_len(nrow(L)), max.col(L, ties.method = "first"))]
  post <- exp(L - m); s <- rowSums(post); post <- post / s
  list(post = post, ll = sum(m + log(s)))
}

# Expected complete-data log-likelihood pieces for one item (vector over KQ columns)
.item_obj <- function(p, i, E, th_dl, two) {
  a <- p[1]; d1 <- p[2]; d2 <- if (two) p[3] else -Inf
  eta <- a * th_dl
  z1 <- eta + d1; z2 <- 2 * eta + d2
  mx <- pmax(0, z1, z2); lse <- mx + log(exp(-mx) + exp(z1 - mx) + exp(z2 - mx))
  P1 <- exp(z1 - lse); P2 <- if (two) exp(z2 - lse) else 0
  n <- E[[1]][i, ] + E[[2]][i, ] + E[[3]][i, ]
  f <- sum(E[[2]][i, ] * z1) + (if (two) sum(E[[3]][i, ] * z2) else 0) - sum(n * lse)
  r1 <- E[[2]][i, ] - n * P1; r2 <- if (two) E[[3]][i, ] - n * P2 else 0
  g <- c(sum((r1 + 2 * r2) * th_dl), sum(r1), if (two) sum(r2))
  list(f = -f, g = -g)
}

dm_mstep <- function(par, P, nd, post, update_items = TRUE) {
  K <- nrow(par$delta); Q <- length(nd$theta)
  E <- lapply(P$X, function(x) crossprod(x, post))             # I x KQ expected counts
  # class proportions
  par$pi <- pmax(as.vector(tapply(colSums(post), rep(seq_len(K), each = Q), sum)) / P$N, 1e-6)
  th <- rep(nd$theta, times = K)
  # item parameters
  if (update_items) {
    for (i in seq_len(P$I)) {
      th_dl <- th + par$delta[rep(seq_len(K), each = Q), P$dom[i]]
      two <- P$maxpts[i] == 2
      p0 <- c(par$a[i], par$D1[i], if (two) par$D2[i])
      o <- optim(p0, function(p) .item_obj(p, i, E, th_dl, two)$f,
                 function(p) .item_obj(p, i, E, th_dl, two)$g, method = "BFGS",
                 control = list(maxit = 20))
      par$a[i] <- o$par[1]; par$D1[i] <- o$par[2]; if (two) par$D2[i] <- o$par[3]
    }
  }
  # domain offsets (one optimisation per class; 3 free parameters, sum-to-zero)
  if (K > 1) {
    nD <- length(P$dom_levels)
    for (k in seq_len(K)) {
      cols <- (k - 1) * Q + seq_len(Q)
      Ek <- lapply(E, function(e) e[, cols, drop = FALSE])
      nk <- Ek[[1]] + Ek[[2]] + Ek[[3]]
      two <- P$maxpts == 2
      fobj <- function(v) {
        dk <- c(v, -sum(v))
        eta <- par$a * outer(rep(1, P$I), nd$theta) + par$a * dk[P$dom]   # I x Q
        z1 <- eta + par$D1; z2 <- 2 * eta + par$D2; z2[!two, ] <- -Inf
        mx <- pmax(0, z1, z2); lse <- mx + log(exp(-mx) + exp(z1 - mx) + exp(z2 - mx))
        P1 <- exp(z1 - lse); P2 <- exp(z2 - lse)
        f <- sum(Ek[[2]] * z1) + sum((Ek[[3]] * z2)[two, ]) - sum(nk * lse)
        r <- (Ek[[2]] - nk * P1) + 2 * (Ek[[3]] - nk * P2)
        gd <- tapply(rowSums(r) * par$a, factor(P$dom, levels = seq_len(nD)), sum)
        list(f = -f, g = -(gd[-nD] - gd[nD]))
      }
      o <- optim(par$delta[k, -nD], function(v) fobj(v)$f, function(v) fobj(v)$g,
                 method = "BFGS", control = list(maxit = 30))
      par$delta[k, ] <- c(o$par, -sum(o$par))
    }
    # identification: weighted mean over classes = 0 per domain; absorb into intercepts.
    # Skipped when item parameters are held fixed: the offsets are then identified by the
    # fixed intercepts and remain expressed relative to the calibration sample.
    if (update_items) {
      cm <- colSums(par$delta * par$pi)
      par$delta <- sweep(par$delta, 2, cm, "-")
      sh <- par$a * cm[P$dom]
      par$D1 <- par$D1 + sh; par$D2 <- par$D2 + 2 * sh
    }
  }
  par
}

dm_init_items <- function(P) {
  # crude start: a = 1, intercepts from logit of item p-values
  p <- (colSums(P$X[[2]]) + 2 * colSums(P$X[[3]])) / pmax(1, colSums(P$X[[1]] + P$X[[2]] + P$X[[3]])) / P$maxpts
  p <- pmin(pmax(p, 0.02), 0.98)
  d <- qlogis(p) * 1.7
  list(a = rep(1, P$I), D1 = ifelse(P$maxpts == 2, d / 2, d), D2 = ifelse(P$maxpts == 2, d, 0))
}

dm_fit <- function(P, K, items = NULL, nd = dm_nodes(), seed = 1, delta_sd = 0.6,
                   maxit = 1000, tol = 1e-4, verbose = FALSE, fix_items = FALSE,
                   ckpt = NULL, ckpt_every = 15) {
  # ckpt: optional file; the run saves its state there every `ckpt_every` iterations and
  # resumes from it if the file exists (an interrupted run loses only a few iterations)
  set.seed(seed)
  it <- if (is.null(items)) dm_init_items(P) else items
  nD <- length(P$dom_levels)
  dl <- matrix(0, K, nD, dimnames = list(NULL, P$dom_levels))
  if (K > 1) { dl[] <- rnorm(K * nD, 0, delta_sd); dl <- dl - rowMeans(dl) }
  par <- list(a = it$a, D1 = it$D1, D2 = it$D2, delta = dl, pi = rep(1 / K, K))
  ll_old <- -Inf; hist <- numeric(0); iter <- 0
  if (!is.null(ckpt) && file.exists(ckpt)) {
    ck <- readRDS(ckpt); par <- ck$par; hist <- ck$hist; ll_old <- ck$ll_old; iter <- ck$iter
  }
  while (iter < maxit) {
    iter <- iter + 1
    es <- dm_estep(par, P, nd)
    hist <- c(hist, es$ll)
    if (verbose && iter %% 10 == 0) cat(sprintf("  K=%d seed=%d iter=%d ll=%.3f\n", K, seed, iter, es$ll))
    if (abs(es$ll - ll_old) < tol) break
    ll_old <- es$ll
    par <- dm_mstep(par, P, nd, es$post, update_items = !fix_items)
    if (!is.null(ckpt) && iter %% ckpt_every == 0) {
      saveRDS(list(par = par, hist = hist, ll_old = ll_old, iter = iter), paste0(ckpt, ".tmp"))
      file.rename(paste0(ckpt, ".tmp"), ckpt)
    }
  }
  es <- dm_estep(par, P, nd)
  dm_summarise(par, P, nd, es, K, iter, hist, fix_items)
}

dm_summarise <- function(par, P, nd, es, K, iter, hist, fix_items = FALSE) {
  Q <- length(nd$theta)
  cls <- rep(seq_len(K), each = Q)
  pk <- t(rowsum(t(es$post), cls))                              # N x K class posteriors
  th <- rep(nd$theta, times = K)
  eap <- as.vector(es$post %*% th)
  npar <- if (fix_items) 0 else sum(P$maxpts + 1)
  npar <- npar + (K - 1) + 3 * (K - 1)
  ent <- if (K > 1) 1 - sum(-pk * log(pmax(pk, 1e-300))) / (P$N * log(K)) else NA
  list(K = K, par = par, ll = es$ll, npar = npar, N = P$N,
       AIC = -2 * es$ll + 2 * npar, BIC = -2 * es$ll + log(P$N) * npar,
       SABIC = -2 * es$ll + log((P$N + 2) / 24) * npar,
       entropy = ent, post = pk, class = max.col(pk, ties.method = "first"),
       theta = eap, iter = iter, ll_hist = hist, nodes = nd)
}

# Continue EM from an existing solution (used to run the selected model to full convergence)
dm_continue <- function(fit, P, maxit = 2000, tol = 1e-3) {
  par <- fit$par; nd <- fit$nodes; ll_old <- -Inf; hist <- fit$ll_hist
  for (iter in seq_len(maxit)) {
    es <- dm_estep(par, P, nd); hist <- c(hist, es$ll)
    if (abs(es$ll - ll_old) < tol) break
    ll_old <- es$ll
    par <- dm_mstep(par, P, nd, es$post)
  }
  es <- dm_estep(par, P, nd)
  dm_summarise(par, P, nd, es, fit$K, fit$iter + iter, hist)
}

# Classify new students with all parameters held fixed (external validation)
dm_classify <- function(fit, P) {
  es <- dm_estep(fit$par, P, fit$nodes)
  dm_summarise(fit$par, P, fit$nodes, es, fit$K, 0, es$ll, fix_items = TRUE)
}

# Order classes for reporting (largest first) and relabel
dm_relabel <- function(fit) {
  o <- order(-fit$par$pi)
  fit$par$pi <- fit$par$pi[o]; fit$par$delta <- fit$par$delta[o, , drop = FALSE]
  fit$post <- fit$post[, o, drop = FALSE]; fit$class <- match(fit$class, o)
  fit
}
