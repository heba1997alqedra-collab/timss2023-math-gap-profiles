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
# This is the equation of Sec. 4.5.2. The file only defines functions; it is loaded with
# source() by 02a, 02d, 03, 10a, 11, 11b, 12 and 14. A worked example is at the end (part 7).
# ==============================================================================
# Notation used in the code
#   N students, I items, K classes, Q quadrature nodes (21 values of theta between -4 and 4)
#   a = item discrimination (slope), D1 / D2 = intercepts for score 1 / score 2
#   delta = K x 4 matrix of domain offsets, pi = class proportions
#   "KQ columns": every combination of a class k and a theta node q (K * Q = 105 for K = 5)

# ---- 1. Data preparation -------------------------------------------------------
dm_prep <- function(R, maxpts, dom) {
  X <- lapply(0:2, function(c) { m <- (R == c); m[is.na(m)] <- FALSE; storage.mode(m) <- "double"; m })   # three 0/1 matrices: scored 0, 1, 2 (NA -> 0 in all three, so missing items add nothing)
  list(X = X, maxpts = maxpts, dom = as.integer(factor(dom, levels = sort(unique(dom)))),   # dom = domain of each item as a number 1..4 (alphabetical)
       dom_levels = sort(unique(dom)), N = nrow(R), I = ncol(R), items = colnames(R))
}

# ---- 2. Quadrature nodes for theta ------------------------------------------------
dm_nodes <- function(Q = 21, lim = 4) {
  th <- seq(-lim, lim, length.out = Q); w <- dnorm(th); list(theta = th, w = w / sum(w))   # 21 equally spaced theta values in [-4, 4], weighted by the N(0, 1) density
}

# ---- 3. The model equation: log-probability of each score ---------------------------
# log-probabilities for every item x (class, node) column; returns list of 3 I x KQ matrices
dm_logp <- function(par, P, nd) {
  K <- nrow(par$delta); Q <- length(nd$theta)
  th <- rep(nd$theta, times = K)                                # column = (k - 1) * Q + q
  dl <- par$delta[rep(seq_len(K), each = Q), P$dom, drop = FALSE] # KQ x I
  eta <- par$a * t(th + dl)                                     # I x KQ   a_i * (theta + delta_{k,d(i)})
  z1 <- eta + par$D1                                            # score 1:  1 * eta + D1
  two <- P$maxpts == 2
  z2 <- 2 * eta + par$D2                                        # used only where two == TRUE   score 2: 2 * eta + D2
  z2[!two, ] <- -Inf                                            # 0/1 items have no score 2
  mx <- pmax(0, z1, z2)
  lse <- mx + log(exp(-mx) + exp(z1 - mx) + exp(z2 - mx))       # log of the denominator exp(0) + exp(z1) + exp(z2), computed safely
  lp2 <- z2 - lse; lp2[!two, ] <- 0
  list(-lse, z1 - lse, lp2)                                     # log P(score 0), log P(score 1), log P(score 2)
}

# ---- 4. E-step: posterior probability of every (class, theta) for every student --------
dm_estep <- function(par, P, nd) {
  K <- nrow(par$delta); Q <- length(nd$theta)
  lp <- dm_logp(par, P, nd)
  L <- P$X[[1]] %*% lp[[1]] + P$X[[2]] %*% lp[[2]] + P$X[[3]] %*% lp[[3]]   # N x KQ: log-likelihood of each student's answered items (unanswered items contribute 0 = FIML)
  L <- sweep(L, 2, rep(log(par$pi), each = Q) + rep(log(nd$w), times = K), "+")   # add log prior: class proportion x weight of the theta node
  m <- L[cbind(seq_len(nrow(L)), max.col(L, ties.method = "first"))]
  post <- exp(L - m); s <- rowSums(post); post <- post / s      # normalise each row to sum to 1 (Bayes' rule)
  list(post = post, ll = sum(m + log(s)))                       # ll = marginal log-likelihood of the data
}

# ---- 5. M-step: update the parameters given the posteriors -------------------------
# Expected complete-data log-likelihood pieces for one item (vector over KQ columns)
.item_obj <- function(p, i, E, th_dl, two) {
  a <- p[1]; d1 <- p[2]; d2 <- if (two) p[3] else -Inf
  eta <- a * th_dl
  z1 <- eta + d1; z2 <- 2 * eta + d2
  mx <- pmax(0, z1, z2); lse <- mx + log(exp(-mx) + exp(z1 - mx) + exp(z2 - mx))
  P1 <- exp(z1 - lse); P2 <- if (two) exp(z2 - lse) else 0
  n <- E[[1]][i, ] + E[[2]][i, ] + E[[3]][i, ]                  # expected number of students answering item i at each (class, theta)
  f <- sum(E[[2]][i, ] * z1) + (if (two) sum(E[[3]][i, ] * z2) else 0) - sum(n * lse)   # expected log-likelihood of item i
  r1 <- E[[2]][i, ] - n * P1; r2 <- if (two) E[[3]][i, ] - n * P2 else 0
  g <- c(sum((r1 + 2 * r2) * th_dl), sum(r1), if (two) sum(r2))  # its gradient (speeds up the optimiser)
  list(f = -f, g = -g)                                          # negative, because optim() minimises
}

dm_mstep <- function(par, P, nd, post, update_items = TRUE) {
  K <- nrow(par$delta); Q <- length(nd$theta)
  E <- lapply(P$X, function(x) crossprod(x, post))             # I x KQ expected counts
  # class proportions
  par$pi <- pmax(as.vector(tapply(colSums(post), rep(seq_len(K), each = Q), sum)) / P$N, 1e-6)   # pi_k = average posterior probability of class k
  th <- rep(nd$theta, times = K)
  # item parameters
  if (update_items) {                                           # FALSE when items are held fixed (Palestine-own profiles, Sec. 4.8)
    for (i in seq_len(P$I)) {                                   # one small optimisation per item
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
      cols <- (k - 1) * Q + seq_len(Q)                          # the 21 columns of class k
      Ek <- lapply(E, function(e) e[, cols, drop = FALSE])
      nk <- Ek[[1]] + Ek[[2]] + Ek[[3]]
      two <- P$maxpts == 2
      fobj <- function(v) {
        dk <- c(v, -sum(v))                                     # constraint 1: the fourth offset = minus the sum of the other three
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
    if (update_items) {                                         # constraint 2
      cm <- colSums(par$delta * par$pi)                         # class-weighted mean offset of each domain
      par$delta <- sweep(par$delta, 2, cm, "-")                 # subtract it, so the weighted mean becomes 0
      sh <- par$a * cm[P$dom]
      par$D1 <- par$D1 + sh; par$D2 <- par$D2 + 2 * sh          # move the shift into the intercepts: probabilities stay unchanged
    }
  }
  par
}

# ---- 6. Fitting, summarising, classifying ----------------------------------------------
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
  set.seed(seed)                                                # different seed = different random starting offsets
  it <- if (is.null(items)) dm_init_items(P) else items         # 02a starts the items at the single-class estimates
  nD <- length(P$dom_levels)
  dl <- matrix(0, K, nD, dimnames = list(NULL, P$dom_levels))
  if (K > 1) { dl[] <- rnorm(K * nD, 0, delta_sd); dl <- dl - rowMeans(dl) }   # random starting offsets that already sum to zero
  par <- list(a = it$a, D1 = it$D1, D2 = it$D2, delta = dl, pi = rep(1 / K, K))   # equal class proportions to start
  ll_old <- -Inf; hist <- numeric(0); iter <- 0
  if (!is.null(ckpt) && file.exists(ckpt)) {
    ck <- readRDS(ckpt); par <- ck$par; hist <- ck$hist; ll_old <- ck$ll_old; iter <- ck$iter
  }
  while (iter < maxit) {                                        # the EM loop
    iter <- iter + 1
    es <- dm_estep(par, P, nd)                                  # E-step
    hist <- c(hist, es$ll)
    if (verbose && iter %% 10 == 0) cat(sprintf("  K=%d seed=%d iter=%d ll=%.3f\n", K, seed, iter, es$ll))
    if (abs(es$ll - ll_old) < tol) break                        # stop when the log-likelihood no longer changes (02a: tol = 0.01, maxit = 600)
    ll_old <- es$ll
    par <- dm_mstep(par, P, nd, es$post, update_items = !fix_items)   # M-step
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
  pk <- t(rowsum(t(es$post), cls))                              # N x K class posteriors (sum over the 21 theta nodes)
  th <- rep(nd$theta, times = K)
  eap <- as.vector(es$post %*% th)                              # EAP proficiency: posterior mean of theta
  npar <- if (fix_items) 0 else sum(P$maxpts + 1)               # item parameters: a + one intercept per score above 0
  npar <- npar + (K - 1) + 3 * (K - 1)                          # each extra class: 1 proportion + 3 free offsets (Sec. 4.5.2)
  ent <- if (K > 1) 1 - sum(-pk * log(pmax(pk, 1e-300))) / (P$N * log(K)) else NA   # relative entropy, 0 to 1
  list(K = K, par = par, ll = es$ll, npar = npar, N = P$N,
       AIC = -2 * es$ll + 2 * npar, BIC = -2 * es$ll + log(P$N) * npar,           # information criteria (Sec. 4.5.4)
       SABIC = -2 * es$ll + log((P$N + 2) / 24) * npar,
       entropy = ent, post = pk, class = max.col(pk, ties.method = "first"),     # modal assignment: class with the highest posterior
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
  es <- dm_estep(fit$par, P, fit$nodes)                         # one E-step only: nothing is re-estimated
  dm_summarise(fit$par, P, fit$nodes, es, fit$K, 0, es$ll, fix_items = TRUE)
}

# Order classes for reporting (largest first) and relabel
dm_relabel <- function(fit) {
  o <- order(-fit$par$pi)
  fit$par$pi <- fit$par$pi[o]; fit$par$delta <- fit$par$delta[o, , drop = FALSE]
  fit$post <- fit$post[, o, drop = FALSE]; fit$class <- match(fit$class, o)
  fit
}

# ---- 7. Worked example (not run when the file is sourced) ------------------------------
# Run the lines inside the braces one at a time (Ctrl+Enter) to see each function at work
# on the real data and the selected five-class model. Nothing is saved or overwritten.
if (FALSE) {
  wd <- Sys.getenv("THESIS_DIR", ".")
  d <- readRDS(file.path(wd, "data/resp_dev.rds"))              # 34,434 students x 213 items
  P <- dm_prep(d$R, d$items$maxpts, d$items$domain)             # part 1
  P$dom_levels                                                  # domain order used in the code: Algebra, Data and Probability, Geometry and Measurement, Number
  table(P$dom)                                                  # items per domain (1..4 in that order)
  P$X[[2]][1:3, 1:6]                                            # 1 = the student scored 1 on that item; NA items are 0 in all three matrices

  nd <- dm_nodes()                                              # part 2
  nd$theta; round(nd$w, 3)                                      # the 21 theta values and their weights
  plot(nd$theta, nd$w, type = "h", xlab = "theta", ylab = "weight")   # the normal curve as 21 bars

  fit <- readRDS(file.path(wd, "results/stage2/best_fits.rds"))$K5    # the selected five-class model (Sec. 5.3.4)
  round(fit$par$delta, 2)                                       # the offsets delta: one row per class, one column per domain
  round(rowSums(fit$par$delta), 6)                              # constraint 1: each row sums to 0
  round(colSums(fit$par$delta * fit$par$pi), 6)                 # constraint 2: class-weighted mean of each column is 0
  round(fit$par$pi, 3)                                          # class proportions -> .255 .245 .222 .156 .121 (Sec. 5.3.5)

  # The equation by hand, for item 1 and a student of average proficiency (theta = 0)
  i <- 1; d$items$item[i]; d$items$domain[i]                    # item ME72002, domain Number (column 4)
  a <- fit$par$a[i]; D1 <- fit$par$D1[i]; dk <- fit$par$delta[, P$dom[i]]   # its slope, intercept, and the Number offset of each class
  round(exp(a * (0 + dk) + D1) / (1 + exp(a * (0 + dk) + D1)), 3)   # P(correct) in each class: higher where the Number offset is positive

  lp <- dm_logp(fit$par, P, nd); dim(lp[[1]])                   # part 3: 213 items x 105 (5 classes x 21 nodes)
  es <- dm_estep(fit$par, P, nd)                                # part 4 (a few seconds)
  es$ll; fit$ll                                                 # same log-likelihood as the saved model
  s <- dm_summarise(fit$par, P, nd, es, 5, 0, es$ll)            # part 6
  round(head(s$post, 3), 3)                                     # class posteriors of the first three students (each row sums to 1)
  table(s$class)                                                # modal assignment: students per class
  s$npar; round(s$BIC, 1); round(s$entropy, 3)                  # 450 parameters, BIC, entropy (Sec. 5.3.3)
  round(head(s$theta), 2)                                       # EAP proficiency of the first students
}
