# ==============================================================================
# How similar SHOULD Palestine-own profiles be to the development profiles if the
# development model held exactly in Palestine? (parametric bootstrap)
# Artificial Palestinian samples are generated from the development model for the
# real Palestinian booklet design; in each, profiles are re-estimated freely exactly
# as in 11_palestine_own_profiles.R. The observed similarity and log-likelihood gain
# are then compared with their distribution under exact transfer.
# Output: fits/pse_transfer_test/b001.rds ... b040.rds; results/stage3/palestine_transfer_test.csv
#         -> Sec. 5.6.2 (Table 5.18)
# Part 1 takes hours (40 samples x 3 fits); to follow the results, run part 3 only.
# ==============================================================================
library(parallel)
wd <- Sys.getenv("THESIS_DIR", "."); B <- 40; K <- 5           # 40 artificial samples
source(file.path(wd, "R/dommix.R"))
dev <- readRDS(file.path(wd, "results/stage2/best_fits.rds"))[[paste0("K", K)]]
pv <- readRDS(file.path(wd, "data/resp_pse.rds"))
outdir <- file.path(wd, "fits/pse_transfer_test"); dir.create(outdir, showWarnings = FALSE, recursive = TRUE)

# ---- 1. Simulate and refit (slow) -------------------------------------------------------------
cl <- makeCluster(4); clusterExport(cl, c("wd", "dev", "pv", "outdir", "K"))   # 4 cores in parallel
invisible(clusterEvalQ(cl, source(file.path(wd, "R/dommix.R"))))
invisible(parLapplyLB(cl, seq_len(B), function(b) {
  out <- file.path(outdir, sprintf("b%03d.rds", b)); if (file.exists(out)) return(NULL)   # samples already done are skipped
  set.seed(8000 + b); par <- dev$par; N <- nrow(pv$R); I <- ncol(pv$R)
  dom <- as.integer(factor(pv$items$domain, levels = colnames(par$delta))); two <- pv$items$maxpts == 2
  cls <- sample(K, N, TRUE, par$pi); th <- rnorm(N)                      # artificial students: class from the development proportions, theta ~ N(0, 1)
  eta <- (th + par$delta[cls, dom]) * rep(par$a, each = N)               # same model as the development phase: a * (theta + delta)
  z1 <- eta + rep(par$D1, each = N); z2 <- 2 * eta + rep(ifelse(two, par$D2, -Inf), each = N)
  den <- 1 + exp(z1) + exp(z2); u <- matrix(runif(N * I), N, I)
  X <- (u > 1 / den) + (u > (1 + exp(z1)) / den); X[is.na(pv$R)] <- NA; dimnames(X) <- dimnames(pv$R)   # simulated scores, with the real Palestinian booklet gaps
  P <- dm_prep(X, pv$items$maxpts, pv$items$domain)
  fits <- lapply(1:3, function(s) dm_fit(P, K, items = par, seed = 100 * b + s, maxit = 800, tol = 0.005, fix_items = TRUE))   # same refit as in 11 (3 starts)
  own <- fits[[which.max(sapply(fits, function(f) f$ll))]]; tr <- dm_classify(dev, P)
  perms <- function(n) if (n == 1) matrix(1) else do.call(rbind, lapply(seq_len(n), function(i) cbind(i, perms(n - 1) + (perms(n - 1) >= i))))
  pm <- perms(K); p <- pm[which.min(apply(pm, 1, function(q) sum((own$par$delta[q, ] - par$delta)^2))), ]   # align classes as in 11
  od <- own$par$delta[p, ]; m1 <- tr$class; m2 <- max.col(own$post[, p], ties.method = "first")
  po <- mean(m1 == m2); pe <- sum(prop.table(table(factor(m1, 1:K))) * prop.table(table(factor(m2, 1:K))))
  saveRDS(list(ll_gain = own$ll - tr$ll, delta_cor = cor(as.vector(od), as.vector(par$delta)), delta_mad = mean(abs(od - par$delta)),
               same_sign = sum(sign(od) == sign(par$delta)), kappa = (po - pe) / (1 - pe), pi_maxdiff = max(abs(own$par$pi[p] - par$pi))), out)   # save line: the six quantities of Table 5.18
  NULL
}, chunk.size = 1))
stopCluster(cl)

# ---- 2. Compare the observed values with the 40 artificial samples ----------------------------------
R <- do.call(rbind, lapply(list.files(outdir, full.names = TRUE), function(f) as.data.frame(readRDS(f))))
obs <- read.csv(file.path(wd, "results/stage3/palestine_own_profiles_summary.csv"))   # observed values from 11
o <- c(ll_gain = 33.7, delta_cor = obs$value[1], delta_mad = obs$value[2], same_sign = obs$value[4], kappa = obs$value[7], pi_maxdiff = obs$value[5])
res <- data.frame(quantity = names(o), observed_in_Palestine = round(o, 3),
                  expected_if_exact_transfer_median = round(sapply(names(o), function(v) median(R[[v]])), 3),
                  q05 = round(sapply(names(o), function(v) quantile(R[[v]], .05)), 3), q95 = round(sapply(names(o), function(v) quantile(R[[v]], .95)), 3))
res$p_value_LL_gain <- c(round(mean(R$ll_gain >= o["ll_gain"]), 3), rep(NA, 5))   # share of artificial samples with a gain at least as large
write.csv(res, file.path(wd, "results/stage3/palestine_transfer_test.csv"), row.names = FALSE)   # save line (overwrites)
cat("replicates:", nrow(R), "\n"); print(res, row.names = FALSE)

# ---- 3. Look at the saved results without re-running (safe, seconds) ----------------------------
if (FALSE) {
  wd <- Sys.getenv("THESIS_DIR", ".")
  read.csv(file.path(wd, "results/stage3/palestine_transfer_test.csv"))
  # -> Table 5.18: LL gain 33.7 vs 7.4 [3.8, 13.5]; r .65 vs .90 [.73, .98]; MAD 0.17 vs 0.10 [0.05, 0.15];
  #    same sign 16 vs 18 [15, 20]; kappa .22 vs .37 [.19, .62]; largest proportion difference 0.14 vs 0.11 [0.05, 0.17]
  R <- do.call(rbind, lapply(list.files(file.path(wd, "fits/pse_transfer_test"), full.names = TRUE), function(f) as.data.frame(readRDS(f))))
  nrow(R)                                                            # -> 40 artificial samples
  range(R$ll_gain); sum(R$ll_gain >= 33.7)                           # -> none of the 40 reached 33.7, so p < 1/40 = .025 (Sec. 5.6.2)
  range(R$delta_cor)                                                 # -> the observed .65 lies below the whole range
}
