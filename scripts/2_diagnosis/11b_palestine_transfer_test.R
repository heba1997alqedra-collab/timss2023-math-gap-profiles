# ==============================================================================
# How similar SHOULD Palestine-own profiles be to the development profiles if the
# development model held exactly in Palestine? (parametric bootstrap)
# Artificial Palestinian samples are generated from the development model for the
# real Palestinian booklet design; in each, profiles are re-estimated freely exactly
# as in 11_palestine_own_profiles.R. The observed similarity and log-likelihood gain
# are then compared with their distribution under exact transfer.
# ==============================================================================
library(parallel)
wd <- Sys.getenv("THESIS_DIR", "."); B <- 40; K <- 5
source(file.path(wd, "R/dommix.R"))
dev <- readRDS(file.path(wd, "results/stage2/best_fits.rds"))[[paste0("K", K)]]
pv <- readRDS(file.path(wd, "data/resp_pse.rds"))
outdir <- file.path(wd, "fits/pse_transfer_test"); dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
cl <- makeCluster(4); clusterExport(cl, c("wd", "dev", "pv", "outdir", "K"))
invisible(clusterEvalQ(cl, source(file.path(wd, "R/dommix.R"))))
invisible(parLapplyLB(cl, seq_len(B), function(b) {
  out <- file.path(outdir, sprintf("b%03d.rds", b)); if (file.exists(out)) return(NULL)
  set.seed(8000 + b); par <- dev$par; N <- nrow(pv$R); I <- ncol(pv$R)
  dom <- as.integer(factor(pv$items$domain, levels = colnames(par$delta))); two <- pv$items$maxpts == 2
  cls <- sample(K, N, TRUE, par$pi); th <- rnorm(N)
  eta <- (th + par$delta[cls, dom]) * rep(par$a, each = N)
  z1 <- eta + rep(par$D1, each = N); z2 <- 2 * eta + rep(ifelse(two, par$D2, -Inf), each = N)
  den <- 1 + exp(z1) + exp(z2); u <- matrix(runif(N * I), N, I)
  X <- (u > 1 / den) + (u > (1 + exp(z1)) / den); X[is.na(pv$R)] <- NA; dimnames(X) <- dimnames(pv$R)
  P <- dm_prep(X, pv$items$maxpts, pv$items$domain)
  fits <- lapply(1:3, function(s) dm_fit(P, K, items = par, seed = 100 * b + s, maxit = 800, tol = 0.005, fix_items = TRUE))
  own <- fits[[which.max(sapply(fits, function(f) f$ll))]]; tr <- dm_classify(dev, P)
  perms <- function(n) if (n == 1) matrix(1) else do.call(rbind, lapply(seq_len(n), function(i) cbind(i, perms(n - 1) + (perms(n - 1) >= i))))
  pm <- perms(K); p <- pm[which.min(apply(pm, 1, function(q) sum((own$par$delta[q, ] - par$delta)^2))), ]
  od <- own$par$delta[p, ]; m1 <- tr$class; m2 <- max.col(own$post[, p], ties.method = "first")
  po <- mean(m1 == m2); pe <- sum(prop.table(table(factor(m1, 1:K))) * prop.table(table(factor(m2, 1:K))))
  saveRDS(list(ll_gain = own$ll - tr$ll, delta_cor = cor(as.vector(od), as.vector(par$delta)), delta_mad = mean(abs(od - par$delta)),
               same_sign = sum(sign(od) == sign(par$delta)), kappa = (po - pe) / (1 - pe), pi_maxdiff = max(abs(own$par$pi[p] - par$pi))), out)
  NULL
}, chunk.size = 1))
stopCluster(cl)
R <- do.call(rbind, lapply(list.files(outdir, full.names = TRUE), function(f) as.data.frame(readRDS(f))))
obs <- read.csv(file.path(wd, "results/stage3/palestine_own_profiles_summary.csv"))
o <- c(ll_gain = 33.7, delta_cor = obs$value[1], delta_mad = obs$value[2], same_sign = obs$value[4], kappa = obs$value[7], pi_maxdiff = obs$value[5])
res <- data.frame(quantity = names(o), observed_in_Palestine = round(o, 3),
                  expected_if_exact_transfer_median = round(sapply(names(o), function(v) median(R[[v]])), 3),
                  q05 = round(sapply(names(o), function(v) quantile(R[[v]], .05)), 3), q95 = round(sapply(names(o), function(v) quantile(R[[v]], .95)), 3))
res$p_value_LL_gain <- c(round(mean(R$ll_gain >= o["ll_gain"]), 3), rep(NA, 5))
write.csv(res, file.path(wd, "results/stage3/palestine_transfer_test.csv"), row.names = FALSE)
cat("replicates:", nrow(R), "\n"); print(res, row.names = FALSE)
