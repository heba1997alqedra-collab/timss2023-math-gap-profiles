# ==============================================================================
# Stage 2d: School-cluster bootstrap confidence intervals for the domain
#           offsets (delta) and class proportions of the selected model
# Each replicate resamples schools (within country) with replacement, then
# re-estimates the model starting from the full-sample solution (keeps class
# labels aligned; alignment is also checked by permutation matching).
# Usage: Rscript 02d_bootstrap_ci.R <K> <B>      (resumable)
# ==============================================================================
library(parallel)
args <- as.integer(commandArgs(trailingOnly = TRUE)); K <- args[1]; B <- args[2]
wd <- Sys.getenv("THESIS_DIR", ".")
bdir <- file.path(wd, "fits", sprintf("boot_K%d", K)); dir.create(bdir, showWarnings = FALSE, recursive = TRUE)
source(file.path(wd, "R/dommix.R"))
fits <- readRDS(file.path(wd, "results/stage2/best_fits.rds"))
fit  <- fits[[paste0("K", K)]]
d <- readRDS(file.path(wd, "data/resp_dev.rds"))

cl <- makeCluster(4)
clusterExport(cl, c("wd", "bdir", "fit", "d", "K"))
invisible(clusterEvalQ(cl, source(file.path(wd, "R/dommix.R"))))
parLapplyLB(cl, seq_len(B), function(b) {
  out <- file.path(bdir, sprintf("b%03d.rds", b))
  if (file.exists(out)) return(NULL)
  set.seed(5000 + b)
  sch <- paste(d$ids$CNT, d$ids$IDSCHOOL)
  idx <- unlist(lapply(split(seq_along(sch), d$ids$CNT), function(ix) {
    s <- unique(sch[ix]); pick <- sample(s, length(s), replace = TRUE)
    unlist(lapply(pick, function(x) ix[sch[ix] == x]), use.names = FALSE)
  }), use.names = FALSE)
  P <- dm_prep(d$R[idx, ], d$items$maxpts, d$items$domain)
  f <- dm_continue(fit, P, maxit = 200, tol = 0.05)
  saveRDS(list(delta = f$par$delta, pi = f$par$pi, ll = f$ll, iter = f$iter - fit$iter), paste0(out, ".tmp")); file.rename(paste0(out, ".tmp"), out)   # atomic: a power cut cannot leave a half-written file
  NULL
}, chunk.size = 1)
stopCluster(cl)

# ---- summarise -------------------------------------------------------------
perms <- function(n) if (n == 1) matrix(1) else do.call(rbind, lapply(seq_len(n), function(i) cbind(i, perms(n - 1) + (perms(n - 1) >= i))))
pm <- perms(K)
reps <- lapply(list.files(bdir, pattern = "^b[0-9]+[.]rds$", full.names = TRUE), readRDS)
D <- array(NA, c(length(reps), K, ncol(fit$par$delta))); PI <- matrix(NA, length(reps), K); switched <- 0
for (r in seq_along(reps)) {
  dist <- apply(pm, 1, function(p) sum((reps[[r]]$delta[p, ] - fit$par$delta)^2))
  p <- pm[which.min(dist), ]; if (any(p != seq_len(K))) switched <- switched + 1
  D[r, , ] <- reps[[r]]$delta[p, ]; PI[r, ] <- reps[[r]]$pi[p]
}
dom <- colnames(fit$par$delta)
res <- do.call(rbind, lapply(seq_len(K), function(k) data.frame(
  class = k, domain = dom, delta = round(fit$par$delta[k, ], 3),
  se = round(apply(D[, k, , drop = FALSE], 3, sd), 3),
  ci_low = round(apply(D[, k, , drop = FALSE], 3, quantile, 0.025), 3),
  ci_high = round(apply(D[, k, , drop = FALSE], 3, quantile, 0.975), 3))))
res$interpretation <- ifelse(res$ci_low > 0, "relative strength",
                      ifelse(res$ci_high < 0, "relative gap", "not different from average"))
pis <- data.frame(class = seq_len(K), pi = round(fit$par$pi, 3),
                  ci_low = round(apply(PI, 2, quantile, 0.025), 3), ci_high = round(apply(PI, 2, quantile, 0.975), 3))
dir.create(file.path(wd, "results/stage2"), showWarnings = FALSE)
write.csv(res, file.path(wd, sprintf("results/stage2/bootstrap_delta_CI_K%d.csv", K)), row.names = FALSE)
write.csv(pis, file.path(wd, sprintf("results/stage2/bootstrap_pi_CI_K%d.csv", K)), row.names = FALSE)
cat("Replicates:", length(reps), " label-switch corrections:", switched, "\n")
print(res); print(pis)
