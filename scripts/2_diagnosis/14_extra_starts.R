# ==============================================================================
# Additional random starts for the selected five-class model
# The main analysis (02a) used four random starts. Eight further starts (seeds
# 5-12) are run with identical settings, to check whether any start reaches a
# higher log-likelihood or a different solution than the one selected.
# Usage: Rscript 14_extra_starts.R          (resumable; checkpoints every 15 iterations)
# ==============================================================================
library(parallel)
wd <- Sys.getenv("THESIS_DIR", "."); K <- 5
outdir <- file.path(wd, "fits/extra_starts"); dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
source(file.path(wd, "R/dommix.R"))
d <- readRDS(file.path(wd, "data/resp_dev.rds"))
P <- dm_prep(d$R, d$items$maxpts, d$items$domain)
f1 <- readRDS(file.path(wd, "fits/K1_s1.rds"))
seeds <- 5:12
cl <- makeCluster(4)
clusterExport(cl, c("wd", "outdir", "P", "f1", "K"))
invisible(clusterEvalQ(cl, source(file.path(wd, "R/dommix.R"))))
invisible(parLapplyLB(cl, seeds, function(s) {
  out <- file.path(outdir, sprintf("K%d_s%d.rds", K, s))
  if (file.exists(out)) return(NULL)
  ck <- file.path(outdir, sprintf("ckpt_K%d_s%d.rds", K, s))
  f <- dm_fit(P, K, items = f1$par, seed = 100 * K + s, maxit = 600, tol = 0.01, ckpt = ck)
  f$post <- NULL; f$theta <- NULL; f$class <- NULL                     # keep files small
  saveRDS(f, paste0(out, ".tmp")); file.rename(paste0(out, ".tmp"), out); unlink(ck)
  cat(sprintf("%s extra start K=%d seed=%d ll=%.2f iter=%d\n", format(Sys.time()), K, s, f$ll, f$iter),
      file = file.path(wd, "logs_14_progress.txt"), append = TRUE)
  NULL
}, chunk.size = 1))
stopCluster(cl)

# ---- compare all twelve starts with the selected solution -----------------------------------
perms <- function(n) if (n == 1) matrix(1) else do.call(rbind, lapply(seq_len(n), function(i) cbind(i, perms(n - 1) + (perms(n - 1) >= i))))
pm <- perms(K)
sel <- readRDS(file.path(wd, "results/stage2/best_fits.rds"))[[paste0("K", K)]]
files <- c(file.path(wd, "fits", sprintf("K%d_s%d.rds", K, 1:4)), file.path(outdir, sprintf("K%d_s%d.rds", K, seeds)))
res <- do.call(rbind, lapply(files, function(f) {
  x <- readRDS(f)
  p <- pm[which.min(apply(pm, 1, function(q) sum((x$par$delta[q, ] - sel$par$delta)^2))), ]
  dl <- x$par$delta[p, ]
  data.frame(start = basename(f), set = ifelse(grepl("extra_starts", f), "additional", "original"),
             LL = round(x$ll, 2), iterations = x$iter,
             delta_cor_with_selected = round(cor(as.vector(dl), as.vector(sel$par$delta)), 3),
             delta_maxdiff = round(max(abs(dl - sel$par$delta)), 3),
             pi_maxdiff = round(max(abs(x$par$pi[p] - sel$par$pi)), 3))
}))
res$LL_below_best <- round(max(res$LL) - res$LL, 2)
write.csv(res, file.path(wd, "results/stage2/random_starts_K5.csv"), row.names = FALSE)
print(res, row.names = FALSE)
cat("\nSelected solution LL (after continuation to full convergence):", round(sel$ll, 2), "\n")
cat(format(Sys.time()), "EXTRA STARTS FINISHED\n", file = file.path(wd, "logs_14_progress.txt"), append = TRUE)
