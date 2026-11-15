# ==============================================================================
# Additional random starts for the selected five-class model
# The main analysis (02a) used four random starts. Eight further starts (seeds
# 5-12) are run with identical settings, to check whether any start reaches a
# higher log-likelihood or a different solution than the one selected.
# Usage: Rscript 14_extra_starts.R          (resumable; checkpoints every 15 iterations)
# Output: fits/extra_starts/*.rds, results/stage2/random_starts_K5.csv   -> Table 5.6, Sec. 5.3.7
# Runtime: many hours (part 1). Part 2 only compares saved fits; part 3 just reads the result.
# ==============================================================================
library(parallel)
wd <- Sys.getenv("THESIS_DIR", "."); K <- 5
outdir <- file.path(wd, "fits/extra_starts"); dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
source(file.path(wd, "R/dommix.R"))
d <- readRDS(file.path(wd, "data/resp_dev.rds"))
P <- dm_prep(d$R, d$items$maxpts, d$items$domain)
f1 <- readRDS(file.path(wd, "fits/K1_s1.rds"))                       # items start at the single-class estimates, as in 02a

# ---- 1. Eight further starts (same settings as 02a, new seeds) -------------------------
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

# ---- 2. compare all twelve starts with the selected solution -----------------------------------
perms <- function(n) if (n == 1) matrix(1) else do.call(rbind, lapply(seq_len(n), function(i) cbind(i, perms(n - 1) + (perms(n - 1) >= i))))   # all 120 orderings of 5 classes
pm <- perms(K)
sel <- readRDS(file.path(wd, "results/stage2/best_fits.rds"))[[paste0("K", K)]]   # the selected solution
files <- c(file.path(wd, "fits", sprintf("K%d_s%d.rds", K, 1:4)), file.path(outdir, sprintf("K%d_s%d.rds", K, seeds)))
res <- do.call(rbind, lapply(files, function(f) {
  x <- readRDS(f)
  p <- pm[which.min(apply(pm, 1, function(q) sum((x$par$delta[q, ] - sel$par$delta)^2))), ]   # class labels are arbitrary: find the ordering closest to the selected solution
  dl <- x$par$delta[p, ]
  data.frame(start = basename(f), set = ifelse(grepl("extra_starts", f), "additional", "original"),
             LL = round(x$ll, 2), iterations = x$iter,
             delta_cor_with_selected = round(cor(as.vector(dl), as.vector(sel$par$delta)), 3),   # same profiles? (1 = identical)
             delta_maxdiff = round(max(abs(dl - sel$par$delta)), 3),
             pi_maxdiff = round(max(abs(x$par$pi[p] - sel$par$pi)), 3))
}))
res$LL_below_best <- round(max(res$LL) - res$LL, 2)                  # how far each start ended below the best one
write.csv(res, file.path(wd, "results/stage2/random_starts_K5.csv"), row.names = FALSE)   # overwrites the saved table
print(res, row.names = FALSE)
cat("\nSelected solution LL (after continuation to full convergence):", round(sel$ll, 2), "\n")
cat(format(Sys.time()), "EXTRA STARTS FINISHED\n", file = file.path(wd, "logs_14_progress.txt"), append = TRUE)

# ---- 3. Look at the saved result without re-running (safe) ---------------------------------
if (FALSE) {
  wd <- Sys.getenv("THESIS_DIR", ".")
  rs <- read.csv(file.path(wd, "results/stage2/random_starts_K5.csv")); rs   # -> Table 5.6
  near <- rs$LL_below_best < 5                                       # starts close to the best solution
  sum(near); max(rs$LL_below_best[near]); range(rs$delta_cor_with_selected[near])   # -> 9 starts, within 2.7 points, correlations .89 to 1.00
  sort(rs$LL_below_best[!near])                                      # -> 3 local maxima, 10.9 to 12.8 points lower
  rs[rs$LL_below_best == 0, ]                                        # best additional start: 0.33 higher than the selected one (s4), correlation .985
}
