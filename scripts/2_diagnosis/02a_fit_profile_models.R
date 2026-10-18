# ==============================================================================
# Stage 2a (v2): Fit the domain-profile mixture model for the K values given on
#   the command line, 4 random starts each, in parallel. Fully resumable:
#   finished fits are skipped and interrupted fits continue from a checkpoint.
# Usage: Rscript 02a_fit_profile_models.R 2        (one K per step)
# ==============================================================================
library(parallel)
Ks <- as.integer(commandArgs(trailingOnly = TRUE))
wd <- Sys.getenv("THESIS_DIR", ".")
fitdir <- file.path(wd, "fits"); dir.create(fitdir, showWarnings = FALSE)
source(file.path(wd, "R/dommix.R"))
d  <- readRDS(file.path(wd, "data/resp_dev.rds"))
P  <- dm_prep(d$R, d$items$maxpts, d$items$domain)

f1_file <- file.path(fitdir, "K1_s1.rds")
if (!file.exists(f1_file)) saveRDS(dm_fit(P, 1, maxit = 600, tol = 1e-3), f1_file)
f1 <- readRDS(f1_file)
Ks <- Ks[Ks > 1]
if (length(Ks)) {
  tasks <- expand.grid(seed = 1:4, K = Ks)
  cl <- makeCluster(4)
  clusterExport(cl, c("wd", "fitdir", "P", "f1", "tasks"))
  invisible(clusterEvalQ(cl, source(file.path(wd, "R/dommix.R"))))
  invisible(parLapplyLB(cl, seq_len(nrow(tasks)), function(r) {
    K <- tasks$K[r]; s <- tasks$seed[r]
    out <- file.path(fitdir, sprintf("K%d_s%d.rds", K, s))
    if (file.exists(out)) return(out)
    t0 <- Sys.time()
    ck <- file.path(fitdir, sprintf("ckpt_K%d_s%d.rds", K, s))
    f <- dm_fit(P, K, items = f1$par, seed = 100 * K + s, maxit = 600, tol = 0.01, ckpt = ck)
    f$runtime_min <- as.numeric(difftime(Sys.time(), t0, units = "mins"))
    saveRDS(f, out); unlink(ck)
    cat(sprintf("%s done K=%d seed=%d ll=%.2f iter=%d (%.1f min this session)\n", format(Sys.time()), K, s, f$ll, f$iter, f$runtime_min),
        file = file.path(wd, "logs_02a_progress.txt"), append = TRUE)
    out
  }, chunk.size = 1))
  stopCluster(cl)
}
cat(format(Sys.time()), "STEP FINISHED for K =", paste(c(1, Ks), collapse = ","), "\n",
    file = file.path(wd, "logs_02a_progress.txt"), append = TRUE)
