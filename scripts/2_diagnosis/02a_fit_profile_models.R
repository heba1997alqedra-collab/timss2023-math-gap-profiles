# ==============================================================================
# Stage 2a (v2): Fit the domain-profile mixture model for the K values given on
#   the command line, 4 random starts each, in parallel. Fully resumable:
#   finished fits are skipped and interrupted fits continue from a checkpoint.
# Usage: Rscript 02a_fit_profile_models.R 2        (one K per step)
# Output: fits/K<K>_s<seed>.rds (one file per number of classes and start)
# Runtime: several hours for K = 5 and 6. Do not re-run; use part 2 at the end to inspect.
# ==============================================================================
library(parallel)                                                   # run the four starts at the same time on four cores
Ks <- as.integer(commandArgs(trailingOnly = TRUE))                  # numbers of classes to fit, e.g. 2
wd <- Sys.getenv("THESIS_DIR", ".")
fitdir <- file.path(wd, "fits"); dir.create(fitdir, showWarnings = FALSE)
source(file.path(wd, "R/dommix.R"))                                 # the model functions (dm_prep, dm_fit, ...)
d  <- readRDS(file.path(wd, "data/resp_dev.rds"))
P  <- dm_prep(d$R, d$items$maxpts, d$items$domain)

# ---- 1. Fit the models -----------------------------------------------------------
f1_file <- file.path(fitdir, "K1_s1.rds")
if (!file.exists(f1_file)) saveRDS(dm_fit(P, 1, maxit = 600, tol = 1e-3), f1_file)   # single-class model first (no random start needed)
f1 <- readRDS(f1_file)
Ks <- Ks[Ks > 1]
if (length(Ks)) {
  tasks <- expand.grid(seed = 1:4, K = Ks)                          # four random starts for each K
  cl <- makeCluster(4)
  clusterExport(cl, c("wd", "fitdir", "P", "f1", "tasks"))
  invisible(clusterEvalQ(cl, source(file.path(wd, "R/dommix.R"))))
  invisible(parLapplyLB(cl, seq_len(nrow(tasks)), function(r) {
    K <- tasks$K[r]; s <- tasks$seed[r]
    out <- file.path(fitdir, sprintf("K%d_s%d.rds", K, s))
    if (file.exists(out)) return(out)                               # already finished: skip
    t0 <- Sys.time()
    ck <- file.path(fitdir, sprintf("ckpt_K%d_s%d.rds", K, s))
    f <- dm_fit(P, K, items = f1$par, seed = 100 * K + s, maxit = 600, tol = 0.01, ckpt = ck)   # items start at the single-class estimates; stop at change < 0.01 or 600 iterations (Sec. 4.5.3)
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

# ---- 2. Look at the saved fits without re-running (safe) ---------------------------------
if (FALSE) {
  wd <- Sys.getenv("THESIS_DIR", ".")
  files <- list.files(file.path(wd, "fits"), pattern = "^K\\d+_s\\d+\\.rds$", full.names = TRUE)
  basename(files)                                                   # 1 + 4 x 5 = 21 fits (K = 1 to 6)
  info <- do.call(rbind, lapply(files, function(f) { x <- readRDS(f); data.frame(file = basename(f), K = x$K, ll = round(x$ll, 2), iter = x$iter) }))
  info                                                              # log-likelihood and iterations of every start
  f <- readRDS(file.path(wd, "fits/K5_s4.rds"))                     # the best of the four original five-class starts
  plot(f$ll_hist, type = "l", xlab = "EM iteration", ylab = "log-likelihood")   # EM climbs quickly, then flattens until the change is < 0.01
}
