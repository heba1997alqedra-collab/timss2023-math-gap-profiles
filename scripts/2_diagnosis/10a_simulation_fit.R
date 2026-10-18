# ==============================================================================
# Simulation study: can the estimation code recover a KNOWN five-class solution?
#   1. Take the estimated 5-class model as the "truth".
#   2. Generate artificial responses from it for the same students-by-items design
#      (each simulated student answers exactly the items the real student answered).
#   3. Re-estimate the model from random starting values, exactly as in the real analysis,
#      for K = 1, 4, 5 and 6 classes.
# Recovery of the parameters and of the number of classes is summarised in 10b.
# Usage: Rscript 10a_simulation_fit.R <replicate number>      (resumable)
# ==============================================================================
library(parallel)
rep_id <- as.integer(commandArgs(trailingOnly = TRUE)[1])
wd <- Sys.getenv("THESIS_DIR", ".")
simdir <- file.path(wd, sprintf("simulation/rep%d", rep_id)); dir.create(simdir, showWarnings = FALSE, recursive = TRUE)
source(file.path(wd, "R/dommix.R"))
d <- readRDS(file.path(wd, "data/resp_dev.rds"))
truth <- readRDS(file.path(wd, "results/stage2/best_fits.rds"))[["K5"]]

# ---- 1. generate data ---------------------------------------------------------------
simfile <- file.path(simdir, "sim_data.rds")
if (!file.exists(simfile)) {
  set.seed(9000 + rep_id)
  N <- nrow(d$R); I <- ncol(d$R); par <- truth$par
  dom <- as.integer(factor(d$items$domain, levels = colnames(par$delta)))
  two <- d$items$maxpts == 2
  cls <- sample(seq_along(par$pi), N, replace = TRUE, prob = par$pi)
  theta <- rnorm(N)
  eta <- (theta + par$delta[cls, dom]) * rep(par$a, each = N)           # N x I
  z1 <- eta + rep(par$D1, each = N)
  z2 <- 2 * eta + rep(ifelse(two, par$D2, -Inf), each = N)
  den <- 1 + exp(z1) + exp(z2)
  p0 <- 1 / den; p1 <- exp(z1) / den
  u <- matrix(runif(N * I), N, I)
  X <- (u > p0) + (u > p0 + p1)
  X[is.na(d$R)] <- NA                                                   # same booklet / missingness pattern
  dimnames(X) <- dimnames(d$R)
  saveRDS(list(R = X, class = cls, theta = theta, par = par), simfile)
  rm(eta, z1, z2, den, p0, p1, u, X); gc()
}
sim <- readRDS(simfile)
P <- dm_prep(sim$R, d$items$maxpts, d$items$domain)

# ---- 2. estimate, as in the real analysis ------------------------------------------
f1_file <- file.path(simdir, "K1_s1.rds")
if (!file.exists(f1_file)) saveRDS(dm_fit(P, 1, maxit = 600, tol = 1e-3), f1_file)
f1 <- readRDS(f1_file)
tasks <- expand.grid(seed = 1:2, K = c(5, 4, 6))
cl <- makeCluster(4)
clusterExport(cl, c("wd", "simdir", "P", "f1", "tasks", "rep_id"))
invisible(clusterEvalQ(cl, source(file.path(wd, "R/dommix.R"))))
invisible(parLapplyLB(cl, seq_len(nrow(tasks)), function(r) {
  K <- tasks$K[r]; s <- tasks$seed[r]
  out <- file.path(simdir, sprintf("K%d_s%d.rds", K, s))
  if (file.exists(out)) return(out)
  ck <- file.path(simdir, sprintf("ckpt_K%d_s%d.rds", K, s))
  f <- dm_fit(P, K, items = f1$par, seed = 7000 + 100 * rep_id + 10 * K + s, maxit = 600, tol = 0.01, ckpt = ck)
  saveRDS(f, paste0(out, ".tmp")); file.rename(paste0(out, ".tmp"), out); unlink(ck)
  cat(sprintf("%s rep %d done K=%d seed=%d ll=%.2f iter=%d\n", format(Sys.time()), rep_id, K, s, f$ll, f$iter),
      file = file.path(wd, "logs_simulation.txt"), append = TRUE)
  out
}, chunk.size = 1))
stopCluster(cl)
cat(format(Sys.time()), "SIMULATION REP", rep_id, "FINISHED\n", file = file.path(wd, "logs_simulation.txt"), append = TRUE)
