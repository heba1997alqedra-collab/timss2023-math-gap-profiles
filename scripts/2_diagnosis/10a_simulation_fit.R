# ==============================================================================
# Simulation study: can the estimation code recover a KNOWN five-class solution?
#   1. Take the estimated 5-class model as the "truth".
#   2. Generate artificial responses from it for the same students-by-items design
#      (each simulated student answers exactly the items the real student answered).
#   3. Re-estimate the model from random starting values, exactly as in the real analysis,
#      for K = 1, 4, 5 and 6 classes.
# Recovery of the parameters and of the number of classes is summarised in 10b.
# Usage: Rscript 10a_simulation_fit.R <replicate number>      (resumable)
# Output: simulation/rep1..rep3/ (simulated data and fits)          -> Sec. 4.5.6, 5.3.7
# Runtime: many hours per replicate. Do not re-run; part 3 looks at a saved replicate.
# ==============================================================================
library(parallel)
rep_id <- as.integer(commandArgs(trailingOnly = TRUE)[1])           # replicate 1, 2 or 3
wd <- Sys.getenv("THESIS_DIR", ".")
simdir <- file.path(wd, sprintf("simulation/rep%d", rep_id)); dir.create(simdir, showWarnings = FALSE, recursive = TRUE)
source(file.path(wd, "R/dommix.R"))
d <- readRDS(file.path(wd, "data/resp_dev.rds"))
truth <- readRDS(file.path(wd, "results/stage2/best_fits.rds"))[["K5"]]   # the selected model, used as the known "truth"

# ---- 1. generate data ---------------------------------------------------------------
simfile <- file.path(simdir, "sim_data.rds")
if (!file.exists(simfile)) {
  set.seed(9000 + rep_id)
  N <- nrow(d$R); I <- ncol(d$R); par <- truth$par
  dom <- as.integer(factor(d$items$domain, levels = colnames(par$delta)))
  two <- d$items$maxpts == 2
  cls <- sample(seq_along(par$pi), N, replace = TRUE, prob = par$pi)   # give every simulated student a true class (with the true proportions)
  theta <- rnorm(N)                                                    # and a true proficiency from N(0, 1)
  eta <- (theta + par$delta[cls, dom]) * rep(par$a, each = N)           # N x I   the model equation: a * (theta + delta)
  z1 <- eta + rep(par$D1, each = N)
  z2 <- 2 * eta + rep(ifelse(two, par$D2, -Inf), each = N)
  den <- 1 + exp(z1) + exp(z2)
  p0 <- 1 / den; p1 <- exp(z1) / den                                    # probabilities of scores 0 and 1
  u <- matrix(runif(N * I), N, I)                                       # a random number per student and item ...
  X <- (u > p0) + (u > p0 + p1)                                         # ... turned into a score 0, 1 or 2 with those probabilities
  X[is.na(d$R)] <- NA                                                   # same booklet / missingness pattern
  dimnames(X) <- dimnames(d$R)
  saveRDS(list(R = X, class = cls, theta = theta, par = par), simfile)  # keep the true classes and theta to check recovery later
  rm(eta, z1, z2, den, p0, p1, u, X); gc()
}
sim <- readRDS(simfile)
P <- dm_prep(sim$R, d$items$maxpts, d$items$domain)

# ---- 2. estimate, as in the real analysis ------------------------------------------
f1_file <- file.path(simdir, "K1_s1.rds")
if (!file.exists(f1_file)) saveRDS(dm_fit(P, 1, maxit = 600, tol = 1e-3), f1_file)
f1 <- readRDS(f1_file)
tasks <- expand.grid(seed = 1:2, K = c(5, 4, 6))                      # two random starts for K = 4, 5, 6
cl <- makeCluster(4)
clusterExport(cl, c("wd", "simdir", "P", "f1", "tasks", "rep_id"))
invisible(clusterEvalQ(cl, source(file.path(wd, "R/dommix.R"))))
invisible(parLapplyLB(cl, seq_len(nrow(tasks)), function(r) {
  K <- tasks$K[r]; s <- tasks$seed[r]
  out <- file.path(simdir, sprintf("K%d_s%d.rds", K, s))
  if (file.exists(out)) return(out)
  ck <- file.path(simdir, sprintf("ckpt_K%d_s%d.rds", K, s))
  f <- dm_fit(P, K, items = f1$par, seed = 7000 + 100 * rep_id + 10 * K + s, maxit = 600, tol = 0.01, ckpt = ck)   # same settings as 02a
  saveRDS(f, paste0(out, ".tmp")); file.rename(paste0(out, ".tmp"), out); unlink(ck)
  cat(sprintf("%s rep %d done K=%d seed=%d ll=%.2f iter=%d\n", format(Sys.time()), rep_id, K, s, f$ll, f$iter),
      file = file.path(wd, "logs_simulation.txt"), append = TRUE)
  out
}, chunk.size = 1))
stopCluster(cl)
cat(format(Sys.time()), "SIMULATION REP", rep_id, "FINISHED\n", file = file.path(wd, "logs_simulation.txt"), append = TRUE)

# ---- 3. Look at one saved replicate without re-running (safe) ----------------------------
if (FALSE) {
  wd <- Sys.getenv("THESIS_DIR", ".")
  sim <- readRDS(file.path(wd, "simulation/rep1/sim_data.rds"))
  dim(sim$R); sim$R[1:3, 1:6]                                       # simulated scores: same size and same NA pattern as the real data
  round(prop.table(table(sim$class)), 3)                            # true classes drawn with the true proportions (.255 ... .121)
  round(sim$par$delta, 2)                                           # the true offsets = the selected model
  list.files(file.path(wd, "simulation/rep1"))                      # the fits: K1, and two starts each for K = 4, 5, 6
}
