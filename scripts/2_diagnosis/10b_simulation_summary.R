# ==============================================================================
# Simulation study, summary: recovery of the known five-class solution
# Usage: Rscript 10b_simulation_summary.R <replicate number>
# Output: results/simulation/sim_rep<r>_fit_table.csv, _delta_recovery.csv,
#         _recovery_summary.csv                                     -> Table 5.7, Sec. 5.3.3, 5.3.7
# Running it overwrites these files; to only look at the results, run part 3 at the end.
# ==============================================================================
rep_id <- as.integer(commandArgs(trailingOnly = TRUE)[1])
wd <- Sys.getenv("THESIS_DIR", ".")
simdir <- file.path(wd, sprintf("simulation/rep%d", rep_id))
resdir <- file.path(wd, "results/simulation"); dir.create(resdir, showWarnings = FALSE, recursive = TRUE)
source(file.path(wd, "R/dommix.R"))
sim <- readRDS(file.path(simdir, "sim_data.rds")); tr <- sim$par    # tr = the true parameters

# ---- 1. Which number of classes do the criteria choose? (true answer: 5) -------------
ff <- list.files(simdir, pattern = "^K[0-9]+_s[0-9]+[.]rds$")
Ks <- sort(unique(as.integer(sub("^K([0-9]+)_s.*", "\\1", ff))))
best <- list(); fit_tab <- NULL
for (K in Ks) {
  L <- lapply(file.path(simdir, ff[grepl(paste0("^K", K, "_s"), ff)]), readRDS)
  ll <- sapply(L, function(x) x$ll); b <- L[[which.max(ll)]]; best[[paste0("K", K)]] <- b   # best start for each K
  fit_tab <- rbind(fit_tab, data.frame(K = K, LL = round(b$ll, 1), npar = b$npar, AIC = round(b$AIC, 1), BIC = round(b$BIC, 1),
                                       SABIC = round(b$SABIC, 1), entropy = round(b$entropy, 3), starts = length(L),
                                       starts_within_2LL = sum(abs(ll - b$ll) < 2)))
}
fit_tab$selected_by <- sapply(fit_tab$K, function(k) paste(c("AIC", "BIC", "SABIC")[c(fit_tab$K[which.min(fit_tab$AIC)], fit_tab$K[which.min(fit_tab$BIC)],
                                                                                         fit_tab$K[which.min(fit_tab$SABIC)]) == k], collapse = "+"))   # which criterion picks which K
write.csv(fit_tab, file.path(resdir, sprintf("sim_rep%d_fit_table.csv", rep_id)), row.names = FALSE)
cat("True number of classes: 5\n"); print(fit_tab, row.names = FALSE)

# ---- 2. recovery for the five-class model: align estimated classes to the true ones ----
f <- best[["K5"]]
perms <- function(n) if (n == 1) matrix(1) else do.call(rbind, lapply(seq_len(n), function(i) cbind(i, perms(n - 1) + (perms(n - 1) >= i))))
pm <- perms(5); p <- pm[which.min(apply(pm, 1, function(q) sum((f$par$delta[q, ] - tr$delta)^2))), ]   # match estimated classes to true classes
est_delta <- f$par$delta[p, ]; est_pi <- f$par$pi[p]; post <- f$post[, p]
rec <- data.frame(class = rep(1:5, times = 4), domain = rep(colnames(tr$delta), each = 5),
                  true_delta = round(as.vector(tr$delta), 3), estimated_delta = round(as.vector(est_delta), 3))
rec$difference <- round(rec$estimated_delta - rec$true_delta, 3)
write.csv(rec, file.path(resdir, sprintf("sim_rep%d_delta_recovery.csv", rep_id)), row.names = FALSE)
modal <- max.col(post, ties.method = "first")
summ <- data.frame(
  quantity = c("delta: correlation true vs estimated", "delta: mean absolute difference", "delta: largest absolute difference",
               "class proportions: largest absolute difference", "item discriminations: correlation", "item intercepts: correlation",
               "theta (EAP) vs true theta: correlation", "students assigned to their true class (%)",
               "expected % from posterior probabilities (mean maximum posterior)", "chance level (%)", "entropy (simulated data)",
               "entropy (real data, same model)"),
  value = round(c(cor(as.vector(est_delta), as.vector(tr$delta)), mean(abs(est_delta - tr$delta)), max(abs(est_delta - tr$delta)),
                  max(abs(est_pi - tr$pi)), cor(f$par$a, tr$a), cor(f$par$D1, tr$D1), cor(f$theta, sim$theta),
                  100 * mean(modal == sim$class), 100 * mean(apply(post, 1, max)), 100 * sum(tr$pi^2), f$entropy,   # chance = sum of squared proportions
                  readRDS(file.path(wd, "results/stage2/best_fits.rds"))[["K5"]]$entropy), 3))
write.csv(summ, file.path(resdir, sprintf("sim_rep%d_recovery_summary.csv", rep_id)), row.names = FALSE)
print(summ, row.names = FALSE)
cat("\nClass proportions  true:", round(tr$pi, 3), "\n               estimated:", round(est_pi, 3), "\n\n")
print(reshape(rec[, c("class", "domain", "true_delta", "estimated_delta")], idvar = "class", timevar = "domain", direction = "wide"), row.names = FALSE)

# ---- 3. Look at the saved results of the three replications (safe) -----------------------------
if (FALSE) {
  wd <- Sys.getenv("THESIS_DIR", ".")
  for (r in 1:3) print(read.csv(file.path(wd, sprintf("results/simulation/sim_rep%d_fit_table.csv", r)))[, c("K", "AIC", "BIC", "SABIC", "selected_by")])
  # -> in all three: BIC + SABIC choose 4, AIC chooses the true 5 (Sec. 5.3.3, 5.3.7)
  S <- sapply(1:3, function(r) read.csv(file.path(wd, sprintf("results/simulation/sim_rep%d_recovery_summary.csv", r)))$value)
  rownames(S) <- read.csv(file.path(wd, "results/simulation/sim_rep1_recovery_summary.csv"))$quantity
  round(S, 3)                                                       # -> Table 5.7: offsets .95 to .98, items .98 to .99,
                                                                    #    proportions off by 0.09 to 0.10, 31% to 34% correctly assigned (chance 21%)
  rec <- read.csv(file.path(wd, "results/simulation/sim_rep2_delta_recovery.csv"))
  plot(rec$true_delta, rec$estimated_delta, xlab = "true offset", ylab = "estimated offset"); abline(0, 1, col = "red")   # recovered offsets lie close to the line
}
