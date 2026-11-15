# ==============================================================================
# Supplementary transportability check: let Palestine find its own profiles.
# Item parameters stay fixed at the development estimates (so the scale is the same),
# but the class offsets (delta) and class proportions are estimated freely from the
# Palestinian responses, from random starting values. The result is compared with
# (a) the development-phase profiles and (b) the classification obtained by applying
# the development model unchanged (the main external-validation analysis).
# Output: results/stage3/palestine_own_profiles_delta.csv, palestine_own_profiles_summary.csv,
#         palestine_own_profiles.rds  -> Sec. 5.6.2 (Table 5.17, Figure 5.7)
# Parts 1-2 refit the model six times (slow) and overwrite the files; to follow the results, run part 3 only.
# Numbers reported in the thesis are marked "-> Sec. x.y" in the comments.
# ==============================================================================
wd <- Sys.getenv("THESIS_DIR", ".")
source(file.path(wd, "R/dommix.R"))
resdir <- file.path(wd, "results/stage3"); K <- 5

# ---- 1. Fit Palestine's own profiles (slow) --------------------------------------------------
dev <- readRDS(file.path(wd, "results/stage2/best_fits.rds"))[[paste0("K", K)]]   # the five-class development model
pv <- readRDS(file.path(wd, "data/resp_pse.rds"))                       # Palestinian item responses
P <- dm_prep(pv$R, pv$items$maxpts, pv$items$domain)
fits <- lapply(1:6, function(s) dm_fit(P, K, items = dev$par, seed = 4000 + s, maxit = 800, tol = 0.005, fix_items = TRUE))   # 6 random starts; items fixed, offsets and proportions free
ll <- sapply(fits, function(f) f$ll); own <- fits[[which.max(ll)]]      # keep the start with the highest log-likelihood
cat("log-likelihoods of the 6 starts:", round(ll, 2), "\n")
transferred <- dm_classify(dev, P)                                      # development model applied unchanged
cat("log-likelihood, development model applied unchanged:", round(transferred$ll, 2), " free Palestinian profiles:", round(own$ll, 2),
    " difference:", round(own$ll - transferred$ll, 2), "with", 4 * K - 1, "additional free parameters\n")   # -> gain 33.7 with 19 parameters (Sec. 5.6.2)

# ---- 2. Align the classes and compare ------------------------------------------------------
# class numbers are arbitrary in a new fit: try all 120 orderings and keep the one closest to the development offsets
perms <- function(n) if (n == 1) matrix(1) else do.call(rbind, lapply(seq_len(n), function(i) cbind(i, perms(n - 1) + (perms(n - 1) >= i))))
pm <- perms(K); p <- pm[which.min(apply(pm, 1, function(q) sum((own$par$delta[q, ] - dev$par$delta)^2))), ]
od <- own$par$delta[p, ]; op <- own$par$pi[p]; opost <- own$post[, p]   # Palestinian offsets, proportions and posteriors in the development class order
tab <- data.frame(class = rep(1:K, times = 4), domain = rep(colnames(dev$par$delta), each = K),
                  development = round(as.vector(dev$par$delta), 3), palestine_own = round(as.vector(od), 3))
write.csv(tab, file.path(resdir, "palestine_own_profiles_delta.csv"), row.names = FALSE)   # save line (overwrites) -> Table 5.17, Figure 5.7
m1 <- transferred$class; m2 <- max.col(opost, ties.method = "first")   # each student's class under the two classifications
po <- mean(m1 == m2); pe <- sum(prop.table(table(factor(m1, 1:K))) * prop.table(table(factor(m2, 1:K))))   # observed and chance agreement -> kappa
summ <- data.frame(quantity = c("delta: correlation development vs Palestine-own", "delta: mean absolute difference", "delta: largest absolute difference",
                                "same sign of delta (out of 20)", "class proportions: largest absolute difference",
                                "students in the same modal class under both classifications (%)", "Cohen's kappa between the two classifications",
                                "mean correlation of posterior probabilities (per class)", "entropy: development model applied unchanged", "entropy: Palestine-own profiles"),
                   value = round(c(cor(as.vector(od), as.vector(dev$par$delta)), mean(abs(od - dev$par$delta)), max(abs(od - dev$par$delta)),
                                   sum(sign(od) == sign(dev$par$delta)), max(abs(op - dev$par$pi)), 100 * po, (po - pe) / (1 - pe),
                                   mean(diag(cor(opost, transferred$post))), transferred$entropy, own$entropy), 3))
write.csv(summ, file.path(resdir, "palestine_own_profiles_summary.csv"), row.names = FALSE)   # save line (overwrites)
print(summ, row.names = FALSE)
cat("\nclass proportions  development:", round(dev$par$pi, 3), "\n               Palestine-own:", round(op, 3), "\n\n")
print(reshape(tab, idvar = "class", timevar = "domain", direction = "wide"), row.names = FALSE)
cat("\nPalestine's average domain profile relative to the development sample (class-weighted mean of delta):\n"); print(round(colSums(od * op), 3))
saveRDS(list(own = own, perm = p), file.path(resdir, "palestine_own_profiles.rds"))   # save line (overwrites)

# ---- 3. Look at the saved results without re-running (safe, seconds) ----------------------------
if (FALSE) {
  wd <- Sys.getenv("THESIS_DIR", ".")
  s <- read.csv(file.path(wd, "results/stage3/palestine_own_profiles_summary.csv")); s
  # -> r .65; mean absolute difference 0.17; 16 of 20 same sign; 42.9% same class; kappa .22 (Sec. 5.6.2, Table 5.18)
  d <- read.csv(file.path(wd, "results/stage3/palestine_own_profiles_delta.csv"))
  reshape(d, idvar = "class", timevar = "domain", direction = "wide")   # -> Table 5.17: Dev. / Pal. offsets (e.g. Class 4 Algebra -0.46 / -0.05)
  o <- readRDS(file.path(wd, "results/stage3/palestine_own_profiles.rds"))
  od <- o$own$par$delta[o$perm, ]; op <- o$own$par$pi[o$perm]
  round(op, 3)                                                       # -> Palestinian proportions .323 / .194 / .085 / .247 / .150 (Table 5.17)
  round(colSums(od * op), 2)                                         # -> average Palestinian profile: -0.05 (Geometry) to 0.04 (Algebra; Data is 0.035, shown as .03) (Sec. 5.6.2)
  cp <- readRDS(file.path(wd, "results/stage3/palestine_classification.rds"))   # development model applied unchanged (from 03)
  g <- o$own$ll - cp$ll; round(g, 1)                                 # -> log-likelihood gain 33.7 (Sec. 5.6.2)
  round(c(AIC = 2 * g - 2 * 19, BIC = 19 * log(6520) - 2 * g), 1)    # -> AIC favours own profiles by 29.4; BIC favours development profiles by 99.5
}
