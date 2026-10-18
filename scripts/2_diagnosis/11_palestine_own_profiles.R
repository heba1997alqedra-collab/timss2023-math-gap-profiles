# ==============================================================================
# Supplementary transportability check: let Palestine find its own profiles.
# Item parameters stay fixed at the development estimates (so the scale is the same),
# but the class offsets (delta) and class proportions are estimated freely from the
# Palestinian responses, from random starting values. The result is compared with
# (a) the development-phase profiles and (b) the classification obtained by applying
# the development model unchanged (the main external-validation analysis).
# ==============================================================================
wd <- Sys.getenv("THESIS_DIR", ".")
source(file.path(wd, "R/dommix.R"))
resdir <- file.path(wd, "results/stage3"); K <- 5
dev <- readRDS(file.path(wd, "results/stage2/best_fits.rds"))[[paste0("K", K)]]
pv <- readRDS(file.path(wd, "data/resp_pse.rds"))
P <- dm_prep(pv$R, pv$items$maxpts, pv$items$domain)
fits <- lapply(1:6, function(s) dm_fit(P, K, items = dev$par, seed = 4000 + s, maxit = 800, tol = 0.005, fix_items = TRUE))
ll <- sapply(fits, function(f) f$ll); own <- fits[[which.max(ll)]]
cat("log-likelihoods of the 6 starts:", round(ll, 2), "\n")
transferred <- dm_classify(dev, P)                                      # development model applied unchanged
cat("log-likelihood, development model applied unchanged:", round(transferred$ll, 2), " free Palestinian profiles:", round(own$ll, 2),
    " difference:", round(own$ll - transferred$ll, 2), "with", 4 * K - 1, "additional free parameters\n")
perms <- function(n) if (n == 1) matrix(1) else do.call(rbind, lapply(seq_len(n), function(i) cbind(i, perms(n - 1) + (perms(n - 1) >= i))))
pm <- perms(K); p <- pm[which.min(apply(pm, 1, function(q) sum((own$par$delta[q, ] - dev$par$delta)^2))), ]
od <- own$par$delta[p, ]; op <- own$par$pi[p]; opost <- own$post[, p]
tab <- data.frame(class = rep(1:K, times = 4), domain = rep(colnames(dev$par$delta), each = K),
                  development = round(as.vector(dev$par$delta), 3), palestine_own = round(as.vector(od), 3))
write.csv(tab, file.path(resdir, "palestine_own_profiles_delta.csv"), row.names = FALSE)
m1 <- transferred$class; m2 <- max.col(opost, ties.method = "first")
po <- mean(m1 == m2); pe <- sum(prop.table(table(factor(m1, 1:K))) * prop.table(table(factor(m2, 1:K))))
summ <- data.frame(quantity = c("delta: correlation development vs Palestine-own", "delta: mean absolute difference", "delta: largest absolute difference",
                                "same sign of delta (out of 20)", "class proportions: largest absolute difference",
                                "students in the same modal class under both classifications (%)", "Cohen's kappa between the two classifications",
                                "mean correlation of posterior probabilities (per class)", "entropy: development model applied unchanged", "entropy: Palestine-own profiles"),
                   value = round(c(cor(as.vector(od), as.vector(dev$par$delta)), mean(abs(od - dev$par$delta)), max(abs(od - dev$par$delta)),
                                   sum(sign(od) == sign(dev$par$delta)), max(abs(op - dev$par$pi)), 100 * po, (po - pe) / (1 - pe),
                                   mean(diag(cor(opost, transferred$post))), transferred$entropy, own$entropy), 3))
write.csv(summ, file.path(resdir, "palestine_own_profiles_summary.csv"), row.names = FALSE)
print(summ, row.names = FALSE)
cat("\nclass proportions  development:", round(dev$par$pi, 3), "\n               Palestine-own:", round(op, 3), "\n\n")
print(reshape(tab, idvar = "class", timevar = "domain", direction = "wide"), row.names = FALSE)
cat("\nPalestine's average domain profile relative to the development sample (class-weighted mean of delta):\n"); print(round(colSums(od * op), 3))
saveRDS(list(own = own, perm = p), file.path(resdir, "palestine_own_profiles.rds"))
