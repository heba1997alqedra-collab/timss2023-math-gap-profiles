# ==============================================================================
# Stage 2b: Model selection and description of the profile classes
# Input : fits/K*_s*.rds from 02a_fit_profile_models.R
# Output: results/stage2/model_fit_table.csv (Table 5.3), fit_indices.png (Figure 5.1),
#         profiles_K*.csv, country_by_class_K*.csv, profile_plot_K*.png, best_fits.rds
# Running it overwrites these files; to only look at the results, run part 5 at the end.
# ==============================================================================
suppressMessages({ library(dplyr); library(ggplot2); library(tidyr) })
wd <- Sys.getenv("THESIS_DIR", ".")
source(file.path(wd, "R/dommix.R"))
resdir <- file.path(wd, "results/stage2"); dir.create(resdir, showWarnings = FALSE, recursive = TRUE)
d <- readRDS(file.path(wd, "data/resp_dev.rds"))

# ---- 1. Best start for each number of classes ---------------------------------------
files <- list.files(file.path(wd, "fits"), pattern = "^K\\d+_s\\d+\\.rds$", full.names = TRUE)
info <- do.call(rbind, lapply(files, function(f) {
  x <- readRDS(f); data.frame(file = f, K = x$K, ll = x$ll, npar = x$npar, iter = x$iter)
}))
# replication of the best log-likelihood across starts (local maxima check)
rep_tab <- info %>% group_by(K) %>%
  summarise(starts = n(), best_ll = max(ll),
            replicated = sum(abs(ll - max(ll)) < 1), max_iter = max(iter), .groups = "drop")   # starts within 1 point of the best ("Starts at best" in Table 5.3)
best <- info %>% group_by(K) %>% slice_max(ll, n = 1, with_ties = FALSE) %>% ungroup()   # keep the start with the highest log-likelihood

# ---- 2. Fit table: information criteria ----------------------------------------------
fits <- lapply(best$file, function(f) dm_relabel(readRDS(f))); names(fits) <- paste0("K", best$K)   # classes ordered from largest to smallest
fit_tab <- do.call(rbind, lapply(fits, function(f) data.frame(
  K = f$K, LL = round(f$ll, 1), npar = f$npar, AIC = round(f$AIC, 1), BIC = round(f$BIC, 1),
  SABIC = round(f$SABIC, 1), entropy = round(f$entropy, 3),
  smallest_class_pct = round(100 * min(f$par$pi), 1))))
fit_tab <- left_join(fit_tab, rep_tab %>% select(K, starts, replicated), by = "K")
# likelihood-ratio-type comparison with K-1 (descriptive)
fit_tab$dBIC_vs_prev <- c(NA, diff(fit_tab$BIC))                  # change in BIC from K-1 to K (negative = better)
write.csv(fit_tab, file.path(resdir, "model_fit_table.csv"), row.names = FALSE)
print(fit_tab)

# ---- 3. Fit-index plot ----------------------------------------------------------
fl <- fit_tab %>% select(K, AIC, BIC, SABIC) %>% pivot_longer(-K)
g <- ggplot(fl, aes(K, value, colour = name)) + geom_line() + geom_point() +
  facet_wrap(~name, scales = "free_y") + theme_minimal(base_size = 12) +
  labs(x = "Number of classes", y = NULL, title = "Information criteria by number of classes") +
  theme(legend.position = "none")
ggsave(file.path(resdir, "fit_indices.png"), g, width = 9, height = 3.5, dpi = 200)

# ---- 4. Describe every candidate solution (K >= 2) --------------------------------
dom_items <- split(seq_len(ncol(d$R)), d$items$domain)
pct <- sapply(dom_items, function(ix) {                             # observed % correct of each student in each domain
  sc <- rowSums(d$R[, ix, drop = FALSE], na.rm = TRUE)
  mx <- rowSums((!is.na(d$R[, ix, drop = FALSE])) * rep(d$items$maxpts[ix], each = nrow(d$R)))
  ifelse(mx > 0, 100 * sc / mx, NA)
})
overall <- 100 * rowSums(d$R, na.rm = TRUE) / rowSums((!is.na(d$R)) * rep(d$items$maxpts, each = nrow(d$R)))

describe <- function(f) {
  cls <- f$class
  prof <- data.frame(class = seq_len(f$K), pct_sample = round(100 * f$par$pi, 1),   # estimated class size
                     n_modal = as.vector(table(factor(cls, levels = seq_len(f$K)))),   # students assigned by modal assignment
                     round(f$par$delta, 3), mean_theta = round(tapply(f$theta, factor(cls, levels = seq_len(f$K)), mean), 2),
                     mean_pct_correct = round(tapply(overall, factor(cls, levels = seq_len(f$K)), mean), 1),
                     avg_post_prob = round(sapply(seq_len(f$K), function(k) mean(f$post[cls == k, k])), 3),
                     check.names = FALSE)
  names(prof)[4:7] <- paste0("delta_", c("ALG", "DAT", "GEO", "NUM"))
  obs <- aggregate(pct, list(class = cls), mean, na.rm = TRUE)
  obs[, -1] <- round(obs[, -1], 1); names(obs)[-1] <- paste0("pct_", c("ALG", "DAT", "GEO", "NUM"))
  ctry <- round(100 * prop.table(table(d$ids$CNT, factor(cls, levels = seq_len(f$K))), 1), 1)   # % of each country's students in each class
  list(profile = merge(prof, obs, by = "class"), country = ctry)
}

for (nm in names(fits)[sapply(fits, function(f) f$K > 1)]) {
  f <- fits[[nm]]; ds <- describe(f)
  write.csv(ds$profile, file.path(resdir, paste0("profiles_", nm, ".csv")), row.names = FALSE)
  write.csv(as.data.frame.matrix(ds$country), file.path(resdir, paste0("country_by_class_", nm, ".csv")))
  # profile plot: domain offsets (relative strength/weakness, logits on the theta scale)
  pl <- as.data.frame(f$par$delta); pl$class <- factor(paste0("Class ", seq_len(f$K), " (", round(100 * f$par$pi, 1), "%)"))
  pl <- pivot_longer(pl, -class, names_to = "domain", values_to = "delta")
  pl$domain <- factor(pl$domain, levels = c("Number", "Algebra", "Geometry and Measurement", "Data and Probability"),
                      labels = c("Number", "Algebra", "Geometry &\nMeasurement", "Data &\nProbability"))
  g <- ggplot(pl, aes(domain, delta, group = class, colour = class)) +
    geom_hline(yintercept = 0, linetype = 2, colour = "grey50") + geom_line(linewidth = 1) + geom_point(size = 2.5) +
    facet_wrap(~class) + theme_minimal(base_size = 12) + theme(legend.position = "none") +
    labs(x = NULL, y = "Relative domain strength (logits)",
         title = paste0("Mathematics knowledge-gap profiles (", f$K, " classes)"),
         subtitle = "Above 0 = relative strength, below 0 = relative gap, compared with the average student at the same overall level")
  ggsave(file.path(resdir, paste0("profile_plot_", nm, ".png")), g, width = 10, height = 6, dpi = 200)
}
saveRDS(fits, file.path(resdir, "best_fits.rds"))                  # the best solution for every K; later scripts use best_fits$K5
cat("\nSaved results to", resdir, "\n")

# ---- 5. Look at the saved results without re-running (safe) ---------------------------------
if (FALSE) {
  wd <- Sys.getenv("THESIS_DIR", ".")
  ft <- read.csv(file.path(wd, "results/stage2/model_fit_table.csv")); ft   # -> Table 5.3
  ft$K[which.min(ft$BIC)]; ft$K[which.min(ft$SABIC)]; ft$K[which.min(ft$AIC)]   # -> BIC 4, SABIC 5, AIC 6
  round(ft$BIC[1] - ft$BIC[2])                                      # -> BIC fell by 313 from one to two classes
  round(ft$AIC[5] - ft$AIC[6], 1)                                   # -> five vs six classes differ by only 0.6 on AIC
  ft$smallest_class_pct[5:6]                                        # -> smallest class 12.1% (K = 5) vs 9.2% (K = 6)
  pr <- read.csv(file.path(wd, "results/stage2/profiles_K5.csv")); pr   # -> sizes and offsets of the five profiles (Table 5.4)
  pr6 <- read.csv(file.path(wd, "results/stage2/profiles_K6.csv")); pr6[, 1:7]   # the six-class solution: how it splits Class 1
  read.csv(file.path(wd, "results/stage2/country_by_class_K5.csv"), check.names = FALSE)   # modal class shares by country
  browseURL(file.path(wd, "results/stage2/profile_plot_K5.png"))   # opens the profile plot
  browseURL(file.path(wd, "results/ch5/fig5_1_information_criteria.png"))   # opens Figure 5.1 (drawn by 17_ch5_figures.py from model_fit_table.csv)
}
