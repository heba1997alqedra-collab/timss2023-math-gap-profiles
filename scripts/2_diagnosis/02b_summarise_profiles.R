# ==============================================================================
# Stage 2b: Model selection and description of the profile classes
# ==============================================================================
suppressMessages({ library(dplyr); library(ggplot2); library(tidyr) })
wd <- Sys.getenv("THESIS_DIR", ".")
source(file.path(wd, "R/dommix.R"))
resdir <- file.path(wd, "results/stage2"); dir.create(resdir, showWarnings = FALSE, recursive = TRUE)
d <- readRDS(file.path(wd, "data/resp_dev.rds"))

files <- list.files(file.path(wd, "fits"), pattern = "^K\\d+_s\\d+\\.rds$", full.names = TRUE)
info <- do.call(rbind, lapply(files, function(f) {
  x <- readRDS(f); data.frame(file = f, K = x$K, ll = x$ll, npar = x$npar, iter = x$iter)
}))
# replication of the best log-likelihood across starts (local maxima check)
rep_tab <- info %>% group_by(K) %>%
  summarise(starts = n(), best_ll = max(ll),
            replicated = sum(abs(ll - max(ll)) < 1), max_iter = max(iter), .groups = "drop")
best <- info %>% group_by(K) %>% slice_max(ll, n = 1, with_ties = FALSE) %>% ungroup()

fits <- lapply(best$file, function(f) dm_relabel(readRDS(f))); names(fits) <- paste0("K", best$K)
fit_tab <- do.call(rbind, lapply(fits, function(f) data.frame(
  K = f$K, LL = round(f$ll, 1), npar = f$npar, AIC = round(f$AIC, 1), BIC = round(f$BIC, 1),
  SABIC = round(f$SABIC, 1), entropy = round(f$entropy, 3),
  smallest_class_pct = round(100 * min(f$par$pi), 1))))
fit_tab <- left_join(fit_tab, rep_tab %>% select(K, starts, replicated), by = "K")
# likelihood-ratio-type comparison with K-1 (descriptive)
fit_tab$dBIC_vs_prev <- c(NA, diff(fit_tab$BIC))
write.csv(fit_tab, file.path(resdir, "model_fit_table.csv"), row.names = FALSE)
print(fit_tab)

# ---- Fit-index plot ----------------------------------------------------------
fl <- fit_tab %>% select(K, AIC, BIC, SABIC) %>% pivot_longer(-K)
g <- ggplot(fl, aes(K, value, colour = name)) + geom_line() + geom_point() +
  facet_wrap(~name, scales = "free_y") + theme_minimal(base_size = 12) +
  labs(x = "Number of classes", y = NULL, title = "Information criteria by number of classes") +
  theme(legend.position = "none")
ggsave(file.path(resdir, "fit_indices.png"), g, width = 9, height = 3.5, dpi = 200)

# ---- Describe every candidate solution (K >= 2) --------------------------------
dom_items <- split(seq_len(ncol(d$R)), d$items$domain)
pct <- sapply(dom_items, function(ix) {
  sc <- rowSums(d$R[, ix, drop = FALSE], na.rm = TRUE)
  mx <- rowSums((!is.na(d$R[, ix, drop = FALSE])) * rep(d$items$maxpts[ix], each = nrow(d$R)))
  ifelse(mx > 0, 100 * sc / mx, NA)
})
overall <- 100 * rowSums(d$R, na.rm = TRUE) / rowSums((!is.na(d$R)) * rep(d$items$maxpts, each = nrow(d$R)))

describe <- function(f) {
  cls <- f$class
  prof <- data.frame(class = seq_len(f$K), pct_sample = round(100 * f$par$pi, 1),
                     n_modal = as.vector(table(factor(cls, levels = seq_len(f$K)))),
                     round(f$par$delta, 3), mean_theta = round(tapply(f$theta, factor(cls, levels = seq_len(f$K)), mean), 2),
                     mean_pct_correct = round(tapply(overall, factor(cls, levels = seq_len(f$K)), mean), 1),
                     avg_post_prob = round(sapply(seq_len(f$K), function(k) mean(f$post[cls == k, k])), 3),
                     check.names = FALSE)
  names(prof)[4:7] <- paste0("delta_", c("ALG", "DAT", "GEO", "NUM"))
  obs <- aggregate(pct, list(class = cls), mean, na.rm = TRUE)
  obs[, -1] <- round(obs[, -1], 1); names(obs)[-1] <- paste0("pct_", c("ALG", "DAT", "GEO", "NUM"))
  ctry <- round(100 * prop.table(table(d$ids$CNT, factor(cls, levels = seq_len(f$K))), 1), 1)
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
saveRDS(fits, file.path(resdir, "best_fits.rds"))
cat("\nSaved results to", resdir, "\n")
