# ==============================================================================
# Stage 3: Classify Palestinian students with the development-phase model held
#          fixed (no re-estimation) and export class labels for both samples
# Usage: Rscript 03_classify_palestine.R <K>
# Output: results/stage3/entropy_by_sample.csv, class_distribution_dev_vs_pse.csv,
#         palestine_classification.rds; data/classes_dev.csv, data/classes_pse.csv
#         -> Sec. 5.3.5 (Table 5.5) and Sec. 5.6.1
# Running it overwrites these files; to only look at the results, run part 4 at the end.
# ==============================================================================
suppressMessages({ library(dplyr) })
args <- commandArgs(trailingOnly = TRUE)
K <- if (length(args)) as.integer(args[1]) else stop("Give the selected number of classes")
wd <- Sys.getenv("THESIS_DIR", ".")
source(file.path(wd, "R/dommix.R"))
resdir <- file.path(wd, "results/stage3"); dir.create(resdir, showWarnings = FALSE, recursive = TRUE)

# ---- 1. Apply the development model to Palestine -------------------------------------
fits <- readRDS(file.path(wd, "results/stage2/best_fits.rds"))
fit  <- fits[[paste0("K", K)]]                                       # selected five-class model (development phase)
dv <- readRDS(file.path(wd, "data/resp_dev.rds")); pv <- readRDS(file.path(wd, "data/resp_pse.rds"))
stopifnot(identical(colnames(dv$R), colnames(pv$R)))                 # same 213 items in the same order

Pp <- dm_prep(pv$R, pv$items$maxpts, pv$items$domain)
stopifnot(identical(Pp$dom_levels, colnames(fit$par$delta)))         # same domain order
cp <- dm_classify(fit, Pp)                                           # one E-step with all parameters fixed: nothing re-estimated

# ---- 2. Classification certainty (entropy) by sample -----------------------------------
ent <- function(post) { K <- ncol(post); 1 - sum(-post * log(pmax(post, 1e-300))) / (nrow(post) * log(K)) }
ent_dev_cnt <- sapply(split(seq_len(nrow(fit$post)), dv$ids$CNT), function(ix) ent(fit$post[ix, , drop = FALSE]))   # entropy within each country
summ <- data.frame(sample = c(names(ent_dev_cnt), "Development (all)", "Palestine"),
                   N = c(as.vector(table(dv$ids$CNT)[names(ent_dev_cnt)]), nrow(fit$post), nrow(cp$post)),
                   entropy = round(c(ent_dev_cnt, fit$entropy, cp$entropy), 3))
write.csv(summ, file.path(resdir, paste0("entropy_by_sample", if (length(args) > 1) args[2] else "", ".csv")), row.names = FALSE)
print(summ)

# ---- 3. Class sizes by modal assignment and exported labels ------------------------------
dist <- data.frame(class = seq_len(K),
                   dev_pct = round(100 * as.vector(table(factor(fit$class, levels = 1:K))) / length(fit$class), 1),   # % of students assigned to each class
                   pse_pct = round(100 * as.vector(table(factor(cp$class, levels = 1:K))) / length(cp$class), 1),
                   dev_avg_post = round(sapply(1:K, function(k) mean(fit$post[fit$class == k, k])), 3),   # average posterior of the assigned class
                   pse_avg_post = round(sapply(1:K, function(k) mean(cp$post[cp$class == k, k])), 3))
write.csv(dist, file.path(resdir, paste0("class_distribution_dev_vs_pse", if (length(args) > 1) args[2] else "", ".csv")), row.names = FALSE)
print(dist)

out_dev <- data.frame(dv$ids[, c("CNT", "IDCNTRY", "IDSCHOOL", "IDSTUD")], class = fit$class,
                      theta = round(fit$theta, 4), round(fit$post, 4))   # one row per student: modal class, EAP theta, five posteriors
out_pse <- data.frame(pv$ids[, c("CNT", "IDCNTRY", "IDSCHOOL", "IDSTUD")], class = cp$class,
                      theta = round(cp$theta, 4), round(cp$post, 4))
names(out_dev)[-(1:6)] <- names(out_pse)[-(1:6)] <- paste0("post_", 1:K)
# optional 2nd argument: file tag (e.g. "_K3") so alternative solutions do not overwrite the main one
tag <- if (length(args) > 1) args[2] else ""
write.csv(out_dev, file.path(wd, paste0("data/classes_dev", tag, ".csv")), row.names = FALSE)   # used by the predictive stage (soft labels)
write.csv(out_pse, file.path(wd, paste0("data/classes_pse", tag, ".csv")), row.names = FALSE)
saveRDS(cp, file.path(resdir, paste0("palestine_classification", tag, ".rds")))
cat("Mean theta: dev =", round(mean(fit$theta), 3), " PSE =", round(mean(cp$theta), 3), "\n")

# ---- 4. Look at the saved results without re-running (safe) ---------------------------------
if (FALSE) {
  wd <- Sys.getenv("THESIS_DIR", ".")
  read.csv(file.path(wd, "results/stage3/entropy_by_sample.csv"))   # -> entropy .100 overall, .048 (CIV) to .130 (UZB), .115 Palestine (Sec. 5.3.5)
  read.csv(file.path(wd, "results/stage3/class_distribution_dev_vs_pse.csv"))   # -> modal shares 37.9 / 29.9 / 22.8 / 5.0 / 4.5 (Table 5.5)
  cd <- read.csv(file.path(wd, "data/classes_dev.csv")); head(cd)  # the exported labels: class, theta, post_1..post_5
  P <- as.matrix(cd[, grep("^post_", names(cd))])
  mp <- apply(P, 1, max)                                            # posterior probability of each student's most likely class
  round(mean(mp), 2); round(quantile(mp, c(.25, .75)), 2)           # -> .36 (interquartile range .29 to .40)
  round(100 * c(mean(mp > .5), mean(mp > .7)), 1)                   # -> 10.0% above .50 and 1.5% above .70
  round(colMeans(P), 3)                                             # mean posteriors = the estimated proportions .255 ... .121
  # Palestine, classified with the development model held fixed (Sec. 5.6.1)
  cp <- read.csv(file.path(wd, "data/classes_pse.csv")); dim(cp)    # 6,520 Palestinian students
  Pp <- as.matrix(cp[, grep("^post_", names(cp))])
  round(mean(apply(Pp, 1, max)), 2)                                 # -> .38 Palestine (against .36 above) (Sec. 5.6.1)
  round(100 * prop.table(table(cp$class)), 1)                       # -> 37.0 / 30.8 / 21.9 / 5.1 / 5.3 (Sec. 5.6.1)
  round(mean(cp$theta), 2)                                          # -> 0.01: Palestine sits near the pooled average (Sec. 5.6.1)
}
