# ==============================================================================
# Stage 3: Classify Palestinian students with the development-phase model held
#          fixed (no re-estimation) and export class labels for both samples
# Usage: Rscript 03_classify_palestine.R <K>
# ==============================================================================
suppressMessages({ library(dplyr) })
args <- commandArgs(trailingOnly = TRUE)
K <- if (length(args)) as.integer(args[1]) else stop("Give the selected number of classes")
wd <- Sys.getenv("THESIS_DIR", ".")
source(file.path(wd, "R/dommix.R"))
resdir <- file.path(wd, "results/stage3"); dir.create(resdir, showWarnings = FALSE, recursive = TRUE)

fits <- readRDS(file.path(wd, "results/stage2/best_fits.rds"))
fit  <- fits[[paste0("K", K)]]
dv <- readRDS(file.path(wd, "data/resp_dev.rds")); pv <- readRDS(file.path(wd, "data/resp_pse.rds"))
stopifnot(identical(colnames(dv$R), colnames(pv$R)))

Pp <- dm_prep(pv$R, pv$items$maxpts, pv$items$domain)
stopifnot(identical(Pp$dom_levels, colnames(fit$par$delta)))
cp <- dm_classify(fit, Pp)

ent <- function(post) { K <- ncol(post); 1 - sum(-post * log(pmax(post, 1e-300))) / (nrow(post) * log(K)) }
ent_dev_cnt <- sapply(split(seq_len(nrow(fit$post)), dv$ids$CNT), function(ix) ent(fit$post[ix, , drop = FALSE]))
summ <- data.frame(sample = c(names(ent_dev_cnt), "Development (all)", "Palestine"),
                   N = c(as.vector(table(dv$ids$CNT)[names(ent_dev_cnt)]), nrow(fit$post), nrow(cp$post)),
                   entropy = round(c(ent_dev_cnt, fit$entropy, cp$entropy), 3))
write.csv(summ, file.path(resdir, paste0("entropy_by_sample", if (length(args) > 1) args[2] else "", ".csv")), row.names = FALSE)
print(summ)

dist <- data.frame(class = seq_len(K),
                   dev_pct = round(100 * as.vector(table(factor(fit$class, levels = 1:K))) / length(fit$class), 1),
                   pse_pct = round(100 * as.vector(table(factor(cp$class, levels = 1:K))) / length(cp$class), 1),
                   dev_avg_post = round(sapply(1:K, function(k) mean(fit$post[fit$class == k, k])), 3),
                   pse_avg_post = round(sapply(1:K, function(k) mean(cp$post[cp$class == k, k])), 3))
write.csv(dist, file.path(resdir, paste0("class_distribution_dev_vs_pse", if (length(args) > 1) args[2] else "", ".csv")), row.names = FALSE)
print(dist)

out_dev <- data.frame(dv$ids[, c("CNT", "IDCNTRY", "IDSCHOOL", "IDSTUD")], class = fit$class,
                      theta = round(fit$theta, 4), round(fit$post, 4))
out_pse <- data.frame(pv$ids[, c("CNT", "IDCNTRY", "IDSCHOOL", "IDSTUD")], class = cp$class,
                      theta = round(cp$theta, 4), round(cp$post, 4))
names(out_dev)[-(1:6)] <- names(out_pse)[-(1:6)] <- paste0("post_", 1:K)
# optional 2nd argument: file tag (e.g. "_K3") so alternative solutions do not overwrite the main one
tag <- if (length(args) > 1) args[2] else ""
write.csv(out_dev, file.path(wd, paste0("data/classes_dev", tag, ".csv")), row.names = FALSE)
write.csv(out_pse, file.path(wd, paste0("data/classes_pse", tag, ".csv")), row.names = FALSE)
saveRDS(cp, file.path(resdir, paste0("palestine_classification", tag, ".rds")))
cat("Mean theta: dev =", round(mean(fit$theta), 3), " PSE =", round(mean(cp$theta), 3), "\n")
