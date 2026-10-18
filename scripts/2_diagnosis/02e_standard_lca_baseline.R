# ==============================================================================
# Baseline: standard latent class analysis (mirt::mdirt) on the same item
# responses, to document why the extended model is needed. For each class the
# script reports size, mean overall percent correct and percent correct by domain.
# Usage: Rscript 02e_standard_lca_baseline.R <K>
# ==============================================================================
suppressMessages(library(mirt))
K <- as.integer(commandArgs(trailingOnly = TRUE)[1])
wd <- Sys.getenv("THESIS_DIR", ".")
d <- readRDS(file.path(wd, "data/resp_dev.rds"))
t0 <- Sys.time()
m <- mdirt(as.data.frame(d$R), K, itemtype = "lca", verbose = FALSE, technical = list(NCYCLES = 1000), SE = FALSE)
post <- fscores(m)                       # posterior class probabilities
cls <- max.col(post, ties.method = "first")
pc <- function(ix) { r <- d$R[, ix, drop = FALSE]; 100 * rowSums(r, na.rm = TRUE) / pmax(1, rowSums((!is.na(r)) * rep(d$items$maxpts[ix], each = nrow(r)))) }
overall <- pc(seq_len(ncol(d$R)))
dom <- sapply(split(seq_len(ncol(d$R)), d$items$domain), pc)
res <- data.frame(class = seq_len(K), pct_students = round(100 * as.vector(table(factor(cls, levels = seq_len(K)))) / length(cls), 1),
                  overall_pct_correct = round(tapply(overall, factor(cls, levels = seq_len(K)), mean), 1),
                  round(apply(dom, 2, function(x) tapply(x, factor(cls, levels = seq_len(K)), mean, na.rm = TRUE)), 1), check.names = FALSE)
res <- res[order(res$overall_pct_correct), ]
res$range_across_domains <- round(apply(res[, 4:7], 1, function(x) max(x) - min(x)), 1)
ent <- 1 - sum(-post * log(pmax(post, 1e-300))) / (nrow(post) * log(K))
attr(res, "info") <- sprintf("K=%d logLik=%.1f BIC=%.1f entropy=%.3f minutes=%.0f converged=%s", K, as.numeric(logLik(m)), extract.mirt(m, "BIC"), ent,
                             as.numeric(difftime(Sys.time(), t0, units = "mins")), extract.mirt(m, "converged"))
dir.create(file.path(wd, "results/stage2"), showWarnings = FALSE)
write.csv(res, file.path(wd, sprintf("results/stage2/standard_lca_K%d.csv", K)), row.names = FALSE)
cat(attr(res, "info"), "\n", file = file.path(wd, sprintf("results/stage2/standard_lca_K%d_info.txt", K)))
cat(attr(res, "info"), "\n"); print(res, row.names = FALSE)
