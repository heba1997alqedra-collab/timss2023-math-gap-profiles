# ==============================================================================
# Baseline: standard latent class analysis (mirt::mdirt) on the same item
# responses, to document why the extended model is needed. For each class the
# script reports size, mean overall percent correct and percent correct by domain.
# Usage: Rscript 02e_standard_lca_baseline.R <K>
# Output: results/stage2/standard_lca_K5.csv and _info.txt     -> Table 5.2, Sec. 5.3.2
# Runtime: about 8 minutes for K = 5. To only look at the saved result, run part 3 at the end.
# ==============================================================================
suppressMessages(library(mirt))
K <- as.integer(commandArgs(trailingOnly = TRUE)[1])                # number of classes, given on the command line (5)
if (is.na(K)) K <- 5                                                # when run line by line in RStudio
wd <- Sys.getenv("THESIS_DIR", ".")
d <- readRDS(file.path(wd, "data/resp_dev.rds"))                    # development responses (01_scoring_merging.R)

# ---- 1. Fit the standard LCA: classes only, no continuous theta, no domain structure ----
t0 <- Sys.time()
m <- mdirt(as.data.frame(d$R), K, itemtype = "lca", verbose = FALSE, technical = list(NCYCLES = 1000), SE = FALSE)
post <- fscores(m)                       # posterior class probabilities
cls <- max.col(post, ties.method = "first")                         # modal class of each student

# ---- 2. Describe the classes: percent correct overall and in each domain ---------------
pc <- function(ix) { r <- d$R[, ix, drop = FALSE]; 100 * rowSums(r, na.rm = TRUE) / pmax(1, rowSums((!is.na(r)) * rep(d$items$maxpts[ix], each = nrow(r)))) }   # % of score points on items ix
overall <- pc(seq_len(ncol(d$R)))                                   # overall % correct of each student
dom <- sapply(split(seq_len(ncol(d$R)), d$items$domain), pc)        # % correct in each of the four domains
res <- data.frame(class = seq_len(K), pct_students = round(100 * as.vector(table(factor(cls, levels = seq_len(K)))) / length(cls), 1),
                  overall_pct_correct = round(tapply(overall, factor(cls, levels = seq_len(K)), mean), 1),
                  round(apply(dom, 2, function(x) tapply(x, factor(cls, levels = seq_len(K)), mean, na.rm = TRUE)), 1), check.names = FALSE)
res <- res[order(res$overall_pct_correct), ]                        # order classes from lowest to highest
res$range_across_domains <- round(apply(res[, 4:7], 1, function(x) max(x) - min(x)), 1)   # gap between the best and worst domain of a class
ent <- 1 - sum(-post * log(pmax(post, 1e-300))) / (nrow(post) * log(K))   # entropy (compare with .100 of the main model)
attr(res, "info") <- sprintf("K=%d logLik=%.1f BIC=%.1f entropy=%.3f minutes=%.0f converged=%s", K, as.numeric(logLik(m)), extract.mirt(m, "BIC"), ent,
                             as.numeric(difftime(Sys.time(), t0, units = "mins")), extract.mirt(m, "converged"))
# Save (overwrites the saved result)
dir.create(file.path(wd, "results/stage2"), showWarnings = FALSE)
write.csv(res, file.path(wd, sprintf("results/stage2/standard_lca_K%d.csv", K)), row.names = FALSE)
cat(attr(res, "info"), "\n", file = file.path(wd, sprintf("results/stage2/standard_lca_K%d_info.txt", K)))
cat(attr(res, "info"), "\n"); print(res, row.names = FALSE)

# ---- 3. Look at the saved result without re-running (safe) --------------------------------
if (FALSE) {
  wd <- Sys.getenv("THESIS_DIR", ".")
  read.csv(file.path(wd, "results/stage2/standard_lca_K5.csv"), check.names = FALSE)   # -> Table 5.2: 9.6% to 71.5% correct; domain ranges 4.0 to 13.5
  readLines(file.path(wd, "results/stage2/standard_lca_K5_info.txt"))                   # -> entropy .71 (Sec. 5.3.5)
}
