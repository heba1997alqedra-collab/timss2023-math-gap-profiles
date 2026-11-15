# ==============================================================================
# Leave-one-country-out (LOCO) stability of the five-class diagnostic model
# For each development country c:
#   1. re-estimate the five-class model on the other four countries, from random
#      starting values (2 starts), item parameters free, exactly as in 02a;
#   2. align the classes to the full-sample solution and compare the domain
#      offsets (delta) and class proportions;
#   3. classify the students of the left-out country with the LOCO model (all
#      parameters fixed) and compare with their classification by the full model.
# Usage: Rscript 12_loco_profiles.R          (resumable; checkpoints every 15 iterations)
# Output: fits/loco/*.rds, results/stage2/loco_profiles_summary.csv, loco_profiles_delta.csv
#         -> Table 5.8, Sec. 5.3.7 (and the .93 for Cote d'Ivoire in Sec. 5.2)
# Runtime: many hours (part 1). Part 3 only reads the saved results.
# ==============================================================================
library(parallel)
wd <- Sys.getenv("THESIS_DIR", "."); K <- 5
outdir <- file.path(wd, "fits/loco"); dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
resdir <- file.path(wd, "results/stage2"); dir.create(resdir, showWarnings = FALSE, recursive = TRUE)
source(file.path(wd, "R/dommix.R"))
d <- readRDS(file.path(wd, "data/resp_dev.rds"))
fits <- readRDS(file.path(wd, "results/stage2/best_fits.rds"))
full <- fits[[paste0("K", K)]]; f1 <- fits[["K1"]]                  # full-sample five-class model and single-class model
cnts <- sort(unique(d$ids$CNT))
min_resp <- 100                                     # items with fewer responses in the 4-country sample are dropped

# ---- 1. Re-estimate without each country (2 starts each) ------------------------------
tasks <- expand.grid(seed = 1:2, cnt = cnts, stringsAsFactors = FALSE)   # 5 countries x 2 starts = 10 fits
cl <- makeCluster(4)
clusterExport(cl, c("wd", "outdir", "d", "f1", "tasks", "K", "min_resp"))
invisible(clusterEvalQ(cl, source(file.path(wd, "R/dommix.R"))))
invisible(parLapplyLB(cl, seq_len(nrow(tasks)), function(r) {
  cc <- tasks$cnt[r]; s <- tasks$seed[r]
  out <- file.path(outdir, sprintf("loco_%s_s%d.rds", cc, s))
  if (file.exists(out)) return(NULL)
  keep_s <- d$ids$CNT != cc                                         # all students except those of country cc
  keep_i <- colSums(!is.na(d$R[keep_s, ])) >= min_resp              # items with enough responses in the other four countries
  P <- dm_prep(d$R[keep_s, keep_i], d$items$maxpts[keep_i], d$items$domain[keep_i])
  it <- list(a = f1$par$a[keep_i], D1 = f1$par$D1[keep_i], D2 = f1$par$D2[keep_i])   # starting values only: items are estimated freely
  ck <- file.path(outdir, sprintf("ckpt_%s_s%d.rds", cc, s))
  f <- dm_fit(P, K, items = it, seed = 600 + 10 * match(cc, sort(unique(d$ids$CNT))) + s,
              maxit = 600, tol = 0.01, ckpt = ck)
  f$keep_items <- keep_i
  saveRDS(f, out); unlink(ck)
  cat(sprintf("%s LOCO without %s seed=%d ll=%.2f iter=%d\n", format(Sys.time()), cc, s, f$ll, f$iter),
      file = file.path(wd, "logs_12_progress.txt"), append = TRUE)
  NULL
}, chunk.size = 1))
stopCluster(cl)

# ---- 2. summarise ----------------------------------------------------------------
perms <- function(n) if (n == 1) matrix(1) else do.call(rbind, lapply(seq_len(n), function(i) cbind(i, perms(n - 1) + (perms(n - 1) >= i))))
pm <- perms(K); dom <- colnames(full$par$delta)
kappa <- function(a, b) { t <- table(factor(a, 1:K), factor(b, 1:K)) / length(a); po <- sum(diag(t)); pe <- sum(rowSums(t) * colSums(t)); (po - pe) / (1 - pe) }   # Cohen's kappa: agreement beyond chance
summ <- NULL; deltas <- NULL
for (cc in cnts) {
  L <- lapply(list.files(outdir, pattern = sprintf("^loco_%s_s[0-9]+[.]rds$", cc), full.names = TRUE), readRDS)
  ll <- sapply(L, function(x) x$ll); f <- L[[which.max(ll)]]        # better of the two starts
  p <- pm[which.min(apply(pm, 1, function(q) sum((f$par$delta[q, ] - full$par$delta)^2))), ]   # align class labels with the full model
  f$par$delta <- f$par$delta[p, , drop = FALSE]; f$par$pi <- f$par$pi[p]
  # classify the left-out country with the LOCO model (all parameters fixed)
  out_s <- d$ids$CNT == cc
  Po <- dm_prep(d$R[out_s, f$keep_items], d$items$maxpts[f$keep_items], d$items$domain[f$keep_items])
  co <- dm_classify(f, Po)                                          # as if the country were new, like Palestine
  summ <- rbind(summ, data.frame(
    left_out = cc, N_fit = sum(!out_s), items_used = sum(f$keep_items), starts = length(L),
    starts_within_2LL = sum(abs(ll - max(ll)) < 2), label_permuted = any(p != seq_len(K)),
    delta_cor = round(cor(as.vector(f$par$delta), as.vector(full$par$delta)), 3),       # similarity of the 20 offsets
    delta_mad = round(mean(abs(f$par$delta - full$par$delta)), 3),
    delta_maxdiff = round(max(abs(f$par$delta - full$par$delta)), 3),
    same_sign_of_20 = sum(sign(f$par$delta) == sign(full$par$delta)),                   # same strength / gap direction
    pi_maxdiff = round(max(abs(f$par$pi - full$par$pi)), 3),
    leftout_same_class_pct = round(100 * mean(co$class == full$class[out_s]), 1),
    leftout_kappa = round(kappa(co$class, full$class[out_s]), 3)))
  deltas <- rbind(deltas, data.frame(left_out = cc, class = rep(1:K, times = length(dom)), domain = rep(dom, each = K),
                                     delta_full = round(as.vector(full$par$delta), 3), delta_loco = round(as.vector(f$par$delta), 3)),
                  data.frame(left_out = cc, class = 1:K, domain = "class proportion",
                             delta_full = round(full$par$pi, 3), delta_loco = round(f$par$pi, 3)))
}
# Save (overwrites the saved tables)
write.csv(summ, file.path(resdir, "loco_profiles_summary.csv"), row.names = FALSE)
write.csv(deltas, file.path(resdir, "loco_profiles_delta.csv"), row.names = FALSE)
print(summ, row.names = FALSE)
cat(format(Sys.time()), "LOCO PROFILES FINISHED\n", file = file.path(wd, "logs_12_progress.txt"), append = TRUE)

# ---- 3. Look at the saved results without re-running (safe) ---------------------------------
if (FALSE) {
  wd <- Sys.getenv("THESIS_DIR", ".")
  lo <- read.csv(file.path(wd, "results/stage2/loco_profiles_summary.csv"))
  lo[, c("left_out", "items_used", "delta_cor", "delta_mad", "same_sign_of_20", "pi_maxdiff", "leftout_kappa")]
  # -> Table 5.8: correlations .73 (IRN) to .98 (UZB), CIV .93; IRN keeps 19 of 20 signs and shifts a proportion by 0.16;
  #    kappa .30 (IRN) to .65 (UZB)
  ld <- read.csv(file.path(wd, "results/stage2/loco_profiles_delta.csv"))
  subset(ld, left_out == "IRN" & domain == "class proportion")      # without Iran: which class proportions move
}
