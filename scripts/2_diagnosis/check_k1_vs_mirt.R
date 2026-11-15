# ==============================================================================
# Verification of the custom EM code: with one class it must reproduce the 2PL/GPCM fit of mirt
# Idea: with a single class there are no domain offsets, so the diagnostic model reduces to an
# ordinary unidimensional IRT model (2PL for 0/1 items, GPCM for 0/1/2 items). The mirt package
# estimates exactly that model, so both programs should give the same log-likelihood and items.
# Input : data/resp_dev.rds (01_scoring_merging.R), fits/K1_s1.rds (02a_fit_profile_models.R)
# Saved result of this check: results/ch5/mirt_check.txt         -> Sec. 5.3.1
# ==============================================================================
wd <- Sys.getenv("THESIS_DIR", "."); suppressMessages(library(mirt))   # mirt = established IRT package (Chalmers, 2012)
d <- readRDS(file.path(wd, "data/resp_dev.rds"))                  # development responses: 34,434 students x 213 items
f1 <- readRDS(file.path(wd, "fits/K1_s1.rds"))                    # our own single-class model, estimated with R/dommix.R
names(f1); names(f1$par)                                          # what the saved fit contains (ll = log-likelihood, a = slopes, D1 = intercepts)

# Fit the same model with mirt (takes a few minutes)
m <- mirt(as.data.frame(d$R), 1, itemtype = ifelse(d$items$maxpts == 2, "gpcm", "2PL"), verbose = FALSE)   # 1 dimension; GPCM for 2-point items
cf <- coef(m, simplify = TRUE)$items                              # mirt item parameters: a1 = slope, d = intercept
head(cbind(mirt_a = round(cf[, 1], 3), ours_a = round(f1$par$a, 3)))   # first items side by side: the two columns should match

# Compare the two programs
cat("custom LL:", round(f1$ll, 1), " mirt LL:", round(as.numeric(logLik(m)), 1), " cor(slopes):", round(cor(cf[, 1], f1$par$a), 6),
    " cor(intercepts):", round(cor(cf[, "d"], f1$par$D1, use = "complete"), 6), " max |slope diff|:", round(max(abs(cf[, 1] - f1$par$a)), 4), "\n")
# -> LL -350,931.9 vs -350,931.2; slopes .999997; intercepts .999999; largest slope difference 0.015 (Sec. 5.3.1)
plot(cf[, 1], f1$par$a, xlab = "mirt slope", ylab = "our slope"); abline(0, 1, col = "red")   # points on the red line = identical estimates

# ---- Further information (used in Chapter 4 and for reporting software versions) --------------
cat("slope range:", round(range(f1$par$a), 2), " items:", ncol(d$R), " N:", nrow(d$R), "\n")
print(table(d$items$type, d$items$maxpts)); print(tapply(rowSums(!is.na(d$R)), d$ids$CNT, median)); print(table(d$ids$CNT))   # item types; items per student by country
x <- readRDS(file.path(wd, "data/context.rds")); cat("dropped predictors:", length(x$dropped), " of which S/C:", sum(substr(x$dropped,1,2) %in% c("S_","C_")), "\n"); print(x$dropped)   # the 12 predictors dropped in 04_context_prep.R
for (p in c("mirt","haven","dplyr","readxl","ggplot2","tidyr")) cat(p, as.character(packageVersion(p)), " ")   # package versions (Sec. 4.9)
