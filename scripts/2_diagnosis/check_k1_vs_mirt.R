# Verification of the custom EM code: with one class it must reproduce the 2PL/GPCM fit of mirt
wd <- Sys.getenv("THESIS_DIR", "."); suppressMessages(library(mirt))
d <- readRDS(file.path(wd, "data/resp_dev.rds")); f1 <- readRDS(file.path(wd, "fits/K1_s1.rds"))
m <- mirt(as.data.frame(d$R), 1, itemtype = ifelse(d$items$maxpts == 2, "gpcm", "2PL"), verbose = FALSE)
cf <- coef(m, simplify = TRUE)$items
cat("custom LL:", round(f1$ll, 1), " mirt LL:", round(as.numeric(logLik(m)), 1), " cor(slopes):", round(cor(cf[, 1], f1$par$a), 6),
    " cor(intercepts):", round(cor(cf[, "d"], f1$par$D1, use = "complete"), 6), " max |slope diff|:", round(max(abs(cf[, 1] - f1$par$a)), 4), "\n")
cat("slope range:", round(range(f1$par$a), 2), " items:", ncol(d$R), " N:", nrow(d$R), "\n")
print(table(d$items$type, d$items$maxpts)); print(tapply(rowSums(!is.na(d$R)), d$ids$CNT, median)); print(table(d$ids$CNT))
x <- readRDS(file.path(wd, "data/context.rds")); cat("dropped predictors:", length(x$dropped), " of which S/C:", sum(substr(x$dropped,1,2) %in% c("S_","C_")), "\n"); print(x$dropped)
for (p in c("mirt","haven","dplyr","readxl","ggplot2","tidyr")) cat(p, as.character(packageVersion(p)), " ")
