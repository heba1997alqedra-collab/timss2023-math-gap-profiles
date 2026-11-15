# ==============================================================================
# Differential item functioning (DIF) between the paper and digital versions
# For every item common to both modes and scored 0/1, logistic-regression DIF
# (Swaminathan & Rogers, 1990) with overall proficiency as the matching variable:
#   M0: y ~ theta     M1: y ~ theta + group     M2: y ~ theta * group
# Effect size: change in Nagelkerke R2 from M0 to M2, classified as negligible
# (< .035), moderate (.035-.070) or large (> .070) (Jodoin & Gierl, 2001), with
# p < .01 for the 2-df likelihood-ratio test.
# Because mode coincides with country (paper = Iran, Cote d'Ivoire), the same
# analysis is run for two contrasts that do NOT involve a change of mode, as a
# reference for ordinary between-country DIF: Jordan vs Morocco (both digital)
# and Iran vs Cote d'Ivoire (both paper).
# Usage: Rscript 15_mode_dif.R
# Output: results/stage2/mode_dif_items.csv, mode_dif_summary.csv, mode_dif_by_domain.csv
#         -> Table 5.9, Sec. 5.3.7
# Parts 1-2 run in about a minute; skip the write.csv lines to keep the saved files. Part 4 only reads them.
# ==============================================================================
wd <- Sys.getenv("THESIS_DIR", ".")
d <- readRDS(file.path(wd, "data/resp_dev.rds"))
theta <- readRDS(file.path(wd, "results/stage2/best_fits.rds"))[["K1"]]$theta   # overall proficiency from the single-class model = matching variable
stopifnot(length(theta) == nrow(d$R))
cnt <- d$ids$CNT
items <- which(d$items$source == "digital+paper" & d$items$maxpts == 1)   # items that exist in both modes, scored 0/1
cat("Common items:", sum(d$items$source == "digital+paper"), " of which scored 0/1:", length(items), "\n")   # -> 103 common, 97 scored 0/1

# ---- 1. DIF test for one item ------------------------------------------------------------
nagel <- function(ll, ll0, n) { cs <- 1 - exp((2 / n) * (ll0 - ll)); cs / (1 - exp((2 / n) * ll0)) }   # Nagelkerke R2 from log-likelihoods
dif_one <- function(j, g1, g2, label) {
  keep <- !is.na(d$R[, j]) & cnt %in% c(g1, g2)                       # students of the two groups who answered item j
  y <- d$R[keep, j]; th <- theta[keep]; g <- as.integer(cnt[keep] %in% g2)   # g = 1 for the second group (e.g. paper)
  if (length(unique(y)) < 2 || min(table(g)) < 100) return(NULL)     # skip items with too few responses in a group
  m00 <- glm(y ~ 1, family = binomial); m0 <- glm(y ~ th, family = binomial)   # M0: only proficiency explains the answer
  m1 <- glm(y ~ th + g, family = binomial); m2 <- glm(y ~ th * g, family = binomial)   # M1: + group (uniform DIF); M2: + interaction (non-uniform DIF)
  n <- length(y); l00 <- as.numeric(logLik(m00))
  r0 <- nagel(as.numeric(logLik(m0)), l00, n); r1 <- nagel(as.numeric(logLik(m1)), l00, n); r2 <- nagel(as.numeric(logLik(m2)), l00, n)
  p2 <- pchisq(2 * (as.numeric(logLik(m2)) - as.numeric(logLik(m0))), 2, lower.tail = FALSE)   # likelihood-ratio test M2 vs M0
  data.frame(contrast = label, item = d$items$item[j], domain = d$items$domain[j], n = n,
             uniform_logodds = unname(coef(m1)["g"]), dR2_uniform = r1 - r0, dR2_total = r2 - r0, p_total = p2)   # dR2_total = DIF effect size
}

# ---- 2. Three contrasts: the mode contrast and two reference contrasts --------------------------
contrasts <- list(
  list(c("JOR", "MAR", "UZB"), c("IRN", "CIV"), "paper vs digital (mode)"),
  list("JOR", "MAR", "Jordan vs Morocco (both digital)"),
  list("IRN", "CIV", "Iran vs Cote d'Ivoire (both paper)"))
res <- do.call(rbind, lapply(contrasts, function(cc) do.call(rbind, lapply(items, dif_one, cc[[1]], cc[[2]], cc[[3]]))))
res$level <- ifelse(res$p_total >= 0.01 | res$dR2_total < 0.035, "negligible (A)",
                    ifelse(res$dR2_total <= 0.070, "moderate (B)", "large (C)"))   # Jodoin & Gierl (2001) categories
dir.create(file.path(wd, "results/stage2"), showWarnings = FALSE)
write.csv(transform(res, uniform_logodds = round(uniform_logodds, 3), dR2_uniform = round(dR2_uniform, 4),
                    dR2_total = round(dR2_total, 4), p_total = signif(p_total, 3)),
          file.path(wd, "results/stage2/mode_dif_items.csv"), row.names = FALSE)   # overwrites the saved file

summ <- do.call(rbind, lapply(split(res, res$contrast), function(x) data.frame(
  contrast = x$contrast[1], items = nrow(x),
  negligible = sum(x$level == "negligible (A)"), moderate = sum(x$level == "moderate (B)"), large = sum(x$level == "large (C)"),
  median_dR2 = round(median(x$dR2_total), 4), max_dR2 = round(max(x$dR2_total), 4),
  mean_abs_logodds = round(mean(abs(x$uniform_logodds), na.rm = TRUE), 3))))
write.csv(summ, file.path(wd, "results/stage2/mode_dif_summary.csv"), row.names = FALSE)   # overwrites the saved file
cat("\nDIF summary by contrast\n"); print(summ, row.names = FALSE)

# ---- 3. does uniform DIF concentrate in a content domain? (mean signed log-odds difference, group 2 minus group 1)
dom <- aggregate(uniform_logodds ~ contrast + domain, data = res, FUN = function(v) round(mean(v, na.rm = TRUE), 3))
dom_c <- reshape(dom, idvar = "contrast", timevar = "domain", direction = "wide")
write.csv(dom_c, file.path(wd, "results/stage2/mode_dif_by_domain.csv"), row.names = FALSE)   # overwrites the saved file
cat("\nMean signed uniform DIF (log-odds) by domain; for the mode contrast, positive = easier on paper\n"); print(dom_c, row.names = FALSE)

# ---- 4. Look at the saved results without re-running (safe) ---------------------------------
if (FALSE) {
  wd <- Sys.getenv("THESIS_DIR", ".")
  read.csv(file.path(wd, "results/stage2/mode_dif_summary.csv"))    # -> Table 5.9: mode 88 / 7 / 2; JOR vs MAR 82 / 10 / 3; IRN vs CIV 96 / 1 / 0;
                                                                    #    median dR2 .0087 (mode) and .0084 (JOR vs MAR)
  read.csv(file.path(wd, "results/stage2/mode_dif_by_domain.csv"), check.names = FALSE)   # no domain is systematically easier on paper
  di <- read.csv(file.path(wd, "results/stage2/mode_dif_items.csv"))
  subset(di, contrast == "paper vs digital (mode)" & level != "negligible (A)")   # the 9 items with moderate or large mode DIF
}
