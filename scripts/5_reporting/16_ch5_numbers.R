# ==============================================================================
# Figures needed for Chapter 5 that were not saved by earlier steps
#   1. response-code rates per country (omitted, not reached) among administered items
#   2. scoring check: proportion of score points vs first plausible value (BSMMAT01)
#   3. item statistics and availability in Palestine
#   4. missingness and range of the contextual predictors
#   5. estimated proficiency (EAP) by class, development and Palestine
#   6. sensitivity: profiles with omitted responses scored as incorrect (earlier run) vs final
#   7. verification against mirt (single-class model)
# Usage: Rscript 16_ch5_numbers.R      Output: results/ch5/*.csv and ch5_numbers.txt
# Numbers reported in the thesis are marked "-> Sec. x.y" in the comments.
# ==============================================================================
suppressMessages({ library(dplyr) })
wd <- Sys.getenv("THESIS_DIR", ".")
datadir <- paste0(Sys.getenv("TIMSS_DIR"), "/2_Data Files/R Data/")   # raw TIMSS files (response codes are still there)
out <- file.path(wd, "results/ch5"); dir.create(out, showWarnings = FALSE, recursive = TRUE)
sink(file.path(out, "ch5_numbers.txt"), split = TRUE)                       # copies all printed output to ch5_numbers.txt (overwrites it)
items <- read.csv(file.path(wd, "data/item_pool.csv"), stringsAsFactors = FALSE)        # item pool from 01_scoring_merging.R
link  <- read.csv(file.path(wd, "data/paper_digital_link.csv"), stringsAsFactors = FALSE)
link  <- link[link$digital_item %in% items$item, ]
cols  <- unique(c(items$item, link$paper_item))                             # all item columns to look for: digital and paper versions
dev <- readRDS(file.path(wd, "data/resp_dev.rds")); pse <- readRDS(file.path(wd, "data/resp_pse.rds"))   # scored response matrices
load1 <- function(f) { e <- new.env(); load(paste0(datadir, f), envir = e); get(ls(e)[1], e) }          # load one TIMSS file

# ---- 1 + 2. response codes and scoring check -------------------------------------------------
codes <- NULL; pvchk <- NULL                                                # result tables, one row per country
for (cc in c("jor", "mar", "irn", "uzb", "civ", "pse")) {
  a <- load1(paste0("bsa", cc, "m8.rdata"))                                 # raw achievement file with the original response codes
  ids <- as.numeric(unclass(a$IDSTUD))
  keep_ids <- if (cc == "pse") pse$ids$IDSTUD else dev$ids$IDSTUD[dev$ids$CNT == toupper(cc)]
  rows <- ids %in% keep_ids                                                 # only students of the analytic sample
  adm <- om <- nr <- 0                                                      # counters: administered, omitted, not reached
  for (it in intersect(cols, names(a))) {
    v <- a[[it]]; labs <- attr(v, "labels"); x <- as.numeric(unclass(v))[rows]
    mc_or_prescored <- (!is.null(labs) && any(grepl("\\*$", names(labs)))) || all(x[!is.na(x)] %in% c(0:2, 6, 9))   # one-digit codes?
    adm <- adm + sum(!is.na(x))                                             # administered = any code (item was in the booklet)
    if (mc_or_prescored) { om <- om + sum(x %in% 9); nr <- nr + sum(x %in% 6) } else { om <- om + sum(x %in% 99); nr <- nr + sum(x %in% 96) }   # 9/99 omitted, 6/96 not reached
  }
  codes <- rbind(codes, data.frame(country = toupper(cc), students = sum(rows), administered_responses = adm,
                                   omitted_pct = round(100 * om / adm, 1), not_reached_pct = round(100 * nr / adm, 1)))
  g <- load1(paste0("bsg", cc, "m8.rdata"))                                 # student file: holds the plausible values
  pv <- data.frame(IDSTUD = as.numeric(unclass(g$IDSTUD)), PV1 = as.numeric(unclass(g$BSMMAT01)))   # first plausible value in mathematics
  R <- if (cc == "pse") pse$R else dev$R[dev$ids$CNT == toupper(cc), ]
  sid <- if (cc == "pse") pse$ids$IDSTUD else dev$ids$IDSTUD[dev$ids$CNT == toupper(cc)]
  mx <- matrix(items$maxpts, nrow(R), ncol(R), byrow = TRUE); mx[is.na(R)] <- NA   # maximum points of the items each student answered
  prop <- rowSums(R, na.rm = TRUE) / rowSums(mx, na.rm = TRUE)              # each student's proportion of score points obtained
  m <- merge(data.frame(IDSTUD = sid, prop = prop), pv, by = "IDSTUD")
  pvchk <- rbind(pvchk, data.frame(country = toupper(cc), N = nrow(m), r_prop_PV1 = round(cor(m$prop, m$PV1, use = "complete"), 3)))   # our scoring vs official score
}
cat("\n1. Response codes among administered mathematics items (analytic sample)\n"); print(codes, row.names = FALSE)   # -> Table 5.1
cat("\n2. Correlation of the proportion of score points obtained with the first plausible value\n"); print(pvchk, row.names = FALSE)   # -> .78 .73 .81 .80 .35 .78 (Sec. 5.2)
write.csv(codes, file.path(out, "response_codes_by_country.csv"), row.names = FALSE)    # overwrites the saved table
write.csv(pvchk, file.path(out, "scoring_check_pv1.csv"), row.names = FALSE)

# ---- 2b. Cote d'Ivoire: further checks reported in Section 5.2 ---------------------------------
civ <- dev$ids$CNT == "CIV"; Rc <- dev$R[civ, ]                             # Cote d'Ivoire students only
mxc <- matrix(items$maxpts, nrow(Rc), ncol(Rc), byrow = TRUE); mxc[is.na(Rc)] <- NA
pc <- rowSums(Rc, na.rm = TRUE) / rowSums(mxc, na.rm = TRUE)
g <- load1("bsgcivm8.rdata")                                             # Cote d'Ivoire student file (plausible values)
pvc <- as.numeric(unclass(g$BSMMAT01))[match(dev$ids$IDSTUD[civ], as.numeric(unclass(g$IDSTUD)))]
n15 <- rowSums(!is.na(Rc)) >= 15
round(cor(pc[n15], pvc[n15], use = "complete"), 2)                          # students with at least 15 answered items -> .36
round(100 * mean(rowSums(Rc, na.rm = TRUE) == 0), 1)                        # students with no score point -> 12.9%
old <- file.path(Sys.getenv("OMITTED_AS_INCORRECT_DIR", "sensitivity"), "")     # earlier run in which omitted responses were scored as incorrect
od <- readRDS(paste0(old, "data/resp_dev.rds")); oi <- read.csv(paste0(old, "data/item_pool.csv"))
oc <- od$ids$CNT == "CIV"; Ro <- od$R[oc, ]
mxo <- matrix(oi$maxpts, nrow(Ro), ncol(Ro), byrow = TRUE); mxo[is.na(Ro)] <- NA
round(cor(rowSums(Ro, na.rm = TRUE) / rowSums(mxo, na.rm = TRUE),
          as.numeric(unclass(g$BSMMAT01))[match(od$ids$IDSTUD[oc], as.numeric(unclass(g$IDSTUD)))], use = "complete"), 2)   # -> .40

# ---- 3. item statistics (same figures as part 8 of 01_scoring_merging.R) -----------------------
cat("\n3. Item statistics (proportion of maximum score, development sample)\n")
cat("   items:", nrow(items), " p range:", round(min(items$p_dev), 3), "-", round(max(items$p_dev), 3),
    " median p:", round(median(items$p_dev), 3), "\n")
cat("   items with p < .05:", sum(items$p_dev < .05), " p > .95:", sum(items$p_dev > .95), "\n")
cat("   responses per item, development: min", min(items$n_dev), " median", median(items$n_dev), "\n")
cat("   items administered in Palestine:", sum(items$n_pse > 0), "of", nrow(items),
    " (by source:", paste(names(table(items$source[items$n_pse > 0])), table(items$source[items$n_pse > 0]), collapse = ", "), ")\n")
cat("   mean p by domain, development:\n"); print(round(tapply(items$p_dev, items$domain, mean), 3))
cat("   mean p by country (all items answered):\n"); print(round(colMeans(items[, c("p_jor", "p_mar", "p_irn", "p_uzb", "p_civ", "p_pse")], na.rm = TRUE), 3))

# ---- 4. contextual predictors (same figures as part 6 of 04_context_prep.R) --------------------
pinfo <- read.csv(file.path(wd, "data/predictor_info.csv"), stringsAsFactors = FALSE)
pinfo <- pinfo[pinfo$level %in% c("S", "C"), ]                              # main model: student and school predictors
cat("\n4. Contextual predictors:", nrow(pinfo), "(S:", sum(pinfo$level == "S"), " C:", sum(pinfo$level == "C"), ")\n")
for (s in c("miss_dev", "miss_pse")) cat("   ", s, ": median", round(100 * median(pinfo[[s]]), 1), "%  max", round(100 * max(pinfo[[s]]), 1),
                                        "%  >20%:", sum(pinfo[[s]] > .2), " >40%:", sum(pinfo[[s]] > .4), "\n")
ctx <- read.csv(file.path(wd, "data/context_dev.csv")); ctp <- read.csv(file.path(wd, "data/context_pse.csv"))
scl <- intersect(pinfo$var, names(ctx))
scl <- scl[sapply(ctx[scl], function(v) length(unique(na.omit(v))) > 20) & !grepl("^C_BCBG0[1-9]|^C_BCBG1[0-9]", scl)]   # scale scores, not counts
# note: this rule also picks up age (S_BSDAGE) and instructional hours (C_BCDGTIHY); the twelve composite scales are the others
rng <- t(sapply(scl, function(v) c(min_dev = min(ctx[[v]], na.rm = TRUE), max_dev = max(ctx[[v]], na.rm = TRUE),
                                   min_pse = min(ctp[[v]], na.rm = TRUE), max_pse = max(ctp[[v]], na.rm = TRUE))))
cat("   continuous scale scores:", length(scl), " overall range dev:", round(min(rng[, 1]), 2), "to", round(max(rng[, 2]), 2),
    " PSE:", round(min(rng[, 3]), 2), "to", round(max(rng[, 4]), 2), "\n")
write.csv(round(rng, 2), file.path(out, "scale_score_ranges.csv"))

# ---- 5. proficiency by class -------------------------------------------------------------------
cd <- read.csv(file.path(wd, "data/classes_dev.csv")); cp <- read.csv(file.path(wd, "data/classes_pse.csv"))   # classes and theta from 03_classify_palestine.R
pw <- function(d) { P <- as.matrix(d[, grep("^post_", names(d))]); round(colSums(P * d$theta) / colSums(P), 3) }   # theta mean weighted by posterior probabilities
th <- data.frame(class = 1:5,
                 dev_modal_mean = round(tapply(cd$theta, cd$class, mean), 3), dev_modal_sd = round(tapply(cd$theta, cd$class, sd), 3),
                 dev_posterior_weighted = pw(cd),
                 pse_modal_mean = round(tapply(cp$theta, cp$class, mean), 3), pse_posterior_weighted = pw(cp))
cat("\n5. Estimated proficiency (EAP) by class\n"); print(th, row.names = FALSE)   # -> Sec. 5.3.6
cat("   overall mean theta: dev", round(mean(cd$theta), 3), " PSE", round(mean(cp$theta), 3), "\n")
cat("   mean theta by country:\n"); print(round(tapply(cd$theta, cd$CNT, mean), 3))
write.csv(th, file.path(out, "theta_by_class.csv"), row.names = FALSE)

# ---- 6. omitted scored as incorrect (earlier run, same five systems) vs final ------------------
perms <- function(n) if (n == 1) matrix(1) else do.call(rbind, lapply(seq_len(n), function(i) cbind(i, perms(n - 1) + (perms(n - 1) >= i))))   # all orderings of the classes
fin <- readRDS(file.path(wd, "results/stage2/best_fits.rds"))              # final models (omitted = missing)
old <- readRDS(file.path(Sys.getenv("OMITTED_AS_INCORRECT_DIR", "sensitivity"), "results/stage2/best_fits.rds"))   # earlier run (omitted = incorrect)
cat("\n6. Sensitivity: omitted responses scored as incorrect (earlier run) vs treated as missing (final)\n")
cat("   earlier run N =", old$K5$N, " final N =", fin$K5$N, "\n")
p <- pm <- perms(5); p <- pm[which.min(apply(pm, 1, function(q) sum((old$K5$par$delta[q, colnames(fin$K5$par$delta)] - fin$K5$par$delta)^2))), ]   # align class labels
od <- old$K5$par$delta[p, colnames(fin$K5$par$delta)]
sens <- data.frame(class = rep(1:5, 4), domain = rep(colnames(fin$K5$par$delta), each = 5),
                   delta_missing = round(as.vector(fin$K5$par$delta), 3), delta_incorrect = round(as.vector(od), 3))
cat("   correlation", round(cor(sens$delta_missing, sens$delta_incorrect), 3), " mean |diff|", round(mean(abs(sens$delta_missing - sens$delta_incorrect)), 3),
    " same sign", sum(sign(sens$delta_missing) == sign(sens$delta_incorrect)), "of 20\n")   # -> Sec. 5.3.7
cat("   class proportions final:", round(fin$K5$par$pi, 3), " earlier:", round(old$K5$par$pi[p], 3), "\n")
for (k in 1:6) if (!is.null(old[[paste0("K", k)]])) cat("   earlier run K =", k, " BIC", round(old[[paste0("K", k)]]$BIC, 1), " AIC", round(old[[paste0("K", k)]]$AIC, 1),
                                                     " SABIC", round(old[[paste0("K", k)]]$SABIC, 1), "\n")
write.csv(sens, file.path(out, "sensitivity_omitted_incorrect.csv"), row.names = FALSE)
sink()                                                                       # stop copying output to the file

# ---- 7. mirt check (slow; run last) ----------------------------------------------------------------
sink(file.path(out, "mirt_check.txt"), split = TRUE)
suppressMessages(library(mirt))
f1 <- fin$K1                                                                 # our single-class model
m <- mirt(as.data.frame(dev$R), 1, itemtype = ifelse(dev$items$maxpts == 2, "gpcm", "2PL"), verbose = FALSE)   # same model fitted by mirt
cf <- coef(m, simplify = TRUE)$items
cat("custom LL:", round(f1$ll, 1), " mirt LL:", round(as.numeric(logLik(m)), 1), "\n",
    "cor(slopes):", round(cor(cf[, 1], f1$par$a), 6), " cor(intercepts):", round(cor(cf[, "d"], f1$par$D1, use = "complete"), 6),
    " max |slope diff|:", round(max(abs(cf[, 1] - f1$par$a)), 4), "\n mirt version", as.character(packageVersion("mirt")), "\n")   # -> Sec. 5.3.1
sink()
