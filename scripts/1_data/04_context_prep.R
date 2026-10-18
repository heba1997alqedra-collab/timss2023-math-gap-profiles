# ==============================================================================
# Stage 4 (prep): Build the contextual predictor sets
#   Student/family : student questionnaire (general + mathematics sections),
#                    derived scales (SCL form), sex, age
#   School         : school (principal) questionnaire + scales (SCL form)
#   Teacher (opt.) : mathematics teacher questionnaire, linked via BST file,
#                    averaged when a student links to more than one teacher
# Excluded: achievement-derived variables (plausible values, percent correct,
#   zero/low/missing indicators), country identifiers and language of the
#   questionnaire, country-specific items, science sections, IDX duplicates of
#   SCL scales, weights and IDs.
# User-defined missing codes (omitted, not administered, ...) are set to NA;
# XGBoost handles them natively.
# ==============================================================================
suppressMessages({ library(dplyr); library(haven) })

base    <- paste0(Sys.getenv("TIMSS_DIR"), "/2_Data Files/R Data/")
wd      <- Sys.getenv("THESIS_DIR", ".")
outdir  <- file.path(wd, "data")
dev_cc  <- c("jor", "mar", "irn", "uzb", "civ"); val_cc <- "pse"

load_file <- function(prefix, cc) {
  e <- new.env(); load(paste0(base, prefix, cc, "m8.rdata"), envir = e); get(ls(e)[1], e)
}
num <- function(v) as.numeric(unclass(zap_missing(v)))

student_vars <- function(d) {
  nm <- names(d)
  keep <- nm[grepl("^BSBG\\d", nm) | grepl("^BSBM\\d", nm)]            # general + math questionnaire items
  keep <- keep[!grepl("^BSBG05[G-J]$", keep)]                           # country-specific possessions
  keep <- setdiff(keep, c("BSBG01", "BSBG09A"))                         # sex (use ITSEX); filter item
  scl  <- c("BSBGHER", "BSBGSSB", "BSBGSB", "BSBGSLM", "BSBGICM", "BSBGDML",
            "BSBGSCM", "BSBGSVM", "BSBGSEC")                            # general/math scales (SCL)
  der  <- c("BSDG05S", "BSDGEDUP", "ITSEX", "BSDAGE")
  c(keep, intersect(c(scl, der), nm))
}
school_vars <- function(d) {
  nm <- names(d)
  c(nm[grepl("^BCBG\\d", nm)], intersect(c("BCBGMRS", "BCBGEAS", "BCBGDAS", "BCDGSBC", "BCDGTIHY"), nm))
}
teacher_vars <- function(d) {
  nm <- names(d)
  # questionnaire items + scales (SCL) + derived: math major, homework, and the
  # opportunity-to-learn indices (% of topics taught) per content domain
  c(nm[grepl("^BTBG\\d", nm) | grepl("^BTBM\\d", nm)],
    intersect(c("BTBGEAS", "BTBGSOS", "BTBGTJS", "BTBGLSN",
                "BTDMMME", "BTDMNUM", "BTDMALG", "BTDMGEO", "BTDMDAT", "BTDMHW"), nm))
}

build_cc <- function(cc) {
  s  <- load_file("bsg", cc); sc <- load_file("bcg", cc)
  sv <- student_vars(s); cv <- school_vars(sc)
  S <- data.frame(IDCNTRY = num(s$IDCNTRY), IDSCHOOL = num(s$IDSCHOOL), IDSTUD = num(s$IDSTUD))
  for (v in sv) S[[paste0("S_", v)]] <- num(s[[v]])
  C <- data.frame(IDSCHOOL = num(sc$IDSCHOOL))
  for (v in cv) C[[paste0("C_", v)]] <- num(sc[[v]])
  out <- left_join(S, C, by = "IDSCHOOL")
  # teacher (mathematics) via student-teacher link
  lk <- load_file("bst", cc); tm <- load_file("btm", cc)
  tv <- teacher_vars(tm)
  T <- data.frame(IDTEALIN = num(tm$IDTEALIN))
  for (v in tv) T[[paste0("T_", v)]] <- num(tm[[v]])
  L <- data.frame(IDSTUD = num(lk$IDSTUD), IDTEALIN = num(lk$IDTEALIN))
  if ("IDSUBJ" %in% names(lk)) L <- L[num(lk$IDSUBJ) %in% 1, ]           # mathematics links
  TT <- inner_join(L, T, by = "IDTEALIN") %>% select(-IDTEALIN) %>%
    group_by(IDSTUD) %>% summarise(across(everything(), ~ if (all(is.na(.x))) NA_real_ else mean(.x, na.rm = TRUE)))
  out <- left_join(out, TT, by = "IDSTUD")
  out$CNT <- toupper(cc)
  out
}

dev <- bind_rows(lapply(dev_cc, build_cc))
val <- build_cc(val_cc)

# Keep the students that are in the response matrices (same order)
rd <- readRDS(file.path(outdir, "resp_dev.rds")); rv <- readRDS(file.path(outdir, "resp_pse.rds"))
dev <- dev[match(paste(rd$ids$IDCNTRY, rd$ids$IDSTUD), paste(dev$IDCNTRY, dev$IDSTUD)), ]
val <- val[match(paste(rv$ids$IDCNTRY, rv$ids$IDSTUD), paste(val$IDCNTRY, val$IDSTUD)), ]
stopifnot(!any(is.na(dev$IDSTUD)), !any(is.na(val$IDSTUD)))

# Variables must exist in both development data and Palestine
common <- intersect(names(dev), names(val))
dev <- dev[, common]; val <- val[, common]

pred <- setdiff(common, c("IDCNTRY", "IDSCHOOL", "IDSTUD", "CNT"))
miss_dev <- colMeans(is.na(dev[, pred])); miss_pse <- colMeans(is.na(val[, pred]))
# drop predictors that are almost entirely missing in either sample (not administered)
drop <- pred[miss_dev > 0.5 | miss_pse > 0.5]
cat("Predictors dropped (>50% missing in dev or PSE):", length(drop), "\n")
pred <- setdiff(pred, drop)

info <- data.frame(var = pred, level = substr(pred, 1, 1),
                   miss_dev = round(miss_dev[pred], 3), miss_pse = round(miss_pse[pred], 3))
write.csv(info, file.path(outdir, "predictor_info.csv"), row.names = FALSE)
saveRDS(list(dev = dev[, c("IDCNTRY", "IDSCHOOL", "IDSTUD", "CNT", pred)],
             pse = val[, c("IDCNTRY", "IDSCHOOL", "IDSTUD", "CNT", pred)], pred = pred, dropped = drop),
        file.path(outdir, "context.rds"))
write.csv(dev[, c("IDCNTRY", "IDSCHOOL", "IDSTUD", "CNT", pred)], file.path(outdir, "context_dev.csv"), row.names = FALSE)
write.csv(val[, c("IDCNTRY", "IDSCHOOL", "IDSTUD", "CNT", pred)], file.path(outdir, "context_pse.csv"), row.names = FALSE)

cat("Predictors kept:", length(pred), "\n"); print(table(info$level))
cat("Development N =", nrow(dev), "  PSE N =", nrow(val), "\n")
cat("Teacher-linked students: dev =", round(mean(rowSums(!is.na(dev[, grep("^T_", pred)])) > 0), 3),
    " PSE =", round(mean(rowSums(!is.na(val[, grep("^T_", pred)])) > 0), 3), "\n")
