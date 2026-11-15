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
# Input : TIMSS student (bsg), school (bcg), teacher (btm) and link (bst) files;
#         data/resp_dev.rds and data/resp_pse.rds from 01_scoring_merging.R
# Output: data/predictor_info.csv, data/context.rds, data/context_dev.csv,
#         data/context_pse.csv  (written in part 4)
# Numbers reported in the thesis are marked "-> Sec. x.y" in the comments.
# ==============================================================================
suppressMessages({ library(dplyr); library(haven) })   # haven handles the labelled TIMSS variables and their missing codes

base    <- paste0(Sys.getenv("TIMSS_DIR"), "/2_Data Files/R Data/")   # TIMSS data files, one per country and questionnaire
wd      <- Sys.getenv("THESIS_DIR", ".")
outdir  <- file.path(wd, "data")
dev_cc  <- c("jor", "mar", "irn", "uzb", "civ"); val_cc <- "pse"           # development systems and Palestine

load_file <- function(prefix, cc) {                    # load one TIMSS file, e.g. prefix "bsg" + "jor" -> bsgjorm8.rdata
  e <- new.env(); load(paste0(base, prefix, cc, "m8.rdata"), envir = e); get(ls(e)[1], e)
}
num <- function(v) as.numeric(unclass(zap_missing(v)))  # TIMSS missing codes (omitted, not administered) -> NA, then plain numbers

# ---- 1. Which variables to keep -----------------------------------------------
student_vars <- function(d) {
  nm <- names(d)
  keep <- nm[grepl("^BSBG\\d", nm) | grepl("^BSBM\\d", nm)]            # general + math questionnaire items
  keep <- keep[!grepl("^BSBG05[G-J]$", keep)]                           # country-specific possessions
  keep <- setdiff(keep, c("BSBG01", "BSBG09A"))                         # sex (use ITSEX); filter item
  scl  <- c("BSBGHER", "BSBGSSB", "BSBGSB", "BSBGSLM", "BSBGICM", "BSBGDML",
            "BSBGSCM", "BSBGSVM", "BSBGSEC")                            # general/math scales (SCL)
  der  <- c("BSDG05S", "BSDGEDUP", "ITSEX", "BSDAGE")                   # derived: home resources, parents' education, sex, age
  c(keep, intersect(c(scl, der), nm))
}
school_vars <- function(d) {                                            # principal questionnaire items + school scales (SCL) + derived
  nm <- names(d)
  c(nm[grepl("^BCBG\\d", nm)], intersect(c("BCBGMRS", "BCBGEAS", "BCBGDAS", "BCDGSBC", "BCDGTIHY"), nm))
}
teacher_vars <- function(d) {                                           # used only in the with-teacher comparison (Sec. 5.4)
  nm <- names(d)
  # questionnaire items + scales (SCL) + derived: math major, homework, and the
  # opportunity-to-learn indices (% of topics taught) per content domain
  c(nm[grepl("^BTBG\\d", nm) | grepl("^BTBM\\d", nm)],
    intersect(c("BTBGEAS", "BTBGSOS", "BTBGTJS", "BTBGLSN",
                "BTDMMME", "BTDMNUM", "BTDMALG", "BTDMGEO", "BTDMDAT", "BTDMHW"), nm))
}
s <- load_file("bsg", "jor")      # Jordan student questionnaire file
dim(s)                            # students x all variables in the file
sv <- student_vars(s); length(sv) # how many student variables we keep
head(sv, 10)                      # the first 10 names
table(unclass(s$BSBG03))          # raw codes of one question (note the 9 = omitted)
table(num(s$BSBG03), useNA = "ifany")  # after num(): the 9s became NA
# ---- 2. Build and merge the three levels for one country ------------------------
build_cc <- function(cc) {
  s  <- load_file("bsg", cc); sc <- load_file("bcg", cc)               # student and school questionnaire files
  sv <- student_vars(s); cv <- school_vars(sc)
  S <- data.frame(IDCNTRY = num(s$IDCNTRY), IDSCHOOL = num(s$IDSCHOOL), IDSTUD = num(s$IDSTUD))
  for (v in sv) S[[paste0("S_", v)]] <- num(s[[v]])                    # student variables get the prefix S_
  C <- data.frame(IDSCHOOL = num(sc$IDSCHOOL))
  for (v in cv) C[[paste0("C_", v)]] <- num(sc[[v]])                   # school variables get the prefix C_
  out <- left_join(S, C, by = "IDSCHOOL")                              # each student receives the data of their school
  # teacher (mathematics) via student-teacher link
  lk <- load_file("bst", cc); tm <- load_file("btm", cc)               # link file and mathematics teacher file
  tv <- teacher_vars(tm)
  T <- data.frame(IDTEALIN = num(tm$IDTEALIN))
  for (v in tv) T[[paste0("T_", v)]] <- num(tm[[v]])                   # teacher variables get the prefix T_
  L <- data.frame(IDSTUD = num(lk$IDSTUD), IDTEALIN = num(lk$IDTEALIN))
  if ("IDSUBJ" %in% names(lk)) L <- L[num(lk$IDSUBJ) %in% 1, ]           # mathematics links
  TT <- inner_join(L, T, by = "IDTEALIN") %>% select(-IDTEALIN) %>%    # average when a student has more than one math teacher
    group_by(IDSTUD) %>% summarise(across(everything(), ~ if (all(is.na(.x))) NA_real_ else mean(.x, na.rm = TRUE)))
  out <- left_join(out, TT, by = "IDSTUD")
  out$CNT <- toupper(cc)
  out
}

dev <- bind_rows(lapply(dev_cc, build_cc))                              # all five development systems (takes a few minutes)
val <- build_cc(val_cc)                                                 # Palestine
dim(dev); dim(val)                    # students x (IDs + S_ + C_ + T_ variables)
table(dev$CNT)                        # students per country, before alignment
dev[1:3, c("IDSCHOOL", "IDSTUD", "S_BSBG03", "S_BSBGSLM", "C_BCBGMRS")]   # a student variable, a scale, a school scale
sum(grepl("^S_", names(dev))); sum(grepl("^C_", names(dev))); sum(grepl("^T_", names(dev)))   # variables per level
# ---- 3. Align with the response matrices and select predictors -------------------
# Keep the students that are in the response matrices (same order)
rd <- readRDS(file.path(outdir, "resp_dev.rds")); rv <- readRDS(file.path(outdir, "resp_pse.rds"))
dev <- dev[match(paste(rd$ids$IDCNTRY, rd$ids$IDSTUD), paste(dev$IDCNTRY, dev$IDSTUD)), ]
val <- val[match(paste(rv$ids$IDCNTRY, rv$ids$IDSTUD), paste(val$IDCNTRY, val$IDSTUD)), ]
stopifnot(!any(is.na(dev$IDSTUD)), !any(is.na(val$IDSTUD)))             # every analysed student found: the merge lost no one

# Variables must exist in both development data and Palestine
common <- intersect(names(dev), names(val))
dev <- dev[, common]; val <- val[, common]

pred <- setdiff(common, c("IDCNTRY", "IDSCHOOL", "IDSTUD", "CNT"))     # candidate predictors (identifiers removed)
miss_dev <- colMeans(is.na(dev[, pred])); miss_pse <- colMeans(is.na(val[, pred]))   # share missing per variable
# drop predictors that are almost entirely missing in either sample (not administered)
drop <- pred[miss_dev > 0.5 | miss_pse > 0.5]
cat("Predictors dropped (>50% missing in dev or PSE):", length(drop), "\n")
pred <- setdiff(pred, drop)

info <- data.frame(var = pred, level = substr(pred, 1, 1),             # level = S (student), C (school) or T (teacher)
                   miss_dev = round(miss_dev[pred], 3), miss_pse = round(miss_pse[pred], 3))

# ---- 4. Save (overwrites the files in data/) -------------------------------------
write.csv(info, file.path(outdir, "predictor_info.csv"), row.names = FALSE)
saveRDS(list(dev = dev[, c("IDCNTRY", "IDSCHOOL", "IDSTUD", "CNT", pred)],
             pse = val[, c("IDCNTRY", "IDSCHOOL", "IDSTUD", "CNT", pred)], pred = pred, dropped = drop),
        file.path(outdir, "context.rds"))
write.csv(dev[, c("IDCNTRY", "IDSCHOOL", "IDSTUD", "CNT", pred)], file.path(outdir, "context_dev.csv"), row.names = FALSE)
write.csv(val[, c("IDCNTRY", "IDSCHOOL", "IDSTUD", "CNT", pred)], file.path(outdir, "context_pse.csv"), row.names = FALSE)

# ---- 5. Summary ------------------------------------------------------------------
cat("Predictors kept:", length(pred), "\n"); print(table(info$level))  # -> C 83 + S 124 = 207 (Sec. 4.4, 5.2); T 139 (Sec. 5.4)
cat("Development N =", nrow(dev), "  PSE N =", nrow(val), "\n")        # -> 34,434 and 6,520
cat("Teacher-linked students: dev =", round(mean(rowSums(!is.na(dev[, grep("^T_", pred)])) > 0), 3),
    " PSE =", round(mean(rowSums(!is.na(val[, grep("^T_", pred)])) > 0), 3), "\n")

# ---- 6. Further figures reported in Section 5.2 ------------------------------------
sc <- info[info$level %in% c("S", "C"), ]                               # the 207 student and school predictors of the main model
round(100 * c(median(sc$miss_dev), median(sc$miss_pse)), 1)             # -> median missing 5.0% (development) and 7.2% (Palestine)
round(100 * c(max(sc$miss_dev), max(sc$miss_pse)), 1)                   # -> highest 25.6% and 16.6%
c(sum(sc$miss_dev > .2), sum(sc$miss_pse > .2))                         # -> 5 predictors above 20%, all in development
scales <- c("S_BSBGHER", "S_BSBGSSB", "S_BSBGSB", "S_BSBGSLM", "S_BSBGICM", "S_BSBGDML",
            "S_BSBGSCM", "S_BSBGSVM", "S_BSBGSEC", "C_BCBGMRS", "C_BCBGEAS", "C_BCBGDAS")   # the twelve composite scale scores
range(dev[, scales], na.rm = TRUE)                                      # -> 2.4 to 16.3 (Sec. 5.2)
range(val[, scales], na.rm = TRUE)                                      # Palestine lies inside the same range
