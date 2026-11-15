# ==============================================================================
# Stage 1: Score TIMSS 2023 G8 mathematics items, link paper <-> digital items,
#          and build response matrices (development: 5 countries; validation: PSE)
# ==============================================================================
# Scoring rules (TIMSS convention):
#   MC : correct option (label marked with "*") = 1, other options = 0
#   CR : 10 = 1 (or partial credit 1 for 2-point items), 20 = 2, 7x = 0
#        (some items are stored already scored as 0/1/2; these are kept as-is)
#   VARIANT: Omitted / invalid (9, 99) = NA (treated as missing, like not reached)
#   Not reached (6, 96)       = NA (treated as not administered)
#   Item not in the student's booklet = NA (missing by design)
# Only items with Scaling Status == "Yes" (used by TIMSS in IRT scaling) are kept.
# Paper items are mapped onto their digital counterparts (same label, domain,
# maximum points); paper items without a digital counterpart are kept as-is.
# Output: data/item_pool.csv, data/paper_digital_link.csv,
#         data/resp_dev.rds, data/resp_pse.rds  (written in part 6)
# Numbers reported in the thesis are marked "-> Sec. x.y" in the comments.
# ==============================================================================

suppressMessages({ library(readxl); library(dplyr) })   # readxl reads Excel files; dplyr handles table operations

base    <- paste0(Sys.getenv("TIMSS_DIR"), "/")        # root of the TIMSS 2023 Grade 8 international database
datadir <- paste0(base, "2_Data Files/R Data/")                  # folder with one data file per country
outdir  <- file.path(Sys.getenv("THESIS_DIR", "."), "data")         # where the outputs of this script are saved
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)       # create the output folder if it does not exist

dev_countries <- c(jor = "Jordan", mar = "Morocco", irn = "Iran",   # development-phase systems; the codes match
                   uzb = "Uzbekistan", civ = "Cote d'Ivoire")       # the TIMSS file names (e.g. bsajorm8)
val_countries <- c(pse = "Palestine")                               # external validation system

# ---- 1. Item information -----------------------------------------------------
info_file <- paste0(base, "3_Supplemental Material/3_Item Information/T23_ItemInformation_G8.xlsx")  # TIMSS item information file
norm_dom <- function(x) ifelse(x == "Geometry", "Geometry and Measurement", x)   # same domain name in paper and digital sheets

dig <- read_excel(info_file, 1) %>% filter(Subject == "M") %>%          # sheet 1 = digital items; keep mathematics only
  transmute(item = `Item ID`, mode = "digital", domain = norm_dom(`Content Domain`),   # keep the needed columns, short names
            cognitive = `Cognitive Domain`, topic = `Topic Area`, type = `Item Type`,
            maxpts = as.integer(`Maximum Points`), scaled = `Scaling Status`, label = Label)  # maxpts = maximum score; scaled = used in TIMSS scaling
pap <- read_excel(info_file, 2) %>% filter(Subject == "M") %>%          # sheet 2 = paper items, same columns
  transmute(item = `Item ID`, mode = "paper", domain = norm_dom(`Content Domain`),
            cognitive = `Cognitive Domain`, topic = `Topic Area`, type = `Item Type`,
            maxpts = as.integer(`Maximum Points`), scaled = `Scaling Status`, label = Label)

key_label <- function(x) tolower(trimws(gsub("\\s*\\(DERIVED\\)", "", x)))  # normalise item labels so paper and digital can be matched
dig$lab <- key_label(dig$label); pap$lab <- key_label(pap$label)

# Link paper items to digital items with the same label, domain and max points
link <- pap %>%
  left_join(dig %>% select(lab, domain, maxpts, dig_item = item, dig_scaled = scaled),
            by = c("lab", "domain", "maxpts"), relationship = "many-to-many")
dup <- link %>% count(item) %>% filter(n > 1)                               # a paper item matching two digital items?
if (nrow(dup) > 0) stop("Ambiguous paper->digital links: ", paste(dup$item, collapse = ", "))  # stop: links must be one-to-one

pap$target <- ifelse(is.na(link$dig_item), pap$item, link$dig_item)         # column that receives each paper item (its digital twin, or itself)
cat("Paper items linked to a digital item:", sum(!is.na(link$dig_item)), "of", nrow(pap), "\n")  # prints 131 of 149

# Final item pool: scaled digital items + scaled paper items without a digital twin.
# A linked paper item is used only if its digital twin is scaled and it is scaled too.
dig_keep <- dig %>% filter(scaled == "Yes")                                 # digital items used by TIMSS for scaling
pap_map  <- pap %>% filter(scaled == "Yes", target %in% c(dig_keep$item, pap$item[pap$target == pap$item]))  # usable paper items
pap_only <- pap_map %>% filter(target == item)                              # paper items with no digital twin

items <- bind_rows(
  dig_keep %>% mutate(source = ifelse(item %in% pap_map$target, "digital+paper", "digital only")),  # common to both modes or digital only
  pap_only %>% mutate(source = "paper only")
) %>% select(item, source, domain, cognitive, topic, type, maxpts, label)

cat("Final item pool:", nrow(items), "\n"); print(table(items$source)); print(table(items$domain))
# -> 213 items (Sec. 5.2); 97 digital only / 103 common / 13 paper only (Table 4.1; 103 also in Sec. 5.2)

# ---- 2. Scoring function -----------------------------------------------------
score_item <- function(v) {                                     # v = response codes of one item for all students
  labs <- attr(v, "labels"); v <- as.numeric(unclass(v))        # labs = code labels (e.g. 2 = "B*"); v = codes as numbers
  out <- rep(NA_real_, length(v))                               # start with missing for every student
  if (!is.null(labs) && any(grepl("\\*$", names(labs)))) {      # a label ending in "*" marks a multiple-choice item
    key <- labs[grepl("\\*$", names(labs))]                     # the correct option
    out[v %in% 1:8] <- 0                                        # any option chosen = 0 ...
    out[v %in% key] <- 1                                        # ... except the correct one = 1
    # omitted (9) is left as NA in this variant: treated as missing, handled by FIML
  } else {                                                      # otherwise a constructed-response item
    out[v %in% 0:2]   <- v[v %in% 0:2]                          # items stored already scored
    # omitted (9) left as NA in this variant
    out[v %in% 70:79] <- 0                                      # 7x = incorrect
    out[v %in% 10:19] <- 1                                      # 1x = correct (partial credit on 2-point items)
    out[v %in% 20:29] <- 2                                      # 2x = full credit on 2-point items
    # omitted (99) left as NA in this variant
  }
  out                                                                # 6 / 96 / NA stay NA
}

# ---- 3. Build response matrix per country -----------------------------------
read_country <- function(cc) {                                  # cc = country code, e.g. "jor"
  e <- new.env(); load(paste0(datadir, "bsa", cc, "m8.rdata"), envir = e)   # load the student achievement file (bsa..m8)
  d <- get(ls(e)[1], e)                                         # one row per student
  ids <- data.frame(CNT = toupper(cc),                          # identifiers: country, school, class, student, booklet
                    IDCNTRY = as.numeric(unclass(d$IDCNTRY)), IDSCHOOL = as.numeric(unclass(d$IDSCHOOL)),
                    IDCLASS = as.numeric(unclass(d$IDCLASS)), IDSTUD = as.numeric(unclass(d$IDSTUD)),
                    IDBOOK = as.numeric(unclass(d$IDBOOK)))
  R <- matrix(NA_real_, nrow(d), nrow(items), dimnames = list(NULL, items$item))  # empty matrix: students x 213 items
  # digital items
  for (it in intersect(dig_keep$item, names(d))) R[, it] <- score_item(d[[it]])   # score each digital item into its column
  # paper items -> target column
  for (k in seq_len(nrow(pap_map))) {
    it <- pap_map$item[k]; tg <- pap_map$target[k]              # it = paper item, tg = column it is written to
    if (it %in% names(d)) {
      s <- score_item(d[[it]]); fill <- !is.na(s)               # score it; fill = students with a score
      if (any(!is.na(R[fill, tg]))) stop("Overlap paper/digital for ", it)  # no student may have both versions
      R[fill, tg] <- s[fill]                                    # paper score goes into the digital twin's column
    }
  }
  ids$n_items <- rowSums(!is.na(R))                             # number of scored items per student
  list(ids = ids, R = R)
}

build <- function(codes) {                                      # score all countries in 'codes' and stack them
  parts <- lapply(names(codes), function(cc) { cat("  scoring", codes[cc], "...\n"); read_country(cc) })
  list(ids = bind_rows(lapply(parts, `[[`, "ids")), R = do.call(rbind, lapply(parts, `[[`, "R")))
}

cat("\nDevelopment countries:\n"); dev <- build(dev_countries)  # takes a few minutes
cat("Validation country:\n");      val <- build(val_countries)

# Mode per country (paper countries answered MP items)
paper_cnt <- c("IRN", "CIV")
dev$ids$mode <- ifelse(dev$ids$CNT %in% paper_cnt, "paper", "digital"); val$ids$mode <- "digital"
dim(dev$R)          # how many students and items before exclusions
dev$R[1:5, 1:6]     # first 5 students, first 6 items: 1 / 0 / NA
table(dev$ids$CNT)  # students per country
dev$R[1, !is.na(dev$R[1, ])]    # only the items student 1 actually answered
# ---- 4. Exclusions -----------------------------------------------------------
# Students with fewer than 5 scored math responses carry almost no information
keep_dev <- dev$ids$n_items >= 5; keep_val <- val$ids$n_items >= 5
cat("\nDropped (fewer than 5 math responses): dev =", sum(!keep_dev), " PSE =", sum(!keep_val), "\n")  # under 0.4% in each phase (Sec. 4.4)
dev$ids <- dev$ids[keep_dev, ]; dev$R <- dev$R[keep_dev, ]
val$ids <- val$ids[keep_val, ]; val$R <- val$R[keep_val, ]

# Items answered by too few development students cannot be estimated
n_resp <- colSums(!is.na(dev$R))                                # number of students who answered each item
drop_items <- names(n_resp)[n_resp < 200]                       # none in the final data (minimum is 451)
if (length(drop_items)) {
  cat("Dropped items with < 200 development responses:", length(drop_items), "\n")
  items <- items %>% filter(!item %in% drop_items)
  dev$R <- dev$R[, items$item]; val$R <- val$R[, items$item]
}

# ---- 5. Item statistics ------------------------------------------------------
pval <- function(R, mx) colMeans(R, na.rm = TRUE) / mx          # p = mean item score / maximum score
items$n_dev   <- colSums(!is.na(dev$R))                         # -> 451 to 7,089 responses, median 3,692 (Sec. 5.2)
items$p_dev   <- round(pval(dev$R, items$maxpts), 3)            # -> p from .01 to .68, median .17; 18 items below .05 (Sec. 5.2)
items$n_pse   <- colSums(!is.na(val$R))                         # > 0 = item administered in Palestine (191 items)
items$p_pse   <- round(pval(val$R, items$maxpts), 3)
for (cn in names(dev_countries)) {                              # p of each item within each country (NaN = not administered)
  r <- dev$R[dev$ids$CNT == toupper(cn), , drop = FALSE]
  items[[paste0("p_", cn)]] <- round(suppressWarnings(pval(r, items$maxpts)), 3)
}
items$p_dev_paper   <- round(suppressWarnings(pval(dev$R[dev$ids$mode == "paper", ], items$maxpts)), 3)
items$p_dev_digital <- round(suppressWarnings(pval(dev$R[dev$ids$mode == "digital", ], items$maxpts)), 3)
items$p_pse[is.nan(items$p_pse)] <- NA

# ---- 6. Save (overwrites the files in data/) -------------------------------------
write.csv(items, file.path(outdir, "item_pool.csv"), row.names = FALSE)
write.csv(link %>% select(paper_item = item, label, domain, maxpts, digital_item = dig_item),
          file.path(outdir, "paper_digital_link.csv"), row.names = FALSE)
saveRDS(list(ids = dev$ids, R = dev$R, items = items), file.path(outdir, "resp_dev.rds"))   # development response matrix
saveRDS(list(ids = val$ids, R = val$R, items = items), file.path(outdir, "resp_pse.rds"))   # Palestine response matrix

# ---- 7. Summary --------------------------------------------------------------
cat("\n================ SUMMARY ================\n")
cat("Development students:", nrow(dev$R), "\n"); print(table(dev$ids$CNT, dev$ids$mode))   # -> 34,434 and per-country N (Sec. 5.2, Table 5.1)
cat("Palestine students:", nrow(val$R), "\n")                                               # -> 6,520
cat("Items:", nrow(items), "\n"); print(table(items$domain, items$source))
cat("\nItems per student (median): dev =", median(dev$ids$n_items), " PSE =", median(val$ids$n_items), "\n")  # -> about 25 items per student
dom_n <- sapply(split(items$item, items$domain), function(it) rowSums(!is.na(dev$R[, it, drop = FALSE])))
cat("Items per student per domain (median, development):\n"); print(apply(dom_n, 2, median))  # -> 4 to 8 items per domain (Sec. 4.5)
cat("\nMean proportion correct by country:\n")                                              # mean of each student's proportion correct
print(round(tapply(rowSums(dev$R, na.rm = TRUE) / rowSums((!is.na(dev$R)) * rep(items$maxpts, each = nrow(dev$R))),
                   dev$ids$CNT, mean), 3))
cat("PSE:", round(mean(rowSums(val$R, na.rm = TRUE) / rowSums((!is.na(val$R)) * rep(items$maxpts, each = nrow(val$R)))), 3), "\n")
cat("PSE items with responses:", sum(items$n_pse > 0), "of", nrow(items), "\n")            # -> 191 of 213 (Sec. 5.2)

# ---- 8. Further figures reported in Section 5.2 ---------------------------------------
nrow(unique(dev$ids[, c("IDCNTRY", "IDSCHOOL")]))               # schools, development -> 1,019
length(unique(val$ids$IDSCHOOL))                                # schools, Palestine -> 198
sum(items$p_dev < .05); sum(items$p_dev > .95)                  # -> 18 and 0
round(colMeans(items[, c("p_irn", "p_uzb", "p_jor", "p_pse", "p_mar", "p_civ")], na.rm = TRUE), 2)  # -> .29 .27 .21 .21 .18 .10
table(items$source[items$n_pse > 0])                            # Palestine -> 93 digital only + 98 common
sum(!is.na(items$p_jor) & items$source == "digital+paper")      # Jordan -> 100 of the 103 common items
sum(!is.na(items$p_mar) & items$source == "digital+paper")      # Morocco -> 97 of the 103 common items
range(items$n_dev); median(items$n_dev)
range(items$p_dev); median(items$p_dev)
