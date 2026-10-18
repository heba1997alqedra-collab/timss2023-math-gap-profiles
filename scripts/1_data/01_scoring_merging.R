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
# ==============================================================================

suppressMessages({ library(readxl); library(dplyr) })

base    <- paste0(Sys.getenv("TIMSS_DIR"), "/")
datadir <- paste0(base, "2_Data Files/R Data/")
outdir  <- file.path(Sys.getenv("THESIS_DIR", "."), "data")
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)

dev_countries <- c(jor = "Jordan", mar = "Morocco", irn = "Iran",
                   uzb = "Uzbekistan", civ = "Cote d'Ivoire")
val_countries <- c(pse = "Palestine")

# ---- 1. Item information -----------------------------------------------------
info_file <- paste0(base, "3_Supplemental Material/3_Item Information/T23_ItemInformation_G8.xlsx")
norm_dom <- function(x) ifelse(x == "Geometry", "Geometry and Measurement", x)

dig <- read_excel(info_file, 1) %>% filter(Subject == "M") %>%
  transmute(item = `Item ID`, mode = "digital", domain = norm_dom(`Content Domain`),
            cognitive = `Cognitive Domain`, topic = `Topic Area`, type = `Item Type`,
            maxpts = as.integer(`Maximum Points`), scaled = `Scaling Status`, label = Label)
pap <- read_excel(info_file, 2) %>% filter(Subject == "M") %>%
  transmute(item = `Item ID`, mode = "paper", domain = norm_dom(`Content Domain`),
            cognitive = `Cognitive Domain`, topic = `Topic Area`, type = `Item Type`,
            maxpts = as.integer(`Maximum Points`), scaled = `Scaling Status`, label = Label)

key_label <- function(x) tolower(trimws(gsub("\\s*\\(DERIVED\\)", "", x)))
dig$lab <- key_label(dig$label); pap$lab <- key_label(pap$label)

# Link paper items to digital items with the same label, domain and max points
link <- pap %>%
  left_join(dig %>% select(lab, domain, maxpts, dig_item = item, dig_scaled = scaled),
            by = c("lab", "domain", "maxpts"), relationship = "many-to-many")
dup <- link %>% count(item) %>% filter(n > 1)
if (nrow(dup) > 0) stop("Ambiguous paper->digital links: ", paste(dup$item, collapse = ", "))

pap$target <- ifelse(is.na(link$dig_item), pap$item, link$dig_item)
cat("Paper items linked to a digital item:", sum(!is.na(link$dig_item)), "of", nrow(pap), "\n")

# Final item pool: scaled digital items + scaled paper items without a digital twin.
# A linked paper item is used only if its digital twin is scaled and it is scaled too.
dig_keep <- dig %>% filter(scaled == "Yes")
pap_map  <- pap %>% filter(scaled == "Yes", target %in% c(dig_keep$item, pap$item[pap$target == pap$item]))
pap_only <- pap_map %>% filter(target == item)

items <- bind_rows(
  dig_keep %>% mutate(source = ifelse(item %in% pap_map$target, "digital+paper", "digital only")),
  pap_only %>% mutate(source = "paper only")
) %>% select(item, source, domain, cognitive, topic, type, maxpts, label)

cat("Final item pool:", nrow(items), "\n"); print(table(items$source)); print(table(items$domain))

# ---- 2. Scoring function -----------------------------------------------------
score_item <- function(v) {
  labs <- attr(v, "labels"); v <- as.numeric(unclass(v))
  out <- rep(NA_real_, length(v))
  if (!is.null(labs) && any(grepl("\\*$", names(labs)))) {          # multiple choice
    key <- labs[grepl("\\*$", names(labs))]
    out[v %in% 1:8] <- 0
    out[v %in% key] <- 1
    # omitted (9) is left as NA in this variant: treated as missing, handled by FIML
  } else {                                                           # constructed response
    out[v %in% 0:2]   <- v[v %in% 0:2]                               # items stored already scored
    # omitted (9) left as NA in this variant
    out[v %in% 70:79] <- 0
    out[v %in% 10:19] <- 1
    out[v %in% 20:29] <- 2
    # omitted (99) left as NA in this variant
  }
  out                                                                # 6 / 96 / NA stay NA
}

# ---- 3. Build response matrix per country -----------------------------------
read_country <- function(cc) {
  e <- new.env(); load(paste0(datadir, "bsa", cc, "m8.rdata"), envir = e)
  d <- get(ls(e)[1], e)
  ids <- data.frame(CNT = toupper(cc),
                    IDCNTRY = as.numeric(unclass(d$IDCNTRY)), IDSCHOOL = as.numeric(unclass(d$IDSCHOOL)),
                    IDCLASS = as.numeric(unclass(d$IDCLASS)), IDSTUD = as.numeric(unclass(d$IDSTUD)),
                    IDBOOK = as.numeric(unclass(d$IDBOOK)))
  R <- matrix(NA_real_, nrow(d), nrow(items), dimnames = list(NULL, items$item))
  # digital items
  for (it in intersect(dig_keep$item, names(d))) R[, it] <- score_item(d[[it]])
  # paper items -> target column
  for (k in seq_len(nrow(pap_map))) {
    it <- pap_map$item[k]; tg <- pap_map$target[k]
    if (it %in% names(d)) {
      s <- score_item(d[[it]]); fill <- !is.na(s)
      if (any(!is.na(R[fill, tg]))) stop("Overlap paper/digital for ", it)
      R[fill, tg] <- s[fill]
    }
  }
  ids$n_items <- rowSums(!is.na(R))
  list(ids = ids, R = R)
}

build <- function(codes) {
  parts <- lapply(names(codes), function(cc) { cat("  scoring", codes[cc], "...\n"); read_country(cc) })
  list(ids = bind_rows(lapply(parts, `[[`, "ids")), R = do.call(rbind, lapply(parts, `[[`, "R")))
}

cat("\nDevelopment countries:\n"); dev <- build(dev_countries)
cat("Validation country:\n");      val <- build(val_countries)

# Mode per country (paper countries answered MP items)
paper_cnt <- c("IRN", "CIV")
dev$ids$mode <- ifelse(dev$ids$CNT %in% paper_cnt, "paper", "digital"); val$ids$mode <- "digital"

# ---- 4. Exclusions -----------------------------------------------------------
# Students with fewer than 5 scored math responses carry almost no information
keep_dev <- dev$ids$n_items >= 5; keep_val <- val$ids$n_items >= 5
cat("\nDropped (fewer than 5 math responses): dev =", sum(!keep_dev), " PSE =", sum(!keep_val), "\n")
dev$ids <- dev$ids[keep_dev, ]; dev$R <- dev$R[keep_dev, ]
val$ids <- val$ids[keep_val, ]; val$R <- val$R[keep_val, ]

# Items answered by too few development students cannot be estimated
n_resp <- colSums(!is.na(dev$R))
drop_items <- names(n_resp)[n_resp < 200]
if (length(drop_items)) {
  cat("Dropped items with < 200 development responses:", length(drop_items), "\n")
  items <- items %>% filter(!item %in% drop_items)
  dev$R <- dev$R[, items$item]; val$R <- val$R[, items$item]
}

# ---- 5. Item statistics ------------------------------------------------------
pval <- function(R, mx) colMeans(R, na.rm = TRUE) / mx
items$n_dev   <- colSums(!is.na(dev$R))
items$p_dev   <- round(pval(dev$R, items$maxpts), 3)
items$n_pse   <- colSums(!is.na(val$R))
items$p_pse   <- round(pval(val$R, items$maxpts), 3)
for (cn in names(dev_countries)) {
  r <- dev$R[dev$ids$CNT == toupper(cn), , drop = FALSE]
  items[[paste0("p_", cn)]] <- round(suppressWarnings(pval(r, items$maxpts)), 3)
}
items$p_dev_paper   <- round(suppressWarnings(pval(dev$R[dev$ids$mode == "paper", ], items$maxpts)), 3)
items$p_dev_digital <- round(suppressWarnings(pval(dev$R[dev$ids$mode == "digital", ], items$maxpts)), 3)
items$p_pse[is.nan(items$p_pse)] <- NA

# ---- 6. Save -----------------------------------------------------------------
write.csv(items, file.path(outdir, "item_pool.csv"), row.names = FALSE)
write.csv(link %>% select(paper_item = item, label, domain, maxpts, digital_item = dig_item),
          file.path(outdir, "paper_digital_link.csv"), row.names = FALSE)
saveRDS(list(ids = dev$ids, R = dev$R, items = items), file.path(outdir, "resp_dev.rds"))
saveRDS(list(ids = val$ids, R = val$R, items = items), file.path(outdir, "resp_pse.rds"))

# ---- 7. Summary --------------------------------------------------------------
cat("\n================ SUMMARY ================\n")
cat("Development students:", nrow(dev$R), "\n"); print(table(dev$ids$CNT, dev$ids$mode))
cat("Palestine students:", nrow(val$R), "\n")
cat("Items:", nrow(items), "\n"); print(table(items$domain, items$source))
cat("\nItems per student (median): dev =", median(dev$ids$n_items), " PSE =", median(val$ids$n_items), "\n")
dom_n <- sapply(split(items$item, items$domain), function(it) rowSums(!is.na(dev$R[, it, drop = FALSE])))
cat("Items per student per domain (median, development):\n"); print(apply(dom_n, 2, median))
cat("\nMean proportion correct by country:\n")
print(round(tapply(rowSums(dev$R, na.rm = TRUE) / rowSums((!is.na(dev$R)) * rep(items$maxpts, each = nrow(dev$R))),
                   dev$ids$CNT, mean), 3))
cat("PSE:", round(mean(rowSums(val$R, na.rm = TRUE) / rowSums((!is.na(val$R)) * rep(items$maxpts, each = nrow(val$R)))), 3), "\n")
cat("PSE items with responses:", sum(items$n_pse > 0), "of", nrow(items), "\n")
