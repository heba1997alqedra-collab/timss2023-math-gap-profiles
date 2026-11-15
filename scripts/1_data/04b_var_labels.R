# Readable labels for the predictors (from the TIMSS 2023 codebook) -> data/var_labels.json
# The labels are used in the SHAP tables and figures of Sec. 5.5 (e.g. "[School] ... (scale)").
suppressMessages({ library(readxl); library(jsonlite) })
f <- paste0(Sys.getenv("TIMSS_DIR"), "/3_Supplemental Material/1_Codebook/T23_Codebook_G8.xlsx")   # TIMSS codebook
wd <- Sys.getenv("THESIS_DIR", ".")
info <- read.csv(file.path(wd, "data/predictor_info.csv"))                 # predictor list from 04_context_prep.R
cb <- rbind(cbind(read_excel(f, "BSGM8")[, c("Variable", "Label")], p = "S_"),   # student, school and teacher sheets of the codebook
            cbind(read_excel(f, "BCGM8")[, c("Variable", "Label")], p = "C_"),
            cbind(read_excel(f, "BTMM8")[, c("Variable", "Label")], p = "T_"))
cb$key <- paste0(cb$p, cb$Variable)                                         # same naming as the predictors, e.g. S_BSBGSLM
clean <- function(x) { x <- gsub("\\\\\\\\", " | ", x); x <- gsub("\\\\", " | ", x); x <- gsub("/SCL$", " (scale)", x); trimws(x) }  # tidy the codebook text
lev <- c(S_ = "[Student] ", C_ = "[School] ", T_ = "[Teacher] ")            # level tag at the start of each label
lab <- setNames(paste0(lev[substr(info$var, 1, 2)], clean(cb$Label[match(info$var, cb$key)])), info$var)
lab[is.na(cb$Label[match(info$var, cb$key)])] <- info$var[is.na(cb$Label[match(info$var, cb$key)])]   # no label found -> keep the variable name
info$label <- lab[info$var]
head(lab, 5)                     # first five readable labels
lab["C_BCBGMRS"]                 # the school resources scale
lab["S_BSBGSLM"]                 # students like learning mathematics
sum(lab == names(lab))           # predictors for which no label was found
# Save (overwrites predictor_info.csv and var_labels.json)
write.csv(info, file.path(wd, "data/predictor_info.csv"), row.names = FALSE)
write_json(as.list(lab), file.path(wd, "data/var_labels.json"), auto_unbox = TRUE, pretty = TRUE)
cat("Labels written for", length(lab), "predictors\n"); print(head(lab, 5))
