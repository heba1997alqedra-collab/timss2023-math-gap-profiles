# Readable labels for the predictors (from the TIMSS 2023 codebook) -> data/var_labels.json
suppressMessages({ library(readxl); library(jsonlite) })
f <- paste0(Sys.getenv("TIMSS_DIR"), "/3_Supplemental Material/1_Codebook/T23_Codebook_G8.xlsx")
wd <- Sys.getenv("THESIS_DIR", ".")
info <- read.csv(file.path(wd, "data/predictor_info.csv"))
cb <- rbind(cbind(read_excel(f, "BSGM8")[, c("Variable", "Label")], p = "S_"),
            cbind(read_excel(f, "BCGM8")[, c("Variable", "Label")], p = "C_"),
            cbind(read_excel(f, "BTMM8")[, c("Variable", "Label")], p = "T_"))
cb$key <- paste0(cb$p, cb$Variable)
clean <- function(x) { x <- gsub("\\\\\\\\", " | ", x); x <- gsub("\\\\", " | ", x); x <- gsub("/SCL$", " (scale)", x); trimws(x) }
lev <- c(S_ = "[Student] ", C_ = "[School] ", T_ = "[Teacher] ")
lab <- setNames(paste0(lev[substr(info$var, 1, 2)], clean(cb$Label[match(info$var, cb$key)])), info$var)
lab[is.na(cb$Label[match(info$var, cb$key)])] <- info$var[is.na(cb$Label[match(info$var, cb$key)])]
info$label <- lab[info$var]
write.csv(info, file.path(wd, "data/predictor_info.csv"), row.names = FALSE)
write_json(as.list(lab), file.path(wd, "data/var_labels.json"), auto_unbox = TRUE, pretty = TRUE)
cat("Labels written for", length(lab), "predictors\n"); print(head(lab, 5))
