# Export the specified nlmixr2data file. Write the CSV to standard output.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
src <- new.env()
load(args[1], envir = src)
w <- src$warfarin
dose <- w$evid == 1
stopifnot(nrow(w) == 515L, length(unique(w$id)) == 32L, sum(dose) == 32L,
          all(w$time[dose] == 0), all(w$amt[dose] > 0), all(!is.na(w$dv[!dose])),
          sum(!dose & w$dvid == "pca") == 232L)
input <- data.frame(
    ID = sprintf("P%04d", match(w$id, unique(w$id))),
    EVID = w$evid, TIME = w$time, DUR = ifelse(dose, 0, NA),
    DOSE = ifelse(dose, w$amt, NA), ADDL = NA, II = NA,
    INPUT = ifelse(dose, "oral", NA), OUT = ifelse(dose, NA, w$dv),
    OUTEQ = ifelse(dose, NA, as.character(w$dvid)), WT = w$wt
)
write.table(input, sep = ",", row.names = FALSE, quote = FALSE, na = ".")
