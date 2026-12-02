#!/usr/bin/env Rscript
# R command-line entry for the Python HARVEST driver with native randomForest.
# This is a launcher, not a separate all-R implementation of weight estimation.
arguments <- commandArgs(trailingOnly = TRUE)
full_arguments <- commandArgs(trailingOnly = FALSE)
file_argument <- grep("^--file=", full_arguments, value = TRUE)
if (length(file_argument) != 1L) stop("Run this file with Rscript.")
script_directory <- dirname(normalizePath(sub("^--file=", "", file_argument), mustWork = TRUE))
python <- Sys.getenv("HARVEST_PYTHON", unset = "")
if (!nzchar(python)) python <- Sys.which("python")
if (!nzchar(python)) python <- Sys.which("python3")
if (!nzchar(python)) stop("Python was not found. Set HARVEST_PYTHON or add Python to PATH.")
if (!("--rscript" %in% arguments) && !nzchar(Sys.getenv("HARVEST_RSCRIPT", unset = ""))) {
  executable <- file.path(R.home("bin"), if (.Platform$OS.type == "windows") "Rscript.exe" else "Rscript")
  if (file.exists(executable)) arguments <- c(arguments, "--rscript", executable)
}
status <- system2(python,
                  args = vapply(c(file.path(script_directory, "mainFunction.py"), arguments),
                                shQuote, character(1L)))
quit(save = "no", status = status)
