# Run the full report-aligned analysis from the repository root.
if (!file.exists("analysis.R")) {
  stop("Open the resource-rents-gdp-growth project folder first.")
}
source("analysis.R", local = FALSE)
