# Full report-aligned analysis: resource rents and GDP per capita growth
# Run from the repository root with source("run_all.R") or source("analysis.R").
# Base R only. Data window: 1970-2021.

options(stringsAsFactors = FALSE, scipen = 999)

root <- getwd()
raw_file <- file.path(root, "data", "raw", "wdi_growth_rents_1960_2025.csv")
list_file <- file.path(root, "data", "whitelist", "country_list_to_review.csv")
out_dir <- file.path(root, "results")
fig_dir <- file.path(out_dir, "figures")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)

if (!file.exists(raw_file) || !file.exists(list_file)) {
  stop("Run from the repository root; expected WDI and whitelist files under data/.")
}

years <- 1970:2021
year_cols <- paste0(years, " [YR", years, "]")
wdi <- read.csv(raw_file, check.names = FALSE, na.strings = c("..", ""),
                fileEncoding = "UTF-8-BOM")
economy_list <- read.csv(list_file, check.names = FALSE, colClasses = "character",
                         fileEncoding = "UTF-8-BOM")

needed <- c("Country Name", "Country Code", "Series Name", "Series Code", year_cols)
if (!all(needed %in% names(wdi))) stop("WDI file is missing expected columns.")
if (!all(c("Country Code", "Country Name") %in% names(economy_list))) {
  stop("Whitelist must include Country Code and Country Name.")
}

codes <- unique(trimws(na.omit(economy_list[["Country Code"]])))
series_codes <- c("NY.GDP.TOTL.RT.ZS", "NY.GDP.PCAP.KD.ZG")
selected <- wdi[
  trimws(wdi[["Country Code"]]) %in% codes &
    wdi[["Series Code"]] %in% series_codes,
  needed
]
if (anyDuplicated(selected[c("Country Code", "Series Code")])) {
  stop("Duplicate Country Code + Series Code rows; inspect the raw WDI file.")
}

to_long <- function(series_code, output_name) {
  z <- selected[selected[["Series Code"]] == series_code, , drop = FALSE]
  if (nrow(z) == 0L) stop("WDI series not found: ", series_code)
  vals <- as.matrix(z[, year_cols, drop = FALSE])
  vals <- suppressWarnings(matrix(as.numeric(vals), nrow = nrow(z)))
  ans <- data.frame(
    country_code = rep(trimws(z[["Country Code"]]), each = length(years)),
    country_name = rep(z[["Country Name"]], each = length(years)),
    year = rep(years, times = nrow(z)),
    value = as.vector(t(vals)),
    stringsAsFactors = FALSE
  )
  names(ans)[4] <- output_name
  ans
}

rents <- to_long("NY.GDP.TOTL.RT.ZS", "rents_pct_gdp")
growth <- to_long("NY.GDP.PCAP.KD.ZG", "gdp_pc_growth_pct")
panel_all <- merge(
  rents,
  growth[, c("country_code", "year", "gdp_pc_growth_pct")],
  by = c("country_code", "year"),
  all = TRUE
)
panel_all <- panel_all[order(panel_all$country_code, panel_all$year), ]
panel <- panel_all[
  complete.cases(panel_all[, c("rents_pct_gdp", "gdp_pc_growth_pct")]),
]
if (anyDuplicated(panel[c("country_code", "year")])) {
  stop("Duplicate country/economy-year records after merging.")
}

make_pairs <- function(probabilities, min_tail = 3L) {
  rows <- list()
  equal_cutoffs <- 0L
  short_tails <- 0L
  for (code in sort(unique(panel$country_code))) {
    g <- panel[panel$country_code == code, , drop = FALSE]
    g <- g[order(g$year), , drop = FALSE]
    cuts <- as.numeric(quantile(
      g$rents_pct_gdp, probabilities, type = 7, names = FALSE, na.rm = TRUE
    ))
    if (cuts[1] >= cuts[2]) {
      equal_cutoffs <- equal_cutoffs + 1L
      next
    }
    low <- g[g$rents_pct_gdp <= cuts[1], , drop = FALSE]
    high <- g[g$rents_pct_gdp >= cuts[2], , drop = FALSE]
    if (nrow(low) < min_tail || nrow(high) < min_tail) {
      short_tails <- short_tails + 1L
      next
    }
    rows[[length(rows) + 1L]] <- data.frame(
      country_code = code,
      country_name = g$country_name[1],
      first_year = min(g$year),
      last_year = max(g$year),
      complete_years = nrow(g),
      rent_cutoff_low = cuts[1],
      rent_cutoff_high = cuts[2],
      rent_span = cuts[2] - cuts[1],
      low_years = nrow(low),
      high_years = nrow(high),
      mean_growth_low = mean(low$gdp_pc_growth_pct),
      mean_growth_high = mean(high$gdp_pc_growth_pct),
      stringsAsFactors = FALSE
    )
  }
  result <- do.call(rbind, rows)
  result$difference_high_minus_low <-
    result$mean_growth_high - result$mean_growth_low
  list(data = result, equal_cutoffs = equal_cutoffs, short_tails = short_tails)
}

main_obj <- make_pairs(c(1 / 3, 2 / 3))
quart_obj <- make_pairs(c(0.25, 0.75))
main <- main_obj$data
quart <- quart_obj$data
d <- main$difference_high_minus_low
qdiff <- quart$difference_high_minus_low

if (nrow(main) != 189L) {
  stop("Main matched-pair count differs from the report's 189.")
}
if (nrow(quart) != 187L) {
  stop("P25/P75 matched-pair count differs from the report's 187.")
}

# Question 1: paired t-test and supplementary Wilcoxon signed-rank test.
t_main <- t.test(d, mu = 0, alternative = "two.sided", conf.level = 0.95)
wilcox_main <- wilcox.test(
  d, mu = 0, alternative = "two.sided", exact = FALSE, correct = FALSE
)

# Question 2: within-economy Spearman rho and a sign test across economies.
rho_rows <- list()
eligible10 <- 0L
constant10 <- 0L
for (code in sort(unique(panel$country_code))) {
  g <- panel[panel$country_code == code, , drop = FALSE]
  if (nrow(g) < 10L) next
  eligible10 <- eligible10 + 1L
  if (length(unique(g$rents_pct_gdp)) < 2L ||
      length(unique(g$gdp_pc_growth_pct)) < 2L) {
    constant10 <- constant10 + 1L
    next
  }
  rho_rows[[length(rho_rows) + 1L]] <- data.frame(
    country_code = code,
    country_name = g$country_name[1],
    years = nrow(g),
    rho = cor(g$rents_pct_gdp, g$gdp_pc_growth_pct, method = "spearman"),
    stringsAsFactors = FALSE
  )
}
rhos <- do.call(rbind, rho_rows)
sign_rho <- binom.test(
  sum(rhos$rho > 0), sum(rhos$rho != 0), p = 0.5,
  alternative = "two.sided"
)

# Question 3: sign test for the direction of each paired difference.
sign_main <- binom.test(
  sum(d > 0), sum(d != 0), p = 0.5, alternative = "two.sided"
)

# Question 4: sensitivity analysis with P25/P75 cutoffs.
t_quart <- t.test(qdiff, mu = 0, alternative = "two.sided", conf.level = 0.95)
wilcox_quart <- wilcox.test(
  qdiff, mu = 0, alternative = "two.sided", exact = FALSE, correct = FALSE
)

# Question 5: Spearman correlation between cutoff gap and paired growth gap.
q5 <- cor.test(main$rent_span, d, method = "spearman", exact = FALSE)

# Data availability over selected economies and analysis years.
potential <- length(codes) * length(years)
availability <- data.frame(
  item = c(
    "Selected economies", "Possible economy-years", "Rents observed",
    "GDP per capita growth observed", "Both indicators observed",
    "Missing rents", "Missing GDP per capita growth"
  ),
  count = c(
    length(codes), potential, sum(!is.na(rents$rents_pct_gdp)),
    sum(!is.na(growth$gdp_pc_growth_pct)), nrow(panel),
    potential - sum(!is.na(rents$rents_pct_gdp)),
    potential - sum(!is.na(growth$gdp_pc_growth_pct))
  ),
  stringsAsFactors = FALSE
)

# Flag potential outliers and adjacent-year changes; do not remove them.
iqr_flags <- 0L
flag_economies <- 0L
for (code in main$country_code) {
  x <- panel$rents_pct_gdp[panel$country_code == code]
  q <- quantile(x, c(0.25, 0.75), type = 7, names = FALSE)
  fence <- c(q[1] - 1.5 * diff(q), q[2] + 1.5 * diff(q))
  nflag <- sum(x < fence[1] | x > fence[2])
  iqr_flags <- iqr_flags + nflag
  if (nflag > 0L) flag_economies <- flag_economies + 1L
}

jumps <- list()
persistence <- logical()
for (code in main$country_code) {
  g <- panel[panel$country_code == code, , drop = FALSE]
  g <- g[order(g$year), , drop = FALSE]
  cuts <- as.numeric(quantile(
    g$rents_pct_gdp, c(1 / 3, 2 / 3), type = 7, names = FALSE
  ))
  label <- ifelse(
    g$rents_pct_gdp <= cuts[1], "Low",
    ifelse(g$rents_pct_gdp >= cuts[2], "High", "Middle")
  )
  ix <- which(diff(g$year) == 1L)
  if (length(ix) > 0L) {
    jumps[[length(jumps) + 1L]] <- data.frame(
      country_code = code,
      country_name = g$country_name[ix],
      year_from = g$year[ix],
      year_to = g$year[ix + 1L],
      rent_change = g$rents_pct_gdp[ix + 1L] - g$rents_pct_gdp[ix],
      stringsAsFactors = FALSE
    )
    eligible <- ix[
      label[ix] %in% c("Low", "High") &
        label[ix + 1L] %in% c("Low", "High")
    ]
    persistence <- c(persistence, label[eligible] == label[eligible + 1L])
  }
}
jump_df <- do.call(rbind, jumps)
diagnostics <- data.frame(
  diagnostic = c(
    "Rents minimum", "Rents maximum", "Negative rents",
    "Adjacent-year absolute change >20 pp",
    "Adjacent-year absolute change >40 pp",
    "Within-economy 1.5 IQR flags", "Economies with IQR flags",
    "Adjacent low/high tail pairs", "Same tail in consecutive years"
  ),
  result = c(
    min(panel$rents_pct_gdp), max(panel$rents_pct_gdp),
    sum(panel$rents_pct_gdp < 0),
    sum(abs(jump_df$rent_change) > 20),
    sum(abs(jump_df$rent_change) > 40),
    iqr_flags, flag_economies, length(persistence), sum(persistence)
  ),
  stringsAsFactors = FALSE
)

test_results <- data.frame(
  question = 1:5,
  test = c(
    "Paired t-test, P33/P67",
    "Sign test of country Spearman rho",
    "Sign test of paired differences",
    "Paired t-test, P25/P75",
    "Spearman: rent span vs growth difference"
  ),
  n = c(nrow(main), nrow(rhos), sum(d != 0), nrow(quart), nrow(main)),
  statistic = c(
    unname(t_main$statistic), NA_real_, sum(d > 0),
    unname(t_quart$statistic), unname(q5$estimate)
  ),
  p_value = c(
    t_main$p.value, sign_rho$p.value, sign_main$p.value,
    t_quart$p.value, q5$p.value
  ),
  stringsAsFactors = FALSE
)

write.csv(panel, file.path(out_dir, "report_complete_country_year_panel.csv"),
          row.names = FALSE, fileEncoding = "UTF-8")
write.csv(main, file.path(out_dir, "report_main_country_pairs.csv"),
          row.names = FALSE, fileEncoding = "UTF-8")
write.csv(quart, file.path(out_dir, "report_quartile_sensitivity_pairs.csv"),
          row.names = FALSE, fileEncoding = "UTF-8")
write.csv(rhos, file.path(out_dir, "report_country_spearman.csv"),
          row.names = FALSE, fileEncoding = "UTF-8")
write.csv(availability, file.path(out_dir, "report_data_availability.csv"),
          row.names = FALSE, fileEncoding = "UTF-8")
write.csv(jump_df, file.path(out_dir, "report_adjacent_year_rent_changes.csv"),
          row.names = FALSE, fileEncoding = "UTF-8")
write.csv(diagnostics, file.path(out_dir, "report_diagnostics.csv"),
          row.names = FALSE, fileEncoding = "UTF-8")
write.csv(test_results, file.path(out_dir, "report_test_results.csv"),
          row.names = FALSE, fileEncoding = "UTF-8")
write.csv(
  data.frame(
    test = c("Main Wilcoxon", "P25/P75 Wilcoxon"),
    p_value = c(wilcox_main$p.value, wilcox_quart$p.value)
  ),
  file.path(out_dir, "report_wilcoxon_sensitivity.csv"),
  row.names = FALSE, fileEncoding = "UTF-8"
)

# Figures used in the report.
png(file.path(fig_dir, "report_fig1_paired_differences.png"),
    width = 1500, height = 800, res = 150)
ord <- sort(d)
plot(
  seq_along(ord), ord, pch = 19, col = "#277da1", cex = 0.7,
  xlab = "Economies ordered by paired difference",
  ylab = "High minus low mean growth (percentage points)",
  main = "Paired differences in GDP per capita growth"
)
abline(h = 0, lty = 2, col = "#555555")
abline(h = mean(d), col = "#d97706", lwd = 2)
dev.off()

png(file.path(fig_dir, "report_fig2_country_spearman.png"),
    width = 1200, height = 800, res = 150)
hist(rhos$rho, breaks = 20, col = "#4f8f7c", border = "white",
     xlab = "Country-level Spearman rho",
     main = "Within-economy rank correlations")
abline(v = 0, lty = 2)
abline(v = median(rhos$rho), col = "#d97706", lwd = 2)
dev.off()

png(file.path(fig_dir, "report_fig3_cutoff_sensitivity.png"),
    width = 1200, height = 650, res = 150)
est <- c(mean(d), mean(qdiff))
ci <- rbind(t_main$conf.int, t_quart$conf.int)
plot(
  est, 1:2, xlim = range(ci, 0), yaxt = "n", pch = 19,
  xlab = "Mean high-minus-low difference (pp), 95% CI", ylab = "",
  main = "Sensitivity to within-economy rent cutoffs"
)
axis(2, at = 1:2, labels = c("P33/P67", "P25/P75"), las = 1)
segments(ci[, 1], 1:2, ci[, 2], 1:2, lwd = 2)
abline(v = 0, lty = 2)
dev.off()

png(file.path(fig_dir, "report_fig4_rent_gap_scatter.png"),
    width = 1200, height = 800, res = 150)
plot(
  main$rent_span, d, log = "x", pch = 19,
  col = adjustcolor("#5b6c8f", alpha.f = 0.65),
  xlab = "Rent cutoff gap P67-P33 (% of GDP, log scale)",
  ylab = "High minus low mean growth (pp)",
  main = "Rent-group separation and growth difference"
)
abline(h = 0, lty = 2)
dev.off()

png(file.path(fig_dir, "report_fig5_difference_qq.png"),
    width = 900, height = 900, res = 150)
qqnorm(d, pch = 19, col = adjustcolor("#277da1", alpha.f = 0.65),
       main = "Q-Q diagnostic: paired differences")
qqline(d, col = "#d97706", lwd = 2)
dev.off()

report <- c(
  "WDI resource rents and GDP per capita growth: five-question analysis",
  sprintf("Period: %d-%d; selected economies: %d", min(years), max(years), length(codes)),
  sprintf(
    "Complete economy-years: %d; economies with data: %d; main pairs: %d",
    nrow(panel), length(unique(panel$country_code)), nrow(main)
  ),
  sprintf(
    "Main difference: %.6f pp; 95%% CI [%.6f, %.6f]; t(%d)=%.6f; p=%.9g",
    mean(d), t_main$conf.int[1], t_main$conf.int[2],
    unname(t_main$parameter), unname(t_main$statistic), t_main$p.value
  ),
  sprintf(
    "Main Wilcoxon p=%.9g; paired sign-test p=%.9g",
    wilcox_main$p.value, sign_main$p.value
  ),
  sprintf(
    "Country Spearman median=%.6f; positive=%d; negative=%d; sign-test p=%.9g",
    median(rhos$rho), sum(rhos$rho > 0), sum(rhos$rho < 0), sign_rho$p.value
  ),
  sprintf(
    "P25/P75: n=%d; mean difference=%.6f pp; t-test p=%.9g; Wilcoxon p=%.9g",
    nrow(quart), mean(qdiff), t_quart$p.value, wilcox_quart$p.value
  ),
  sprintf(
    "Rent span vs growth difference: rho=%.6f; p=%.9g",
    unname(q5$estimate), q5$p.value
  ),
  "Interpretation is associational; the design does not identify causal effects."
)
writeLines(report, file.path(out_dir, "report_analysis_summary.txt"), useBytes = TRUE)
cat(paste(report, collapse = "\n"), "\n")
