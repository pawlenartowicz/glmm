#!/usr/bin/env Rscript
# The stopping error of car's frozen Wald chi-squares on
# `anova_car_glmm_sim_factorial_bern` (validation/goldens/inference/anova/):
# the reference error of `CAR_GLMM_WALD_REL` in
# glmm-rs/tests/oracle_support/mod.rs.
#
# The frozen tables are car::Anova on glmer fits at lme4's default optimizer.
# The script refits the treatment-coded member and its contr.sum refit as the
# reference did (`repro`, the largest relative distance to the frozen
# chi-squares: the refit is the reference) and at lme4's tight optimum
# (bobyqa, rhoend = 1e-12, tolPwrss = 1e-13), and prints per gated row
# |chi2_frozen / chi2_tight - 1|. The constant is the largest, at full digits.
#
# Needs lme4, car and jsonlite. Run from the repository root:
#   Rscript validation/tools/prep/car_glmm_wald_reference_error.R

suite_dir <- normalizePath(file.path(dirname(sub(
  "--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "..", ".."))
suppressMessages({
  library(lme4)
  library(car)
  library(jsonlite)
})
cat(R.version.string, " lme4", as.character(packageVersion("lme4")),
    " car", as.character(packageVersion("car")), "\n")

name <- "anova_car_glmm_sim_factorial_bern"
manifest <- fromJSON(file.path(suite_dir, "manifest.json"), simplifyDataFrame = FALSE)
entry <- Filter(function(e) identical(e$name, name), manifest$inference_references)[[1]]
mem <- entry$members[[1]]
frozen <- fromJSON(file.path(suite_dir, "goldens", "inference", "anova", paste0(name, ".json")),
                   simplifyDataFrame = FALSE)
data <- read.csv(file.path(suite_dir, entry$data), stringsAsFactors = FALSE)
for (f in unlist(entry$factors)) data[[f]] <- factor(data[[f]])
sum_cols <- unlist(entry$contr_sum)

fit <- function(control, contr_sum) {
  contrasts <- if (contr_sum) setNames(rep(list("contr.sum"), length(sum_cols)), sum_cols)
  glmer(as.formula(mem$formula), data = data, family = binomial(link = mem$link),
        nAGQ = mem$nAGQ, control = control, contrasts = contrasts)
}
as_frozen <- glmerControl(tolPwrss = mem$tolPwrss)
tight <- glmerControl(optimizer = "bobyqa", optCtrl = list(rhoend = 1e-12),
                      tolPwrss = mem$tolPwrss)

worst <- 0
for (tab in list(list("type2", 2, FALSE), list("type3_sum", 3, TRUE))) {
  rows <- Filter(function(r) r$term != "(Intercept)", frozen[[tab[[1]]]]$rows)
  want <- setNames(vapply(rows, `[[`, 0, "statistic"), vapply(rows, `[[`, "", "term"))
  repro <- Anova(fit(as_frozen, tab[[3]]), type = tab[[2]])[names(want), "Chisq"]
  got <- Anova(fit(tight, tab[[3]]), type = tab[[2]])[names(want), "Chisq"]
  cat(sprintf("%-9s repro %.3e\n", tab[[1]], max(abs(repro / want - 1))))
  for (i in seq_along(want)) {
    err <- abs(want[[i]] / got[i] - 1)
    worst <- max(worst, err)
    cat(sprintf("%-9s %-5s frozen %.17g  tight %.17g  error %.17g\n", tab[[1]],
                names(want)[i], want[[i]], got[i], err))
  }
}
cat(sprintf("CAR_GLMM_WALD_REL %.17g\n", worst))
