# Survey weights (survey_weights =, cWeights =, survey_scaling =): the argument checks, the rows
# dropped with a missing weight, the summary's wording and the refusals of a
# pseudo-likelihood. The numbers are the kernel's. Mirrors
# glmm-py/tests/test_survey.py - change together.

svy_pseudo <- "pseudo-likelihood, so likelihood-ratio tests do not apply"

# A binomial frame of 12 groups of 8 rows with unconditional level-1 weights
# w1 and group weights w2, as glmm-rs/src/orchestrate/fit_tests.rs builds it.
svy_data <- function() {
  i <- 0:95
  j <- i %/% 8L
  u <- c(-0.9, 0.4, 0.1, -0.3, 0.8, -0.5, 0.6, -0.1, 0.3, -0.7, 0.2, 0.5)[j + 1L]
  x <- sin(1.7 * i + 0.3)
  t <- 0.618034 * i + 0.1
  w2 <- 1 + 0.25 * (j %% 4L)
  data.frame(
    y = as.numeric(t - floor(t) < 1 / (1 + exp(-(0.5 * x + u)))),
    x = x,
    z = 1 + 0.5 * x + 0.3 * u + 0.4 * cos(2.3 * i),
    g = sprintf("s%02d", j),
    w1 = w2 * (1 + 0.5 * (i %% 3L)),
    w2 = w2
  )
}

svy_fit <- function(d, formula = y ~ x + (1 | g), family = binomial(), ...) {
  suppressWarnings(fastglmm(formula, d, family = family, survey_weights = c("w1", "w2"), ...))
}

svy_m <- svy_fit(svy_data())

test_that("survey_weights needs two or more names", {
  for (bad in list("w1", c("w1", NA), 1:2)) {
    expect_error(fastglmm(y ~ x + (1 | g), svy_data(), family = binomial(),
                          survey_weights = bad),
                 "survey_weights must be two or more column names of data", fixed = TRUE)
  }
})

test_that("survey_weights names must be columns", {
  expect_error(fastglmm(y ~ x + (1 | g), svy_data(), family = binomial(),
                        survey_weights = c("w1", "nope")),
               "not found in data: nope", fixed = TRUE)
})

test_that("a factor weight column is refused by name", {
  d <- svy_data()
  d$w1 <- factor(d$w1)
  expect_error(svy_fit(d), "^survey_weights must be a numeric array")
})

test_that("an infinite weight gets the kernel's refusal, naming its row", {
  d <- svy_data()
  d$w1[4] <- Inf
  expect_error(svy_fit(d), "survey_weights level1 must be within [1e-100, 1e100] (row 4,", fixed = TRUE)
})

test_that("cWeights must be TRUE or FALSE", {
  expect_error(svy_fit(svy_data(), cWeights = NA), "cWeights must be TRUE or FALSE",
               fixed = TRUE)
})

test_that("cWeights needs survey_weights", {
  expect_error(fastglmm(y ~ x + (1 | g), svy_data(), family = binomial(), cWeights = TRUE),
               "cWeights = TRUE needs survey_weights", fixed = TRUE)
})

test_that("a short weight column in a list is refused, not recycled", {
  d <- as.list(svy_data())
  d$w1 <- d$w1[1:48]
  expect_error(svy_fit(d), "columns have mismatched lengths", fixed = TRUE)
})

test_that("survey_scaling must be a known value", {
  expect_error(svy_fit(svy_data(), survey_scaling = "Size"),
               'survey_scaling must be "none", "size" or "effective", got "Size"', fixed = TRUE)
})

test_that("survey_scaling needs survey_weights", {
  expect_error(fastglmm(y ~ x + (1 | g), svy_data(), family = binomial(), survey_scaling = "size"),
               "^survey_scaling needs survey_weights$")
})

test_that("survey_scaling reaches the kernel and the summary", {
  expect_identical(svy_m$survey$scaling, "none")
  lines <- c(size = "Weights: w1 (rows), w2 (g), rows scaled to g size",
             effective = "Weights: w1 (rows), w2 (g), rows scaled to effective size")
  for (scaling in names(lines)) {
    ms <- svy_fit(svy_data(), survey_scaling = scaling)
    expect_identical(ms$survey$scaling, scaling)
    expect_false(identical(as.numeric(logLik(ms)), as.numeric(logLik(svy_m))))
    expect_true(any(capture.output(summary(ms)) == lines[[scaling]]))
  }
})

test_that("cbind response is refused", {
  d <- svy_data()
  d$s <- d$y + 1
  d$f <- 2
  expect_error(svy_fit(d, cbind(s, f) ~ x + (1 | g)), "must be 0 or 1", fixed = TRUE)
})

test_that("the level-2 refusal names the group by its label", {
  d <- svy_data()
  d$w2[28] <- 2 * d$w2[28]  # the fourth row of group s03
  expect_error(svy_fit(d), "\\(group s03 of g: .* on row 28\\)")
})

test_that("cWeights gives the same fit", {
  d <- svy_data()
  d$w1 <- d$w1 / d$w2
  mc <- svy_fit(d, cWeights = TRUE)
  # Twin searches from inputs that differ by round-off: glmm against glmm.
  gap <- abs(fixef(mc) - fixef(svy_m)) / sqrt(diag(vcov(svy_m)))
  expect_true(all(gap <= SE_FRAC_OWN), info = paste(gap, collapse = " "))
})

test_that("subset and na.action drop rows from both weight columns", {
  d <- svy_data()
  d$w1[6] <- NA
  expect_warning(
    dropped <- fastglmm(y ~ x + (1 | g), d, family = binomial(),
                        survey_weights = c("w1", "w2")),
    "or a survey weight had a missing value", class = "fastglmm_rows_dropped_na")
  want <- svy_fit(svy_data()[-6, ])
  expect_identical(dropped$nobs, 95L)
  expect_identical(fixef(dropped), fixef(want))
  sub <- svy_fit(svy_data(), subset = seq_len(96) != 6)
  expect_identical(fixef(sub), fixef(want))
})

test_that("summary labels the fit", {
  out <- capture.output(summary(svy_m))
  expect_true(any(out == "Survey-weighted fit (pseudo-likelihood), 2 levels"))
  expect_true(any(out == "Weights: w1 (rows), w2 (g)"))
  expect_true(any(out == "Fixed effects (SE: sandwich (CR1)):"))
  expect_true(any(grepl("z value", out, fixed = TRUE)))
  expect_true(any(grepl("Std.Error", out, fixed = TRUE)))
  expect_false(any(grepl("AIC", out, fixed = TRUE)))
  printed <- capture.output(print(svy_m))
  expect_true(any(printed == "Survey-weighted fit (pseudo-likelihood), 2 levels"))
  expect_true(any(printed == "Fixed effects (SE: sandwich (CR1)):"))
  expect_true(any(grepl("pseudo log Lik", capture.output(print(logLik(svy_m))), fixed = TRUE)))
})

test_that("AIC and BIC are NA", {
  expect_true(is.na(AIC(svy_m)))
  expect_true(is.na(BIC(svy_m)))
  expect_true(is.na(glance(svy_m)$AIC))
  expect_true(is.na(glance(svy_m)$BIC))
  expect_true(is.na(deviance(svy_m)))
  expect_identical(svy_m$se_type, "robust")
})

test_that("survey is NULL on an ordinary fit and named on a survey fit", {
  m0 <- suppressWarnings(fastglmm(y ~ x + (1 | g), svy_data(), family = binomial()))
  expect_null(m0$survey)
  expect_identical(rownames(svy_m$survey$vcov), c("(Intercept)", "x", "g.(Intercept)"))
  expect_identical(colnames(svy_m$survey$vcov), rownames(svy_m$survey$vcov))
  expect_identical(svy_m$survey$n_groups, c(g = 12L))
  expect_identical(svy_m$survey$levels, "g")
  expect_identical(names(svy_m$survey$estimate), rownames(svy_m$survey$vcov))
  expect_identical(unname(svy_m$survey$estimate[1:2]), unname(fixef(svy_m)))
  expect_identical(svy_m$survey$variance,
                   c("(Intercept)" = FALSE, x = FALSE, "g.(Intercept)" = TRUE))
})

test_that("contrast_test() takes an L over the survey parameters", {
  # The group variance of this fit is held at 0, so its sandwich row is NaN.
  b <- svy_m$survey$estimate[["x"]]
  tab <- contrast_test(svy_m, c(0, 1, 0), rhs = b + 1)
  expect_identical(names(tab), c("Chisq", "Df", "Pr(>Chisq)"))
  expect_rel(tab$Chisq, 1 / svy_m$survey$vcov[["x", "x"]], EXACT_REL)
  held <- contrast_test(svy_m, c(0, 0, 1), rhs = 0.5)
  # NA, not NaN: the table blanks an untested cell.
  expect_true(is.na(held$Chisq))
  expect_true(any(grepl("contrast: The parameter g.(Intercept) was held fixed in the fit",
                        attr(held, "heading"), fixed = TRUE)))
  expect_error(contrast_test(svy_m, c(0, 0, 1)),
               "the hypothesis sets the variance g.(Intercept) to 0, which is not above 0",
               fixed = TRUE)
  expect_error(contrast_test(svy_m, numeric(4)),
               "L must have 2 columns, one per coefficient, aliased ones included, or 3, one per survey parameter",
               fixed = TRUE)
})

test_that("LRT and two-fit anova refuse", {
  m0 <- suppressWarnings(fastglmm(y ~ 1 + (1 | g), svy_data(), family = binomial()))
  expect_error(anova(svy_fit(svy_data(), anova_test = "LRT"), test = "LRT"), svy_pseudo,
               fixed = TRUE)
  expect_error(anova(svy_m, m0), svy_pseudo, fixed = TRUE)
  expect_error(anova(m0, svy_m), svy_pseudo, fixed = TRUE)
})

test_that("simulate refuses", {
  expect_error(simulate(svy_m), "not available on a survey-weighted fit", fixed = TRUE)
})

test_that("ranef(condVar = TRUE) names the survey fit", {
  expect_error(ranef(svy_m, condVar = TRUE), "a survey-weighted fit has no conditional variances",
               fixed = TRUE)
})

svy_r2_not_shown <- "R2 is not shown on survey-weighted fits"

test_that("a random-intercept binomial fit gives the ICC and no R2", {
  expect_error(r2(svy_m), "R2 is not available on a survey-weighted fit", fixed = TRUE)
  i <- icc(svy_m)
  expect_true(is.nan(i[["unadjusted"]]))
  out <- capture.output(summary(svy_m))
  at <- which(out == sprintf("Adjusted ICC: %.3f", i[["adjusted"]]))
  expect_length(at, 1L)
  expect_identical(out[at + 1L], svy_r2_not_shown)
  expect_false(any(grepl("Marginal R2", out, fixed = TRUE)))
})

test_that("ICC refusals leave the summary without values", {
  for (case in list(
    list(z ~ x + (1 + x | g), gaussian(),
         "the ICC of a random-slope model is not available on a survey-weighted fit"),
    list(y ~ x + (1 | g), poisson(), "the ICC is not available on a Poisson survey-weighted fit")
  )) {
    m <- svy_fit(svy_data(), case[[1]], case[[2]])
    expect_error(icc(m), case[[3]], fixed = TRUE)
    expect_error(r2(m), "R2 is not available", fixed = TRUE)
    out <- capture.output(summary(m))
    expect_true(any(out == svy_r2_not_shown))
    expect_false(any(grepl("ICC:", out, fixed = TRUE)))
    expect_false(any(grepl("need a refit", out, fixed = TRUE)))
  }
})

test_that("profile intervals refuse", {
  mg <- svy_fit(svy_data(), z ~ x + (1 | g), gaussian())
  expect_error(confint(mg, method = "profile"), svy_pseudo, fixed = TRUE)
})

test_that("a singular survey fit prints its labels and warning", {
  d <- svy_data()
  d$z <- d$z - ave(d$z, d$g)
  expect_warning(
    mg <- fastglmm(z ~ x + (1 | g), d, survey_weights = c("w1", "w2")),
    class = "fastglmm_singular")
  expect_true(mg$singular)
  out <- capture.output(summary(mg))
  expect_true(any(out == "Survey-weighted fit (pseudo-likelihood), 2 levels"))
  expect_true(any(out == "Fixed effects (SE: sandwich (CR1)):"))
  expect_true(any(grepl("boundary (singular) fit", out, fixed = TRUE)))
})

test_that("contrasts are sandwich Wald", {
  # A two-row contrast is the Wald chi-squared on the sandwich vcov, and
  # pairwise rows are z tests on it, whatever the stored fit carries.
  d <- svy_data()
  d$f <- sprintf("f%d", 0:95 %% 3L)
  fit <- svy_fit(d, y ~ x + f + (1 | g))
  nm <- names(fixef(fit))
  L <- diag(length(nm))[match(c("x", "ff1"), nm), , drop = FALSE]
  b <- L %*% fixef(fit)
  v <- L %*% vcov(fit) %*% t(L)
  tab <- contrast_test(fit, L)
  expect_identical(names(tab), c("Chisq", "Df", "Pr(>Chisq)"))
  expect_rel(tab$Chisq[1], drop(t(b) %*% solve(v, b)), EXACT_REL)
  expect_identical(tab$Df[1], 2)
  pw <- pairwise(fit, "f", adjust = "none")
  expect_true(all(is.infinite(pw$df)))
  expect_true("z.ratio" %in% names(pw))
})

# A binomial frame of 6 schools of 3 classes of 6 rows, as
# glmm-rs/src/orchestrate/fit_tests.rs builds it, class labels c0 to c2
# repeating across schools. c1, c2, c3 are the conditional weights and w1,
# w2, w3 their products from the top, in the order cWeights = TRUE
# multiplies them.
svy3_data <- function() {
  i <- 0:107
  s <- i %/% 18L
  cl <- (i %/% 6L) %% 3L
  u <- c(-0.6, 0.3, 0.1, -0.2, 0.5, -0.4)[s + 1L]
  x <- sin(1.3 * i + 0.2)
  t <- 0.618034 * i + 0.1
  c3 <- 1 + 0.5 * (s %% 3L)
  c2 <- 1 + 0.25 * ((s + cl) %% 2L)
  c1 <- 1 + 0.5 * (i %% 3L)
  w2 <- c2 * c3
  data.frame(
    y = as.numeric(t - floor(t) < 1 / (1 + exp(-(0.4 * x + u + 0.3 * (cl - 1))))),
    x = x,
    school = sprintf("s%02d", s),
    class = sprintf("c%d", cl),
    c1 = c1, c2 = c2, c3 = c3,
    w1 = c1 * w2, w2 = w2, w3 = c3
  )
}

svy3_formula <- y ~ x + (1 | school/class)

svy3_fit <- function(d, formula = svy3_formula, weights = c("w1", "w2", "w3"), ...) {
  fastglmm(formula, d, family = binomial(), survey_weights = weights, ...)
}

test_that("three levels fit with quadrature, no fallback warning", {
  # The class variance of this fit is held at 0, so it warns of a singular fit.
  suppressWarnings(expect_no_warning(m <- svy3_fit(svy3_data(), nAGQ = 13),
                                     class = "fastglmm_agq_fallback"))
  expect_equal(m$nAGQ, 13L)
  expect_false("agq_fallback" %in% m$warnings$kind)
  expect_identical(m$survey$n_groups, c(school = 6L, "school:class" = 18L))
  expect_identical(m$survey$levels, c("school:class", "school"))
  expect_identical(m$survey$weights, c("w1", "w2", "w3"))
  expect_false(m$survey$conditional)
  out <- capture.output(summary(m))
  expect_true(any(out == "Survey-weighted fit (pseudo-likelihood), 3 levels"))
  expect_true(any(out == "Weights: w1 (rows), w2 (school:class), w3 (school)"))
  mc <- suppressWarnings(
    svy3_fit(svy3_data(), weights = c("c1", "c2", "c3"), cWeights = TRUE, nAGQ = 13))
  # The same products of the same rows reach the kernel.
  expect_equal(as.numeric(logLik(mc)), as.numeric(logLik(m)), tolerance = EXACT_REL)
  expect_true(mc$survey$conditional)
  expect_true(any(capture.output(print(mc)) ==
                    "Weights: c1 (rows), c2 (school:class), c3 (school), conditional"))
})

test_that("crossed groupings are refused by name", {
  d <- svy3_data()
  # The last three rows of each class unit u get label k{u+3}, so k3 has rows
  # in schools s00 and s01.
  i <- 0:107
  u <- i %/% 6L
  d$class <- sprintf("k%d", ifelse(i %% 6L < 3L, u, (u + 3L) %% 18L))
  expect_error(
    svy3_fit(d, y ~ x + (1 | school) + (1 | class)),
    paste0("survey_weights need nested grouping factors: class is not nested in school ",
           "(class 'k3' is in school 's00' and 's01'). If class labels repeat across school, ",
           "write (1 | school/class)"),
    fixed = TRUE)
})

test_that("groupings with the same groups are refused by name", {
  d <- svy3_data()
  unit <- (0:107) %/% 6L
  d$room <- sprintf("r%02d", unit)
  d$desk <- sprintf("d%02d", unit)
  expect_error(
    svy3_fit(d, y ~ x + (1 | room) + (1 | desk)),
    paste0("survey_weights need grouping factors that group the rows differently; room and ",
           "desk group them the same way"),
    fixed = TRUE)
})

test_that("the level-3 refusal names the group by its label", {
  d <- svy3_data()
  d$w3[41] <- 2 * d$w3[41]  # a row of school s02 (rows 37 to 54)
  expect_error(
    svy3_fit(d),
    paste0("survey_weights level3 must be the same on every row of a group (group s02 of ",
           "school: 2e0 on its first row, 4e0 on row 41)"),
    fixed = TRUE)
})

# A Gaussian frame of 4 districts of 3 schools of 3 classes of 4 rows, as
# glmm-rs/src/orchestrate/fit_tests.rs builds it, labels unique in the whole
# frame. c1 to c4 are the conditional weights and w1 to w4 their products
# from the top, in the order cWeights = TRUE multiplies them.
svy4_data <- function() {
  i <- 0:143
  d <- i %/% 36L
  k <- i %/% 12L
  m <- i %/% 4L
  x <- sin(1.1 * i + 0.4)
  y <- 0.5 * x + c(-0.8, 0.3, 0.6, -0.1)[d + 1L] + 0.4 * sin(2.3 * k + 1) +
    0.3 * cos(1.7 * m) + 0.5 * sin(3.7 * i + 0.2)
  c4 <- 1 + 0.5 * (d %% 2L)
  c3 <- 1 + 0.25 * (k %% 3L)
  c2 <- 1 + 0.5 * (m %% 2L)
  c1 <- 1 + 0.25 * (i %% 4L)
  w3 <- c3 * c4
  w2 <- c2 * w3
  data.frame(
    y = y, yb = as.numeric(y > 0), x = x,
    district = sprintf("d%d", d), school = sprintf("s%02d", k), class = sprintf("c%02d", m),
    c1 = c1, c2 = c2, c3 = c3, c4 = c4,
    w1 = c1 * w2, w2 = w2, w3 = w3, w4 = c4
  )
}

test_that("four levels fit on a Gaussian model", {
  d <- svy4_data()
  f <- y ~ x + (1 | class) + (1 | school) + (1 | district)
  m <- fastglmm(f, d, survey_weights = c("w1", "w2", "w3", "w4"))
  expect_identical(m$survey$n_groups, c(class = 36L, school = 12L, district = 4L))
  expect_identical(m$survey$levels, c("class", "school", "district"))
  expect_true(any(capture.output(summary(m)) ==
                    "Survey-weighted fit (pseudo-likelihood), 4 levels"))
  mc <- fastglmm(f, d, survey_weights = c("c1", "c2", "c3", "c4"), cWeights = TRUE)
  # The same products of the same rows reach the kernel.
  expect_equal(as.numeric(logLik(mc)), as.numeric(logLik(m)), tolerance = EXACT_REL)
})

test_that("four levels are refused on a binomial model", {
  expect_error(
    fastglmm(yb ~ x + (1 | class) + (1 | school) + (1 | district), svy4_data(),
             family = binomial(), survey_weights = c("w1", "w2", "w3", "w4")),
    paste0("survey_weights on a binomial or Poisson model take at most three levels (two ",
           "grouping factors), as in WeMix; this model has 4"),
    fixed = TRUE)
})

test_that("weights takes a column name", {
  d <- svy_data()
  by_name <- fastglmm(z ~ x + (1 | g), d, weights = "w1")
  by_values <- fastglmm(z ~ x + (1 | g), d, weights = w1)
  expect_identical(fixef(by_name), fixef(by_values))
  expect_error(fastglmm(z ~ x + (1 | g), d, weights = "nope"),
               "column(s) not found in data: nope", fixed = TRUE)
})

test_that("weights with two names points to survey_weights", {
  expect_error(
    fastglmm(z ~ x + (1 | g), svy_data(), weights = c("w1", "w2")),
    paste0("weights takes one column: precision weights or binomial trial counts, as in lme4. ",
           "For sampling weights at each level (WeMix's `weights`), use ",
           'survey_weights = c("w1", "w2")'),
    fixed = TRUE)
})

test_that("a text weight column is not read as column names", {
  d <- svy_data()
  d$wt <- as.character(d$w1)
  expect_error(fastglmm(z ~ x + (1 | g), d, weights = wt),
               "weights must be a numeric array", fixed = TRUE)
})
