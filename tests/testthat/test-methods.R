# Method contracts: VarCorr's vech -> SD/correlation math, vcov/confint
# consistency, the Gamma() link trap, and the accessors' shapes.

test_that("VarCorr returns SD/correlation-scale components for a slope model", {
  d <- benchmark_data(seed = 101, family = "binomial",
                      tau0 = 0.8, tau1 = 0.5, rho = 0.3)
  fit <- fastglmm(y ~ t + d + t:d + (1 + t | g), d, family = binomial())
  vc <- VarCorr(fit)
  expect_named(vc, "g")
  v <- vc$g
  expect_equal(dim(v), c(2L, 2L))
  expect_equal(rownames(v), c("(Intercept)", "t"))
  # The matrix itself is the covariance its attributes describe.
  sd <- attr(v, "stddev")
  corr <- attr(v, "correlation")
  expect_identical(dimnames(corr), list(c("(Intercept)", "t"), c("(Intercept)", "t")))
  expect_rel(unname(sd), unname(sqrt(diag(v))), EXACT_REL)
  expect_rel(corr[2, 1], v[2, 1] / (sd[[1]] * sd[[2]]), EXACT_REL)
  # The vech -> SD/correlation math, against hand-computed values. A q = 2
  # block is symmetric in (row, column), so q = 3 is the case that can see a
  # transposed index.
  sc <- fastglmm:::.stddev_corr(c(4, 1, 1.25))
  expect_rel(sc$stddev, c(2, sqrt(1.25)), EXACT_REL)
  expect_rel(sc$correlation[2, 1], 1 / (2 * sqrt(1.25)), EXACT_REL)
  expect_rel(sc$correlation[1, 2], sc$correlation[2, 1], EXACT_REL)
  # vech is column-major lower-triangular: (v00, v10, v20, v11, v21, v22),
  # here sd = (1, 2, 3) with correlations r10 = 0.5, r20 = -0.25, r21 = 0.1.
  sc3 <- fastglmm:::.stddev_corr(c(1, 1, -0.75, 4, 0.6, 9))
  expect_rel(sc3$stddev, c(1, 2, 3), EXACT_REL)
  expect_rel(sc3$correlation,
             rbind(c(1, 0.5, -0.25), c(0.5, 1, 0.1), c(-0.25, 0.1, 1)),
             EXACT_REL)
  expect_error(fastglmm:::.stddev_corr(c(1, 2)), "is not a valid vech")
})

test_that("vcov is named by the coefficients and se is its sqrt-diagonal", {
  d <- benchmark_data(seed = 102, family = "poisson", beta = c(0, 0.5, 0.3, 0.1))
  fit <- fastglmm(y ~ t + d + t:d + (1 | g), d, family = poisson())
  v <- vcov(fit)
  expect_equal(dim(v), c(4L, 4L))
  expect_identical(dimnames(v), list(names(fixef(fit)), names(fixef(fit))))
  expect_rel(unname(sqrt(diag(v))), unname(fit$se), EXACT_REL)
})

test_that("the Gamma() link trap: object honored, string means log", {
  set.seed(21)
  d <- data.frame(x = rnorm(80))
  d$y <- rgamma(80, shape = 4, rate = 4 / exp(0.3 + 0.5 * d$x))
  fit_str <- fastglmm(y ~ x, d, family = "gamma")
  expect_equal(fit_str$family$link, "log")
  fit_obj <- fastglmm(y ~ x, d, family = Gamma()) # R's default: inverse
  expect_equal(fit_obj$family$link, "inverse")
  ref <- glm(y ~ x, data = d, family = Gamma(link = "log"))
  expect_within_se(unname(fixef(fit_str)), unname(coef(ref)), fit_str$se)
  # sigma() for a Gamma GLM is sqrt(phi), phi the Pearson dispersion
  # summary(glm) reports (Sum(w r^2) / (n - p)).
  expect_rel(sigma(fit_str)^2, summary(ref)$dispersion, NO_SE_REL)
  # The other half of the trap: fit_obj used the inverse link, so its
  # coefficients must match glm() on the inverse link, not the log one.
  ref_inv <- glm(y ~ x, data = d, family = Gamma(link = "inverse"))
  expect_within_se(unname(fixef(fit_obj)), unname(coef(ref_inv)), fit_obj$se)
})

test_that("summary prints 'Dispersion (phi, ML)' for a Gamma GLMM", {
  set.seed(25)
  n_g <- 60L
  m <- 10L
  g <- factor(rep(seq_len(n_g), each = m))
  x <- rnorm(n_g * m)
  u0 <- rnorm(n_g, sd = 0.3)
  eta <- 0.5 + 0.2 * x + u0[as.integer(g)]
  y <- rgamma(n_g * m, shape = 4, rate = 4 / exp(eta))
  d <- data.frame(y = y, x = x, g = g)
  fit <- fastglmm(y ~ x + (1 | g), d, family = Gamma(link = "log"))
  out <- paste(capture.output(print(summary(fit))), collapse = "\n")
  expect_true(grepl("Dispersion (phi, ML):", out, fixed = TRUE))
})

test_that("summary prints 'Dispersion (phi, fixed)' when dispersion is held", {
  set.seed(23)
  d <- data.frame(x = rnorm(80))
  d$y <- rgamma(80, shape = 4, rate = 4 / exp(0.3 + 0.5 * d$x))
  fit <- fastglmm(y ~ x, d, family = "gamma", dispersion = 2.5)
  expect_rel(fit$dispersion, 2.5, EXACT_REL)
  out <- paste(capture.output(print(summary(fit))), collapse = "\n")
  expect_true(grepl("Dispersion (phi, fixed): 2.5", out, fixed = TRUE))
})

test_that("sigma is fixed at 1 for binomial/poisson (lme4 agreement)", {
  d <- benchmark_data(seed = 104, family = "binomial")
  fit <- fastglmm(y ~ t + (1 | g), d, family = binomial())
  expect_identical(sigma(fit), 1)
})

test_that("gaussian sigma matches lm on a fixed-only fit", {
  set.seed(22)
  d <- data.frame(x = rnorm(100))
  d$y <- 1 + 2 * d$x + rnorm(100, sd = 0.7)
  fit <- fastglmm(y ~ x, d)
  ref <- lm(y ~ x, data = d)
  expect_rel(sigma(fit), sigma(ref), EXACT_REL)
})

test_that("a gaussian LMM's VarCorr carries sigma as sc and prints a Residual row", {
  set.seed(106)
  g <- factor(rep(1:40, each = 8))
  x <- rnorm(320)
  d <- data.frame(y = 1 + 0.5 * x + rnorm(40, sd = 0.9)[as.integer(g)] +
                    rnorm(320, sd = 0.6),
                  x = x, g = g)
  fit <- fastglmm(y ~ x + (1 | g), d)
  vc <- VarCorr(fit)
  expect_rel(attr(vc, "sc"), sigma(fit), EXACT_REL)
  expect_match(paste(capture.output(print(vc)), collapse = "\n"), "Residual")
})

test_that("VarCorr omits the Residual row on a non-gaussian mixed fit", {
  d <- benchmark_data(seed = 116, family = "binomial")
  fit <- fastglmm(y ~ t + (1 | g), d, family = binomial())
  vc <- VarCorr(fit)
  # phi==1 families carry no free residual scale (see VarCorr.fastglmm), so
  # the sc attribute is NA and print.VarCorr.fastglmm's is.finite(sc) guard
  # must take its false branch.
  expect_true(is.na(attr(vc, "sc")))
  expect_false(grepl("Residual", paste(capture.output(print(vc)), collapse = "\n")))
})

test_that("VarCorr prints a diverged binomial mixed fit, which has no variance rows", {
  set.seed(1)
  x <- rnorm(80)
  d <- data.frame(x = x, y = as.numeric(x > 0), g = factor(rep(1:10, each = 8)))
  fit <- suppressWarnings(fastglmm(y ~ x + (1 | g), d, family = binomial()))
  expect_false(fit$converged)
  expect_identical(capture.output(print(VarCorr(fit))), "No variance estimates.")
})

test_that("VarCorr prints a NaN correlation as NA", {
  # A correlation next to an SD at 0 is NaN; the Python port prints NA too.
  v <- structure(matrix(c(4, 0, 0, 0), 2), stddev = c("(Intercept)" = 2, Days = 0),
                 correlation = matrix(c(1, NaN, NaN, 1), 2), term_index = c(1L, 1L))
  vc <- structure(list(Subject = v), class = "VarCorr.fastglmm", sc = NA_real_)
  out <- capture.output(print(vc))
  expect_identical(strsplit(trimws(out[3]), " +")[[1]], c("Days", "0", "NA"))
})

test_that("accessors: nobs, formula, family, model.frame", {
  d <- benchmark_data(seed = 105, family = "binomial")
  fit <- fastglmm(y ~ t + d + (1 | g), d, family = binomial())
  expect_equal(nobs(fit), nrow(d))
  expect_s3_class(formula(fit), "formula")
  expect_equal(deparse(formula(fit)), "y ~ t + d + (1 | g)")
  expect_s3_class(family(fit), "family")
  expect_equal(family(fit)$family, "binomial")
  mf <- model.frame(fit)
  expect_setequal(names(mf), c("y", "t", "d", "g"))
})

test_that("update() takes a new formula or a changed argument", {
  set.seed(1)
  g <- factor(rep(1:10, each = 6))
  x <- rnorm(60)
  z <- rnorm(60)
  y <- 1 + 0.5 * x + rnorm(10)[as.integer(g)] + rnorm(60)
  d <- data.frame(y, x, z, g)
  m <- fastglmm(y ~ x + (1 | g), d)
  m_z <- update(m, . ~ . + z)
  expect_equal(deparse(formula(m_z)), "y ~ x + (1 | g) + z")
  expect_identical(m_z$beta, fastglmm(y ~ x + (1 | g) + z, d)$beta)
  # The updated fit's call must not carry the previous fit along.
  expect_identical(environment(m_z$call$formula), globalenv())
  m_ml <- update(m, REML = FALSE)
  expect_s3_class(m_ml, "fastglmm")
  expect_false(m_ml$reml)
})

test_that("isSingular(fastglmm fit) works with no other package attached", {
  # The point of fastglmm declaring its own isSingular generic (rather than
  # only registering on lme4's, as fixef/ranef/VarCorr do on nlme's): this
  # must keep working with nothing but fastglmm loaded, lme4 installed or
  # not. Runs in its own Rscript subprocess (see the load-order test below
  # for why), and does not need lme4 installed at all - the case this
  # checks never reaches isSingular.default.
  skip_on_os("windows") # Rscript path/quoting below targets a POSIX shell
  `%||%` <- function(x, y) if (is.null(x)) y else x

  script <- paste(
    "library(fastglmm);",
    "d <- data.frame(y = rnorm(60), x = rnorm(60), g = factor(rep(1:10, 6)));",
    "fit <- suppressWarnings(fastglmm(y ~ x + (1 | g), d));",
    "cat(is.logical(isSingular(fit)))"
  )
  out <- system2("Rscript", c("-e", shQuote(script)), stdout = TRUE, stderr = TRUE)
  expect_equal(attr(out, "status") %||% 0L, 0L, info = paste(out, collapse = "\n"))
  expect_equal(out[length(out)], "TRUE")
})

test_that("isSingular() on a class it cannot handle errors instead of recursing", {
  # isSingular.default forwards only for a merMod object (and only when
  # lme4 is already loaded); anything else, e.g. isSingular(1), must reach
  # the plain error naming the class, not lme4's own S4 default (which
  # calls UseMethod("isSingular") again and would recurse without the
  # merMod check). No lme4 needed for this: the case it forwards to lme4
  # for is checked with a real merMod fit in tools/generic-load-order.R.
  expect_error(isSingular(1), "does not know how to handle.*numeric")
  expect_error(isSingular("x"), "does not know how to handle.*character")
})

test_that("isSingular(tol =) warns that tol is not used", {
  d <- benchmark_data(seed = 104, family = "binomial")
  fit <- fastglmm(y ~ t + (1 | g), d, family = binomial())
  expect_warning(
    v <- isSingular(fit, tol = 1e-4),
    paste("tol is not used: isSingular() on a fastglmm fit returns its singular",
          "flag, which is TRUE when a variance component is at zero or a",
          "random-effect standard deviation is at most 1e-3 times the fit's largest."),
    fixed = TRUE, class = "fastglmm_argument_ignored")
  expect_identical(v, isSingular(fit))
  expect_no_warning(isSingular(fit))
})

# The load-order dispatch checks against a real merMod object (both orders,
# fixef/ranef/VarCorr/isSingular) need lme4 actually installed, which CI
# deliberately does not have - they live in tools/generic-load-order.R,
# run by hand, next to acceptance-vs-lme4.R. isSingular's own no-lme4-at-all
# case is the test above, which does not need lme4 and so stays here.

test_that("summary prints lme4's blocks in lme4's order", {
  d <- benchmark_data(seed = 106, family = "binomial")
  fit <- fastglmm(y ~ t + (1 | g), d, family = binomial())
  out <- capture.output(print(fit))
  expect_true(any(grepl("Laplace", out)))
  expect_true(any(grepl("groups:  g, 60", out, fixed = TRUE)))
  sout <- paste(capture.output(print(summary(fit))), collapse = "\n")
  order <- c(
    "Generalized linear mixed model", "Formula: y ~ t + (1 | g)", "   Data: d",
    "AIC", "BIC", "logLik", "deviance", "df.resid",
    "Scaled residuals:", "Min", "1Q", "Median", "3Q", "Max",
    "Random effects:", "Variance", "Std.Dev.",
    "Number of obs: 600, groups:  g, 60",
    "Fixed effects:", "Pr(>|z|)",
    "Correlation of Fixed Effects:",
    "Optimizer evaluations:"
  )
  pos <- vapply(order, function(s) regexpr(s, sout, fixed = TRUE)[1], 0)
  expect_true(all(pos > 0), info = paste(names(pos)[pos <= 0], collapse = ", "))
  expect_equal(pos, sort(pos))
  # No REML line on an ML fit, and no test footer: z is a GLMM's test.
  expect_false(grepl("REML criterion", sout, fixed = TRUE))
  expect_false(grepl("Satterthwaite", sout, fixed = TRUE))
  expect_false(grepl("Wald z", sout, fixed = TRUE))
})

test_that("a declared, unused grouping level is not counted as a group", {
  # lme4 drops a grouping level with no rows before counting groups (its
  # `ngrps`), so the printed count must match the number of levels that
  # actually appear in the data, not the number of declared factor levels.
  set.seed(118)
  g <- factor(sample(1:5, 40, replace = TRUE), levels = 1:6) # level 6 unused
  d <- data.frame(y = rnorm(40), x = rnorm(40), g = g)
  fit <- suppressWarnings(fastglmm(y ~ x + (1 | g), d))
  expect_equal(nlevels(g), 6L)
  expect_equal(length(unique(g)), 5L)
  out <- capture.output(print(fit))
  expect_true(any(grepl("groups:  g, 5", out, fixed = TRUE)))
  sout <- paste(capture.output(print(summary(fit))), collapse = "\n")
  expect_true(grepl("groups:  g, 5", sout, fixed = TRUE))
})

test_that("summary on a gaussian LMM prints the REML criterion, not AIC", {
  d <- benchmark_data(seed = 107, family = "poisson")
  d$yg <- d$y + rnorm(nrow(d))
  fit <- fastglmm(yg ~ t + (1 | g), d)
  expect_true(attr(logLik(fit), "REML"))
  s <- summary(fit)
  expect_named(s$criterion, "REML criterion at convergence")
  expect_rel(unname(s$criterion), -2 * as.numeric(logLik(fit)), EXACT_REL)
  sout <- paste(capture.output(print(s)), collapse = "\n")
  expect_true(grepl("REML criterion at convergence:", sout, fixed = TRUE))
  expect_false(grepl("AIC", sout, fixed = TRUE))
  expect_true(grepl("Residual", sout, fixed = TRUE))
  # Scaled residuals are (y - mu) / sigma, quantiles type 7.
  r <- (fit$y - fitted(fit)) / sigma(fit)
  expect_rel(unname(s$scaled_residuals), unname(quantile(r, c(0, .25, .5, .75, 1))),
             EXACT_REL)
})

test_that("print and summary on a non-mixed fit skip the random-effects block", {
  set.seed(115)
  d <- data.frame(x = rnorm(50))
  d$y <- 1 + 2 * d$x + rnorm(50, sd = 0.5)
  fit <- fastglmm(y ~ x, d)
  out <- capture.output(print(fit))
  expect_true(any(grepl("Number of obs: 50", out, fixed = TRUE)))
  expect_false(any(grepl("Random effects:", out, fixed = TRUE)))
  expect_false(any(grepl("groups:", out, fixed = TRUE)))

  sout <- paste(capture.output(print(summary(fit))), collapse = "\n")
  expect_true(grepl("Number of obs: 50", sout, fixed = TRUE))
  expect_false(grepl("Random effects:", sout, fixed = TRUE))
  expect_false(grepl("groups:", sout, fixed = TRUE))
})

test_that("print shows a small coefficient, not 0", {
  set.seed(115)
  d <- data.frame(x = rnorm(50, sd = 1e4))
  d$y <- 1 + 3e-5 * d$x + rnorm(50, sd = 0.01)
  fit <- fastglmm(y ~ x, d)
  out <- capture.output(print(fit))
  expect_true(any(grepl("e-05", out, fixed = TRUE)), info = paste(out, collapse = "\n"))
})

test_that("summary prints NA for the p-value of an infinite z", {
  set.seed(115)
  d <- data.frame(x = rnorm(50))
  d$y <- rbinom(50, 1, plogis(d$x))
  fit <- fastglmm(y ~ x, d, family = binomial())
  fit$se[2] <- 0
  s <- summary(fit)
  expect_true(is.infinite(s$coefficients[2, "z value"]))
  expect_true(is.na(s$coefficients[2, "Pr(>|z|)"]))
  out <- capture.output(print(s))
  # The coefficient row; a later "x" row is the correlation table's.
  row <- grep("^x ", out, value = TRUE)[1]
  expect_match(row, "NA *$")
})

test_that("a failed mixed fit keeps the mixed title and the groups line, with no df.residual", {
  set.seed(1)
  d <- data.frame(y = 1, x = rnorm(60), g = factor(rep(1:6, each = 10)))
  fit <- suppressWarnings(fastglmm(y ~ x + (1 | g), d))
  expect_false(fit$converged)
  s <- capture.output(summary(fit))
  expect_identical(s[1], "Linear mixed model fit by REML [fastglmm] ")
  expect_true(any(s == "Number of obs: 60, groups:  g, 6"))
  expect_false(any(grepl("Random effects:", s, fixed = TRUE)))
  p <- capture.output(print(fit))
  expect_true(any(p == "Number of obs: 60, groups:  g, 6"))
  expect_true(is.na(glance(fit)$df.residual))
  # The ML criterion row's df.resid is NA, as in glance() and the Python port.
  ml <- suppressWarnings(fastglmm(y ~ x + (1 | g), d, REML = FALSE))
  df_resid <- summary(ml)$criterion[["df.resid"]]
  expect_true(is.na(df_resid) && !is.nan(df_resid))
})

test_that("VarCorr correlations print at 2 dp", {
  d <- benchmark_data(seed = 101, family = "binomial",
                      tau0 = 0.8, tau1 = 0.5, rho = 0.3)
  fit <- fastglmm(y ~ t + d + t:d + (1 + t | g), d, family = binomial())
  out <- capture.output(print(VarCorr(fit)))
  # The Corr cell is the last token of the slope row; Std.Dev. keeps its
  # own `digits`, so only that cell is held to two decimals.
  slope <- grep("^\\s+t\\s", out, value = TRUE)
  expect_length(slope, 1L)
  corr <- sub(".*\\s", "", trimws(slope))
  expect_match(corr, "^-?[0-9]\\.[0-9]{2}$")
})

test_that("summary of an uncorrelated slope prints no correlation", {
  # As lme4: a correlation is printed only between two columns of one term,
  # and (t || g) is two terms.
  d <- benchmark_data(seed = 101, family = "binomial",
                      tau0 = 0.8, tau1 = 0.5, rho = 0.3)
  slope_row <- function(formula) {
    out <- capture.output(print(summary(fastglmm(formula, d, family = binomial()))))
    re <- out[seq(which(out == "Random effects:"), which(out == "Fixed effects:"))]
    strsplit(trimws(grep("^\\s+t\\s", re, value = TRUE)), "\\s+")[[1]]
  }
  expect_length(slope_row(y ~ t + (t || g)), 3L) # Name, Variance, Std.Dev.
  expect_length(slope_row(y ~ t + (1 + t | g)), 4L) # and Corr
})

test_that("as.data.frame(VarCorr()) gives lme4's columns and rows", {
  m <- fastglmm(Reaction ~ Days + (Days | Subject), sleep_data())
  vc <- VarCorr(m)
  s <- vc$Subject
  df <- as.data.frame(vc)
  expect_identical(names(df), c("grp", "var1", "var2", "vcov", "sdcor"))
  expect_identical(nrow(df), 4L)
  expect_identical(df$grp, c("Subject", "Subject", "Subject", "Residual"))
  expect_identical(df$var1, c("(Intercept)", "Days", "(Intercept)", NA))
  expect_identical(df$var2, c(NA, NA, "Days", NA))
  expect_rel(df$vcov, c(s[1, 1], s[2, 2], s[2, 1], attr(vc, "sc")^2), EXACT_REL)
  expect_rel(df$sdcor, unname(c(attr(s, "stddev"), attr(s, "correlation")[2, 1],
                                attr(vc, "sc"))), EXACT_REL)

  # q = 4 tells column-major from row-major order; q = 2 and 3 cannot.
  v <- diag(4)
  dimnames(v) <- list(letters[1:4], letters[1:4])
  attr(v, "stddev") <- stats::setNames(rep(1, 4), letters[1:4])
  attr(v, "correlation") <- diag(4)
  attr(v, "term_index") <- rep(1L, 4)
  hand <- as.data.frame(structure(list(g = v), class = "VarCorr.fastglmm",
                                  sc = NA_real_))
  expect_identical(hand$var1, c("a", "b", "c", "d", "a", "a", "a", "b", "b", "c"))
  expect_identical(hand$var2, c(NA, NA, NA, NA, "b", "c", "d", "c", "d", "d"))

  # Two terms of one grouping are uncorrelated: no covariance row.
  d <- benchmark_data(seed = 101, family = "binomial",
                      tau0 = 0.8, tau1 = 0.5, rho = 0.3)
  two <- as.data.frame(VarCorr(fastglmm(y ~ t + (1 | g) + (0 + t | g), d,
                                        family = binomial())))
  expect_identical(nrow(two), 2L)
  expect_identical(two$grp, c("g", "g"))
  expect_true(all(is.na(two$var2)))

  expect_error(as.data.frame(vc, order = "lower.tri"))
})

test_that("logLik carries df/nobs/REML and feeds AIC/BIC", {
  d <- benchmark_data(seed = 108, family = "binomial")
  fit <- fastglmm(y ~ t + (1 | g), d, family = binomial())
  ll <- logLik(fit)
  expect_s3_class(ll, "logLik")
  expect_true(is.finite(as.numeric(ll)))
  # p fixed effects + one RE variance; binomial estimates no dispersion.
  expect_equal(attr(ll, "df"), 3L)
  expect_equal(attr(ll, "nobs"), nrow(d))
  expect_false(attr(ll, "REML"))
  expect_rel(AIC(fit), -2 * as.numeric(ll) + 2 * attr(ll, "df"), EXACT_REL)
  expect_rel(BIC(fit), -2 * as.numeric(ll) + log(nrow(d)) * attr(ll, "df"), EXACT_REL)
})

test_that("ranef and fitted return lme4-shaped values on a Gaussian LMM", {
  # The R side is a pure renderer — the kernel owns the block layout, so what
  # this checks is the reshape and the names. The layout itself is tested
  # crate-side. Gaussian because the LMM paths are what gained conditional
  # modes; benchmark_data only makes binomial/poisson.
  set.seed(2026)
  n_g <- 40L
  m <- 8L
  g <- factor(rep(seq_len(n_g), each = m))
  t <- rnorm(n_g * m)
  u0 <- rnorm(n_g, sd = 1)
  u1 <- rnorm(n_g, sd = 0.7)
  y <- 1 + 2 * t + u0[as.integer(g)] + u1[as.integer(g)] * t +
    rnorm(n_g * m, sd = 0.5)
  d <- data.frame(y = y, t = t, g = g)
  fit <- fastglmm(y ~ t + (1 + t | g), d)
  expect_true(fit$converged)

  re <- ranef(fit)
  expect_named(re, "g")
  expect_s3_class(re$g, "data.frame")
  expect_equal(dim(re$g), c(n_g, 2L))
  expect_equal(colnames(re$g), c("(Intercept)", "t"))
  expect_setequal(rownames(re$g), levels(g))
  expect_true(any(re$g[["t"]] != 0))
  # The data.frame is a reshape of the kernel's flat block, not a second
  # computation — and a transposed reshape would still have the right dim().
  expect_rel(as.numeric(t(as.matrix(re$g))),
             fit$ranef_blocks[[1]]$values, EXACT_REL)

  fv <- fitted(fit)
  expect_length(fv, nrow(d))
  expect_equal(names(fv), rownames(d))
  # Xbeta + Zb: the residual variance is 0.5^2, so fitted must track y far
  # better than the fixed part alone does.
  fixed_only <- fit$beta[[1]] + fit$beta[[2]] * t
  expect_lt(sum((y - fv)^2), sum((y - fixed_only)^2))
})

test_that("names after subset= and an NA drop follow the original rows on a tibble", {
  skip_if_not_installed("tibble")
  set.seed(4)
  n <- 60
  d <- data.frame(y = rnorm(n), x = rnorm(n), g = sample(paste0("G", 1:6), n, TRUE))
  d$y[3] <- NA
  m_df <- suppressWarnings(fastglmm(y ~ x + (1 | g), d, subset = x > 0))
  m_tb <- suppressWarnings(fastglmm(y ~ x + (1 | g), tibble::as_tibble(d), subset = x > 0))
  expect_identical(names(fitted(m_tb)), names(fitted(m_df)))
  expect_identical(names(residuals(m_tb)), names(residuals(m_df)))
  expect_identical(names(predict(m_tb)), names(predict(m_df)))
  expect_identical(rownames(simulate(m_tb, seed = 1)), rownames(simulate(m_df, seed = 1)))
  expect_identical(names(fitted(m_tb))[1], as.character(which(d$x > 0 & !is.na(d$y))[1]))
  # A data.frame keeps its own row names.
  rownames(d) <- paste0("r", seq_len(n))
  m_rn <- suppressWarnings(fastglmm(y ~ x + (1 | g), d, subset = x > 0))
  expect_identical(names(fitted(m_rn)), rownames(d)[which(d$x > 0 & !is.na(d$y))])
})

test_that("diagnostics is additive: the top-level names keep working", {
  d <- benchmark_data(seed = 111, family = "binomial")
  fit <- fastglmm(y ~ t + (1 | g), d, family = binomial())
  expect_named(fit$diagnostics,
               c("converged", "singular", "aliased", "boundary", "pinned",
                 "notes"))
  # One report, two reading paths - the top-level names are unchanged.
  expect_identical(fit$converged, fit$diagnostics$converged)
  expect_identical(fit$singular, fit$diagnostics$singular)
  expect_identical(fit$aliased, fit$diagnostics$aliased)
  expect_true(fit$converged)
  # This fixture has a real group effect, so nothing pins - assert that, not
  # the set of every value the mapper can emit.
  expect_equal(fit$diagnostics$boundary, "interior")
  expect_identical(fit$diagnostics$pinned, list(FALSE))
  expect_length(fit$diagnostics$notes, 0L)
})

test_that("a q >= 2 pin is named even though its stddev is not zero", {
  # Mirrors the Python port's test of the same name: on a grouping with
  # q >= 2 the pin fixes the Cholesky DIAGONAL while the reported stddev is
  # sqrt(offdiag^2 + diag^2), so it lands at ~1e-6, not at 0. The resulting
  # 2x2 covariance block is then rank 1 (one Cholesky diagonal pinned to
  # zero), so the correlation is exactly +/-1 by construction - not a
  # rounding artifact. lme4 reports the same exact 1.000 on this design.
  # Reading `pinned` names the component.
  #
  # Design mirrors the Rust fit::common_tests::diagnostics_pinned_aligns_with_varcorr_blocks:
  # 16 clusters x 16 rows, a real fixed slope but zero cluster-varying slope,
  # residual a +/-0.8 period-4 quadrature block against x's +/-1 alternation so
  # every cluster has sum(resid) = 0 and sum(x*resid) = 0 exactly. The REML
  # slope-variance MLE is then 0 while the planted cluster intercepts keep the
  # intercept component interior.
  nc <- 16L
  per <- 16L
  set.seed(5)
  u0 <- 0.6 * rnorm(nc)
  rows <- expand.grid(k = 0:(per - 1L), c = 0:(nc - 1L))
  x <- ifelse(rows$k %% 2L == 0L, 1, -1)
  e <- ifelse((rows$k %/% 2L) %% 2L == 0L, 0.8, -0.8)
  d <- data.frame(y = 0.5 + 0.4 * x + u0[rows$c + 1L] + e, x = x,
                  g = factor(paste0("g", rows$c)))

  fit <- expect_pinned_boundary_fit(
    function() fastglmm(y ~ x + (1 + x | g), d),
    "x in g"
  )
  expect_equal(fit$diagnostics$boundary, "at_boundary")
  # The SLOPE component is the pinned one, aligned with the varcorr block.
  expect_equal(fit$diagnostics$pinned, list(c(FALSE, TRUE)))

  vc <- VarCorr(fit)$g
  sd <- attr(vc, "stddev")
  expect_length(fit$diagnostics$pinned[[1L]], length(sd))
  # The pinned slot is negligible against its sibling but is NOT exactly 0.
  expect_false(sd[[2L]] == 0)
  expect_lt(sd[[2L]] / sd[[1L]], 1e-6)
})

test_that("a pin is named on a sparse-route fit too", {
  # A slope-carrying extra grouping routes the fit to the sparse solver, which
  # assembles its Fit outside the dense mappers. `g` carries no signal, so its
  # single component pins; the residual is centred within each `g` level so
  # not even sampling noise leaves it spurious between-level variance. Mirrors
  # the Python port's test_pinned_detail_is_reported_on_a_sparse_route_fit.
  n <- 240L
  set.seed(7)
  g <- (seq_len(n) - 1L) %% 12L
  h <- (seq_len(n) - 1L) %/% 12L
  x <- runif(n, -1, 1)
  noise <- 0.1 * runif(n, -0.5, 0.5)
  for (lvl in 0:11) {
    sel <- g == lvl
    noise[sel] <- noise[sel] - mean(noise[sel])
  }
  d <- data.frame(
    y = 1 + 0.75 * x + sin(h * 0.37) + cos(h * 0.91) * x + noise,
    x = x, g = factor(paste0("g", g)), h = factor(paste0("h", h))
  )

  fit <- expect_pinned_boundary_fit(
    function() fastglmm(y ~ x + (1 | g) + (1 + x | h), d),
    "\\(Intercept\\) in g"
  )
  expect_equal(fit$diagnostics$pinned, list(TRUE, c(FALSE, FALSE)))
  # One flag per stddev, per block - the alignment glmm-bind's singular_message walks.
  for (nm in names(VarCorr(fit))) {
    sd <- attr(VarCorr(fit)[[nm]], "stddev")
    expect_length(fit$diagnostics$pinned[[match(nm, names(VarCorr(fit)))]],
                  length(sd))
  }
})

test_that("an ill-conditioned design warns with its own condition class", {
  # x = [1, a, a+delta] with delta living entirely on rows weighted 1e-11:
  # full-rank raw, so nothing is dropped, and near-singular once weighted - the
  # case only the fit can see (mirrors the Rust
  # diagnostics_ill_conditioned_note_through_fit_cold).
  n <- 60L
  split <- 40L
  a <- ((seq_len(n) - 1L) * 13L) %% 17L - 8
  b <- a + ifelse(seq_len(n) <= split, 0, 1)
  d <- data.frame(
    y = 0.5 + 1.3 * a + 0.477 * b + ((seq_len(n) - 1L) %% 3L - 1),
    a = a, b = b,
    wt = ifelse(seq_len(n) <= split, 1, 1e-11)
  )

  cond <- NULL
  fit <- withCallingHandlers(
    fastglmm(y ~ a + b, d, weights = wt, weight_power = 1),
    fastglmm_diagnostic = function(cnd) {
      cond <<- cnd
      invokeRestart("muffleWarning")
    }
  )
  # Caught by CLASS, not by message text - that is the point of the class.
  expect_s3_class(cond, "fastglmm_ill_conditioned")
  expect_s3_class(cond, "fastglmm_diagnostic")
  expect_match(conditionMessage(cond), "b is almost a combination of other columns")

  expect_identical(fit$warnings$tier, "caution")
  expect_identical(fit$warnings$kind, "ill_conditioned")
  expect_identical(fit$warnings$title, "Nearly collinear columns")

  expect_true(fit$converged)
  expect_false(any(fit$aliased)) # flagged, not dropped
  expect_length(fit$diagnostics$notes, 1L)
  note <- fit$diagnostics$notes[[1L]]
  expect_equal(note$kind, "ill_conditioned")
  expect_equal(note$columns, 3L) # 1-based into names(): "b"
  expect_equal(names(fit$beta)[note$columns], "b")

  # Negative case: the same design at unit weights raises no note at all.
  clean <- fastglmm(y ~ a + b, d)
  expect_length(clean$diagnostics$notes, 0L)
})

test_that("rank-deficient designs mirror lme4's NA coefficients", {
  d <- benchmark_data(seed = 108, family = "binomial")
  d$t2 <- d$t # aliased copy
  fit <- fastglmm(y ~ t + t2 + (1 | g), d, family = binomial())
  expect_true(fit$aliased[["t2"]])
  expect_true(is.na(fixef(fit)[["t2"]]))
  expect_true(fit$converged)
})

test_that("the fit keeps the lowered response and the data name", {
  d <- benchmark_data(seed = 110, family = "binomial")
  fit <- fastglmm(y ~ t + (1 | g), d, family = binomial())
  expect_equal(unname(fit$y), as.double(d$y))
  expect_equal(fit$data_name, "d")
})

test_that("residuals: response and pearson, nothing else", {
  d <- benchmark_data(seed = 111, family = "poisson")
  fit <- fastglmm(y ~ t + (1 | g), d, family = poisson())
  r <- residuals(fit)
  expect_rel(unname(r), unname(fit$y - fitted(fit)), EXACT_REL)
  rp <- residuals(fit, type = "pearson")
  expect_rel(unname(rp), unname((fit$y - fitted(fit)) / sqrt(fitted(fit))), EXACT_REL)
  expect_error(residuals(fit, type = "deviance"), "response.*pearson")
})

test_that("pearson residuals stay finite at extreme means", {
  # V = mu^2 (Gamma) and mu^3 (inverse Gaussian) leave the double range here;
  # sqrt(V) does not. Expected: (y - mu) / sqrt(phi * V).
  fit <- structure(list(family_name = "gamma", dispersion = 0.5, weights = NULL,
                        y = c(1.5e200, 1e-200), fitted = c(1e200, 2e-200),
                        frame = data.frame(i = 1:2)),
                   class = "fastglmm")
  expect_rel(unname(residuals(fit, type = "pearson")), c(sqrt(0.5), -sqrt(0.5)),
             EXACT_REL)
  fit$family_name <- "inversegaussian"
  fit$dispersion <- 0.25
  fit$y <- c(2e150, 2e-150)
  fit$fitted <- c(1e150, 1e-150)
  expect_rel(unname(residuals(fit, type = "pearson")), c(2e-75, 2e75), EXACT_REL)
})

test_that("tidy() and glance() dispatch through generics/broom", {
  d <- benchmark_data(seed = 112, family = "binomial")
  fit <- fastglmm(y ~ t + d + (1 | g), d, family = binomial())
  td <- tidy(fit)
  expect_s3_class(td, "data.frame")
  expect_named(td, c("term", "estimate", "std.error", "statistic", "p.value"))
  expect_equal(td$term, names(fixef(fit)))
  expect_rel(td$estimate, unname(fixef(fit)), EXACT_REL)
  expect_rel(td$statistic, unname(fixef(fit) / fit$se), EXACT_REL)
  expect_rel(td$p.value, unname(summary(fit)$coefficients[, "Pr(>|z|)"]), EXACT_REL)
  gl <- glance(fit)
  expect_equal(nrow(gl), 1L)
  expect_named(gl, c("nobs", "logLik", "AIC", "BIC", "deviance", "df.residual", "REML"))
  expect_rel(gl$AIC, AIC(fit), EXACT_REL)
  expect_rel(gl$BIC, BIC(fit), EXACT_REL)
  expect_rel(gl$df.residual, nobs(fit) - fit$df, EXACT_REL)
  expect_false(gl$REML)
  # The whole point of registering on generics: downstream packages call
  # broom::tidy(), which is generics::tidy re-exported.
  skip_if_not_installed("broom")
  expect_rel(broom::tidy(fit), td, EXACT_REL)
  expect_rel(broom::glance(fit), gl, EXACT_REL)
})

test_that("glance() returns AIC/BIC on a REML fit and says so", {
  d <- benchmark_data(seed = 113, family = "poisson")
  d$yg <- d$y + rnorm(nrow(d))
  fit <- fastglmm(yg ~ t + (1 | g), d)
  gl <- glance(fit)
  expect_true(gl$REML)
  expect_rel(gl$AIC, -2 * fit$loglik + 2 * fit$df, EXACT_REL)
  expect_rel(gl$deviance, -2 * fit$loglik, EXACT_REL)
})

test_that("warm start (lme4's start=) reaches the kernel", {
  # Started at the cold fit's own optimum, the search only has to confirm it:
  # 7 evaluations against the cold search's 11 or 12 (measured 2026-10-07).
  # The margin is what makes this a test of the start arriving. A start merely
  # near the optimum (theta = 0.5 here) takes within one evaluation of the cold
  # search, and that one evaluation flips with round-off: a 1-ulp change in
  # the t column or a reassociated PIRLS sum moves either count by one.
  d <- benchmark_data(seed = 109, family = "binomial")
  cold <- fastglmm(y ~ t + (1 | g), d, family = binomial())
  theta_hat <- sqrt(as.numeric(VarCorr(cold)[[1]]))
  warm <- fastglmm(y ~ t + (1 | g), d, family = binomial(),
                   start = list(beta = unname(fixef(cold)), theta = theta_hat))
  expect_within_se(unname(fixef(warm)), unname(fixef(cold)), cold$se, SE_FRAC_OWN)
  expect_lt(warm$n_eval, cold$n_eval - 2L)
})

test_that("the gradient search fields cross the port", {
  # A random-slope LMM searches theta with BFGS; OLS runs no theta search.
  d <- benchmark_data(seed = 115, family = "poisson")
  u0 <- rnorm(nlevels(d$g))
  u1 <- rnorm(nlevels(d$g), sd = 2)
  d$yg <- 1 + d$t + u0[as.integer(d$g)] + u1[as.integer(d$g)] * d$t +
    rnorm(nrow(d), sd = 0.5)
  routed <- fastglmm(yg ~ t + (t | g), d)
  expect_gt(routed$n_grad, 0)
  expect_true(routed$outer_stop %in% c("fdelta", "pgrad", "noise_floor",
                                       "line_search", "max_iter",
                                       "grad_unavailable", "non_finite"))
  expect_true(is.finite(routed$outer_decrement))
  plain <- fastglmm(yg ~ t, d)
  expect_identical(plain$n_grad, 0)
  expect_identical(plain$outer_stop, NA_character_)
  expect_true(is.nan(plain$outer_decrement))
})

# A Gaussian random-intercept fixture: 40 groups of 8.
lmm_data <- function(seed = 131) {
  set.seed(seed)
  g <- factor(rep(1:40, each = 8))
  x <- rnorm(320)
  data.frame(y = 1 + 0.5 * x + rnorm(40, sd = 0.9)[as.integer(g)] + rnorm(320, sd = 0.6),
             x = x, z = rnorm(320), g = g)
}

test_that("a Gaussian LMM summary has lmerTest's columns with the crate's df and p", {
  fit <- fastglmm(y ~ x + z + (1 | g), lmm_data())
  expect_identical(fit$df_method, "satterthwaite")
  s <- summary(fit)
  expect_identical(colnames(s$coefficients),
                   c("Estimate", "Std. Error", "df", "t value", "Pr(>|t|)"))
  expect_rel(s$coefficients[, "df"], fit$coef_df, EXACT_REL)
  expect_rel(s$coefficients[, "Pr(>|t|)"], fit$coef_p, EXACT_REL)
  expect_rel(s$coefficients[, "t value"], fixef(fit) / fit$se, EXACT_REL)
  expect_true(all(is.finite(fit$coef_df) & fit$coef_df > 0))
  # The crate's p is the t tail on the row's df.
  expect_rel(unname(fit$coef_p),
             unname(2 * pt(-abs(fixef(fit) / fit$se), fit$coef_df)), EXACT_REL)
  out <- capture.output(print(s))
  expect_true(any(grepl("^ +Estimate Std. Error +df t value Pr\\(>\\|t\\|\\)", out)))
  expect_identical(tail(out, 1L),
                   "t tests use Satterthwaite degrees of freedom.")
})

test_that("tidy() has a df column exactly where summary() has one", {
  lmm <- fastglmm(y ~ x + (1 | g), lmm_data())
  td <- tidy(lmm)
  expect_named(td, c("term", "estimate", "std.error", "statistic", "df", "p.value"))
  cf <- summary(lmm)$coefficients
  expect_rel(td$df, unname(cf[, "df"]), EXACT_REL)
  expect_rel(td$statistic, unname(cf[, "t value"]), EXACT_REL)
  expect_rel(td$p.value, unname(cf[, "Pr(>|t|)"]), EXACT_REL)

  ols <- fastglmm(y ~ x, lmm_data())
  td <- tidy(ols)
  expect_named(td, c("term", "estimate", "std.error", "statistic", "p.value"))
  cf <- summary(ols)$coefficients
  expect_rel(td$statistic, unname(cf[, "t value"]), EXACT_REL)
  expect_rel(td$p.value, unname(cf[, "Pr(>|t|)"]), EXACT_REL)
})

test_that("an OLS summary is summary.lm's: t on n - p, sigma and R-squared footer", {
  d <- lmm_data()
  fit <- fastglmm(y ~ x + z, d)
  ref <- lm(y ~ x + z, d)
  expect_identical(fit$df_method, "residual")
  cf <- summary(fit)$coefficients
  expect_identical(colnames(cf), c("Estimate", "Std. Error", "t value", "Pr(>|t|)"))
  expect_rel(unname(cf), unname(coef(summary(ref))), EXACT_REL)
  expect_rel(unname(fit$coef_df), rep(317, 3), EXACT_REL)
  out <- trimws(capture.output(print(summary(fit))))
  lm_out <- trimws(capture.output(print(summary(ref))))
  for (start in c("Residual standard error:", "Multiple R-squared:")) {
    expect_identical(out[startsWith(out, start)], lm_out[startsWith(lm_out, start)],
                     info = start)
  }
  expect_false(any(grepl("Satterthwaite|Wald z|df not computed", out)))
})

test_that("R-squared matches summary.lm on weighted, no-intercept and offset fits", {
  d <- lmm_data()
  d$w <- rep(c(0.5, 1, 2, 4), length.out = nrow(d))
  d$o <- 0.3 * d$z
  cases <- list(
    weighted = list(fit = fastglmm(y ~ x + z, d, weights = w, weight_power = 1),
                    ref = lm(y ~ x + z, d, weights = w)),
    no_intercept = list(fit = fastglmm(y ~ 0 + x + z, d), ref = lm(y ~ 0 + x + z, d)),
    offset = list(fit = fastglmm(y ~ x, d, offset = o), ref = lm(y ~ x, d, offset = o)),
    offset_term = list(fit = fastglmm(y ~ x + offset(o), d), ref = lm(y ~ x + offset(o), d))
  )
  for (nm in names(cases)) {
    fit <- cases[[nm]]$fit
    s_ref <- summary(cases[[nm]]$ref)
    expect_rel(fit$r_squared, s_ref$r.squared, EXACT_REL, info = nm)
    expect_rel(fit$adj_r_squared, s_ref$adj.r.squared, EXACT_REL, info = nm)
    expect_rel(fit$rss, sum(stats::weighted.residuals(cases[[nm]]$ref)^2),
               EXACT_REL, info = nm)
  }
  one <- fastglmm(y ~ 1, d)
  expect_identical(c(one$r_squared, one$adj_r_squared), c(0, 0))
  lmm <- fastglmm(y ~ x + (1 | g), d)
  expect_true(is.nan(lmm$r_squared) && is.nan(lmm$adj_r_squared) && is.nan(lmm$rss))
})

test_that("a Gamma GLM prints t on n - p, with its df in the dispersion line", {
  set.seed(24)
  d <- data.frame(x = rnorm(80))
  d$y <- rgamma(80, shape = 4, rate = 4 / exp(0.3 + 0.5 * d$x))
  fit <- fastglmm(y ~ x, d, family = "gamma")
  ref <- glm(y ~ x, data = d, family = Gamma(link = "log"))
  cf <- summary(fit)$coefficients
  expect_identical(colnames(cf), c("Estimate", "Std. Error", "t value", "Pr(>|t|)"))
  # t = beta / SE carries both bands: 0.01 SE on beta, NO_SE_REL on the SE. The
  # p-value band is that t band carried through the tail on the same df; the
  # df are glm's exactly.
  t_ref <- unname(coef(summary(ref))[, "t value"])
  t_band <- SE_FRAC + NO_SE_REL * abs(t_ref)
  expect_true(all(abs(unname(cf[, "t value"]) - t_ref) <= t_band))
  p <- unname(cf[, "Pr(>|t|)"])
  df <- df.residual(ref)
  expect_true(all(p >= 2 * pt(-(abs(t_ref) + t_band), df) &
                    p <= 2 * pt(-(abs(t_ref) - t_band), df)))
  expect_rel(unname(fit$coef_df), rep(df, 2), EXACT_REL)
  out <- paste(capture.output(print(summary(fit))), collapse = "\n")
  expect_match(out, "Dispersion \\(phi, Pearson\\): [0-9.]+ on 78 degrees of freedom")
  expect_false(grepl("R-squared", out, fixed = TRUE))
  held <- fastglmm(y ~ x, d, family = "gamma", dispersion = 0.25)
  expect_identical(held$df_method, "none")
  expect_identical(colnames(summary(held)$coefficients)[3:4], c("z value", "Pr(>|z|)"))
})

test_that("satterthwaite = FALSE: an LMM tests with z and says so; OLS and Gamma keep t", {
  d <- lmm_data()
  expect_no_warning(fit <- fastglmm(y ~ x + (1 | g), d, satterthwaite = FALSE))
  expect_identical(fit$df_method, "disabled")
  expect_true(all(is.nan(fit$coef_df)) && all(is.nan(fit$coef_p)))
  s <- summary(fit)
  expect_identical(colnames(s$coefficients),
                   c("Estimate", "Std. Error", "z value", "Pr(>|z|)"))
  expect_rel(s$coefficients[, "Pr(>|z|)"], 2 * pnorm(-abs(fixef(fit) / fit$se)),
             EXACT_REL)
  expect_identical(tail(capture.output(print(s)), 1L), "df not computed (satterthwaite = FALSE)")
  expect_message(ci <- confint(fit), "df not computed (satterthwaite = FALSE)", fixed = TRUE)
  expect_rel(ci[, 2], fixef(fit) + qnorm(0.975) * fit$se, EXACT_REL)
  on <- fastglmm(y ~ x + (1 | g), d)
  expect_identical(fixef(fit), fixef(on))

  ols <- fastglmm(y ~ x, d, satterthwaite = FALSE)
  expect_identical(ols$df_method, "residual")
  expect_identical(colnames(summary(ols)$coefficients)[3], "t value")
  set.seed(24)
  dg <- data.frame(x = rnorm(80))
  dg$y <- rgamma(80, shape = 4, rate = 4 / exp(0.3 + 0.5 * dg$x))
  expect_identical(fastglmm(y ~ x, dg, family = "gamma", satterthwaite = FALSE)$df_method,
                   "residual")
  expect_error(fastglmm(y ~ x, d, satterthwaite = "no"),
               "satterthwaite must be TRUE or FALSE, got the string \"no\"", fixed = TRUE)
})

test_that("after a failed pass the summary tests with z and the intervals are normal", {
  fit <- fastglmm(y ~ x + (1 | g), lmm_data())
  fit$df_method <- "failed"
  fit$coef_df[] <- NaN
  fit$coef_p[] <- NaN
  cf <- summary(fit)$coefficients
  expect_identical(colnames(cf), c("Estimate", "Std. Error", "z value", "Pr(>|z|)"))
  expect_silent(ci <- confint(fit))
  expect_rel(ci[, 1], fixef(fit) - qnorm(0.975) * fit$se, EXACT_REL)
  out <- capture.output(print(summary(fit)))
  expect_false(any(grepl("Satterthwaite degrees of freedom|df not computed", out)))
})

test_that("confint takes the t quantile on each row's df, as confint.lm does", {
  d <- lmm_data()
  ols <- fastglmm(y ~ x + z, d)
  expect_rel(confint(ols), confint(lm(y ~ x + z, d)), EXACT_REL)
  expect_rel(confint(fastglmm(y ~ x, d, weights = rep(1:2, 160), weight_power = 1)),
             confint(lm(y ~ x, d, weights = rep(1:2, 160))), EXACT_REL)
  expect_rel(confint(ols, parm = "x", level = 0.9),
             confint(lm(y ~ x + z, d), parm = "x", level = 0.9), EXACT_REL)

  lmm <- fastglmm(y ~ x + z + (1 | g), d)
  a <- c(0.025, 0.975)
  want <- fixef(lmm) + lmm$se * t(vapply(lmm$coef_df, function(v) qt(a, v), a))
  expect_rel(unname(confint(lmm)), unname(want), EXACT_REL)
  expect_identical(colnames(confint(lmm)), c("2.5 %", "97.5 %"))
  expect_error(confint(lmm, level = 1), "level must be a number strictly between 0 and 1",
               fixed = TRUE)
  expect_error(confint(lmm, level = NA), "level must be a number, got NA", fixed = TRUE)
})

test_that("an aliased coefficient gives an NA interval", {
  d <- lmm_data()
  d$x2 <- 2 * d$x
  fit <- suppressWarnings(fastglmm(y ~ x + x2, d))
  ci <- confint(fit)
  expect_true(all(is.na(ci["x2", ])))
  expect_true(all(is.finite(ci[c("(Intercept)", "x"), ])))
})

# Profile-likelihood intervals: the crate computes them; this checks the names
# and shapes the port gives them.
test_that("confint(method = \"profile\") gives lme4's row names and takes parm and level", {
  m <- fastglmm(Reaction ~ Days + (Days | Subject), sleep_data())
  ci <- confint(m, method = "profile")
  expect_identical(rownames(ci), c("sd_(Intercept)|Subject", "cor_Days.(Intercept)|Subject",
                                   "sd_Days|Subject", "sigma", "(Intercept)", "Days"))
  expect_identical(colnames(ci), c("2.5 %", "97.5 %"))
  expect_true(all(ci[, 1] < ci[, 2]))

  beta <- confint(m, parm = "beta_", method = "profile")
  expect_identical(rownames(beta), c("(Intercept)", "Days"))
  expect_rel(beta, ci[5:6, ], EXACT_REL, ignore_attr = "notes")

  s <- confint(m, parm = "sigma", level = 0.9, method = "profile")
  expect_identical(dimnames(s), list("sigma", c("5 %", "95 %")))
  expect_true(ci["sigma", 1] < s[1, 1] && s[1, 2] < ci["sigma", 2])

  expect_error(confint(m, parm = "nope", method = "profile"),
               "\"nope\".*\"sd_Days\\|Subject\"")
})

test_that("confint(method = \"profile\") names a NaN row in its notes", {
  # No group variance: the fit pins both SDs at 0, so the correlation between
  # them is not identified.
  set.seed(2)
  x <- runif(96)
  d <- data.frame(y = 1 + 0.5 * x + 0.3 * runif(96), x = x, g = factor(rep(1:12, each = 8)))
  fit <- suppressWarnings(fastglmm(y ~ x + (x | g), d))
  ci <- confint(fit, method = "profile")
  expect_true(all(is.na(ci["cor_x.(Intercept)|g", ])))
  notes <- attr(ci, "notes")
  expect_identical(notes[1], "Profile intervals on the ML fit; the REML fit was refitted by ML.")
  expect_identical(sum(startsWith(notes, "cor_x.(Intercept)|g: ")), 1L)
})

# AIC()/BIC() refuse only the comparisons that are always wrong: a REML fit
# beside an ML fit, and REML fits with different fixed effects.
reml_ic_fits <- function() {
  d <- lmm_data()
  d$h <- factor(rep(1:8, 40))
  d$y <- d$y + rnorm(8, sd = 0.7)[as.integer(d$h)]
  list(d = d,
       m0 = fastglmm(y ~ x + (1 | g), d),
       m1 = fastglmm(y ~ x + (1 | g) + (1 | h), d),
       m2 = fastglmm(y ~ x + z + (1 | g), d))
}

test_that("AIC and BIC on one REML fit return the value stats computes", {
  m <- reml_ic_fits()$m0
  expect_true(m$reml)
  expect_rel(AIC(m), getS3method("AIC", "default")(m), EXACT_REL)
  expect_rel(AIC(m, k = 3), getS3method("AIC", "default")(m, k = 3), EXACT_REL)
  expect_rel(BIC(m), getS3method("BIC", "default")(m), EXACT_REL)
})

test_that("AIC and BIC compare REML fits with the same fixed part as stats does", {
  f <- reml_ic_fits()
  m0 <- f$m0
  m1 <- f$m1
  ic <- AIC(m0, m1)
  expect_named(ic, c("df", "AIC"))
  expect_rel(ic, getS3method("AIC", "default")(m0, m1), EXACT_REL)
  expect_rel(BIC(m0, m1), getS3method("BIC", "default")(m0, m1), EXACT_REL)
  # The fixed part is a set of terms, not a spelling.
  m1b <- fastglmm(y ~ 1 + x + (1 | g) + (1 | h), f$d)
  expect_rel(AIC(m0, m1b), getS3method("AIC", "default")(m0, m1b), EXACT_REL)
  # Three fits with one fixed part are allowed: one row per fit.
  ic3 <- AIC(m0, m1, m1b)
  expect_s3_class(ic3, "data.frame")
  expect_named(ic3, c("df", "AIC"))
  expect_identical(rownames(ic3), c("m0", "m1", "m1b"))
  expect_equal(ic3$df, c(m0$df, m1$df, m1b$df))
  expect_rel(ic3$AIC, c(AIC(m0), AIC(m1), AIC(m1b)), EXACT_REL)
})

test_that("AIC and BIC refuse REML fits with different fixed parts, every pair checked", {
  f <- reml_ic_fits()
  m0 <- f$m0
  m1 <- f$m1
  m2 <- f$m2
  msg <- paste0("m0 and m2 are REML fits with different fixed effects; the REML ",
                "likelihood depends on the fixed effects, so comparing their AIC needs ML ",
                "fits. Refit both with REML = FALSE, or use compare(data, f0, f1), which ",
                "fits both models by ML.")
  expect_error(AIC(m0, m2), msg, fixed = TRUE)
  expect_error(BIC(m0, m2), sub("their AIC", "their BIC", msg, fixed = TRUE), fixed = TRUE)
  expect_error(AIC(m0, m1, m2), msg, fixed = TRUE)
  expect_error(AIC(m2, m0, m1), "m2 and m0 are REML fits with different fixed effects",
               fixed = TRUE)
  expect_error(BIC(m0, m2, m1), "comparing their BIC needs ML fits", fixed = TRUE)
  # y ~ x and y ~ 0 + x differ in the intercept.
  m3 <- fastglmm(y ~ 0 + x + (1 | g), f$d)
  expect_error(AIC(m0, m3), "REML = FALSE", fixed = TRUE)
  # Fits passed by value (do.call) are named by position.
  expect_error(do.call(AIC, list(m0, m2)), "fit 1 and fit 2 are REML fits", fixed = TRUE)
})

test_that("AIC and BIC refuse a REML fit beside an ML fit, naming which is which", {
  f <- reml_ic_fits()
  m_reml <- f$m0
  m_ml <- fastglmm(y ~ x, f$d)
  expect_false(m_ml$reml)
  msg <- paste("m_reml was fitted by REML and m_ml by ML; comparing their AIC needs both",
               "fitted the same way. Refit m_reml with REML = FALSE, or use",
               "compare(data, f0, f1), which picks the estimator itself.")
  expect_error(AIC(m_reml, m_ml), msg, fixed = TRUE)
  expect_error(AIC(m_ml, m_reml), msg, fixed = TRUE)
  expect_error(BIC(m_reml, m_ml), sub("their AIC", "their BIC", msg, fixed = TRUE),
               fixed = TRUE)
})

test_that("an OLS fit made with REML = TRUE counts as a REML fit", {
  f <- reml_ic_fits()
  o_reml <- fastglmm(y ~ x, f$d, REML = TRUE)
  o_ml <- fastglmm(y ~ x, f$d)
  o_reml_z <- fastglmm(y ~ x + z, f$d, REML = TRUE)
  m0 <- f$m0
  expect_true(o_reml$reml)
  expect_error(AIC(o_reml, o_ml), "o_reml was fitted by REML and o_ml by ML", fixed = TRUE)
  expect_error(AIC(o_reml, o_reml_z), "are REML fits with different fixed effects",
               fixed = TRUE)
  expect_rel(AIC(o_reml, m0), getS3method("AIC", "default")(o_reml, m0), EXACT_REL)
})

test_that("AIC and BIC on ML fits are the stats defaults, across fixed parts too", {
  d <- lmm_data()
  m <- fastglmm(y ~ x, d)
  m2 <- fastglmm(y ~ x + z, d)
  expect_false(m$reml)
  expect_rel(AIC(m), getS3method("AIC", "default")(m), EXACT_REL)
  expect_rel(AIC(m, m2), getS3method("AIC", "default")(m, m2), EXACT_REL)
  expect_rel(AIC(m, k = 3), getS3method("AIC", "default")(m, k = 3), EXACT_REL)
  expect_rel(BIC(m), getS3method("BIC", "default")(m), EXACT_REL)
  expect_rel(BIC(m, m2), getS3method("BIC", "default")(m, m2), EXACT_REL)
})

test_that("AIC and BIC read the estimator of other packages' fits", {
  f <- reml_ic_fits()
  m_reml <- f$m0
  m_lm <- lm(y ~ x, f$d)
  msg <- paste("m_reml was fitted by REML and m_lm by ML; comparing their AIC needs both",
               "fitted the same way. Refit m_reml with REML = FALSE, or use",
               "compare(data, f0, f1), which picks the estimator itself.")
  expect_error(AIC(m_reml, m_lm), msg, fixed = TRUE)
  expect_error(BIC(m_reml, m_lm), sub("their AIC", "their BIC", msg, fixed = TRUE),
               fixed = TRUE)
  # nlme's logLik() carries no REML attribute: the estimator is unread, so the
  # REML fit beside it is the stats default (which warns that nlme counts
  # n - p observations under REML).
  l <- nlme::lme(y ~ x, random = ~ 1 | g, data = f$d)
  expect_rel(suppressWarnings(AIC(m_reml, l)),
             suppressWarnings(getS3method("AIC", "default")(m_reml, l)), EXACT_REL)
  # Otherwise the REML attribute of logLik() decides.
  for (cls in c("ra_fake_reml", "ra_fake_ml")) {
    registerS3method("logLik", cls, function(object, ...) {
      structure(-100, df = 3, nobs = 320, REML = inherits(object, "ra_fake_reml"),
                class = "logLik")
    })
  }
  f_reml <- structure(list(), class = "ra_fake_reml")
  f_ml <- structure(list(), class = "ra_fake_ml")
  expect_rel(AIC(m_reml, f_reml), getS3method("AIC", "default")(m_reml, f_reml),
             EXACT_REL)
  expect_error(AIC(m_reml, f_ml), "m_reml was fitted by REML and f_ml by ML", fixed = TRUE)
  # A glm is read as an ML fit, so it is allowed beside an ML GLMM fit (fixed
  # parts are compared between REML fits only).
  d <- benchmark_data(seed = 113, family = "poisson")
  m_glmm <- fastglmm(y ~ t + (1 | g), d, family = poisson())
  m_glm <- glm(y ~ t + d, poisson(), d)
  expect_false(m_glmm$reml)
  expect_rel(AIC(m_glmm, m_glm), getS3method("AIC", "default")(m_glmm, m_glm),
             EXACT_REL)
})

# The ML note: one printed note, on an ML fit of a Gaussian mixed model only,
# a line of its own directly under the title. The Python port prints the same
# title (with its own port tag) and the same note.
ml_title <- "Linear mixed model fit by maximum likelihood [fastglmm]"
ml_note <- "Note: p-values can be somewhat anticonservative."

test_that("an ML Gaussian mixed fit prints its title and the ML note under it", {
  fit <- fastglmm(y ~ x + (1 | g), lmm_data(), REML = FALSE)
  expect_false(fit$reml)
  out <- capture.output(print(fit))
  sout <- capture.output(print(summary(fit)))
  for (o in list(out, sout)) {
    expect_identical(trimws(o[1L]), ml_title)
    expect_identical(o[2L], ml_note)
    expect_identical(sum(grepl("anticonservative", o, fixed = TRUE)), 1L)
  }
})

test_that("the summary of an ML Gaussian mixed fit prints the ML criterion block", {
  fit <- fastglmm(y ~ x + (1 | g), lmm_data(), REML = FALSE)
  s <- summary(fit)
  expect_named(s$criterion, c("AIC", "BIC", "logLik", "deviance", "df.resid"))
  expect_rel(unname(s$criterion["logLik"]), fit$loglik, EXACT_REL)
  sout <- paste(capture.output(print(s)), collapse = "\n")
  expect_false(grepl("REML criterion", sout, fixed = TRUE))
  expect_true(grepl("AIC +BIC +logLik +deviance +df.resid", sout))
})

test_that("the ML note is absent on REML, OLS, GLM and GLMM fits", {
  d <- lmm_data()
  db <- benchmark_data(seed = 106, family = "binomial")
  fits <- list(
    reml = fastglmm(y ~ x + (1 | g), d),
    reml_true = fastglmm(y ~ x + (1 | g), d, REML = TRUE),
    ols = fastglmm(y ~ x, d),
    ols_reml = fastglmm(y ~ x, d, REML = TRUE),
    glm = fastglmm(y ~ t, db, family = binomial()),
    glmm = fastglmm(y ~ t + (1 | g), db, family = binomial())
  )
  for (nm in names(fits)) {
    out <- c(capture.output(print(fits[[nm]])), capture.output(print(summary(fits[[nm]]))))
    expect_false(any(grepl("anticonservative", out, fixed = TRUE)), info = nm)
    expect_false(any(grepl("^Note:", out)), info = nm)
  }
  expect_identical(trimws(capture.output(print(fits$reml))[1L]),
                   "Linear mixed model fit by REML [fastglmm]")
})

test_that("the summary of an OLS fit made with REML = TRUE prints the REML criterion block", {
  fit <- fastglmm(y ~ x, lmm_data(), REML = TRUE)
  expect_true(fit$reml)
  s <- summary(fit)
  expect_named(s$criterion, "REML criterion at convergence")
  expect_rel(unname(s$criterion), -2 * fit$loglik, EXACT_REL)
  sout <- paste(capture.output(print(s)), collapse = "\n")
  expect_true(grepl("REML criterion at convergence:", sout, fixed = TRUE))
  expect_false(grepl("AIC", sout, fixed = TRUE))
})

test_that("deviance() follows lme4, lm and glm", {
  # GLMM and GLM: the sum of the family's unit deviances at the conditional
  # mean, base R's dev.resids being the formula.
  db <- benchmark_data(seed = 111, family = "poisson")
  w <- rep(c(1, 4), length.out = nrow(db))
  m <- fastglmm(y ~ t + (1 | g), db, family = poisson(), weights = w)
  expect_rel(deviance(m), sum(poisson()$dev.resids(db$y, fitted(m), w)), EXACT_REL)
  expect_false(isTRUE(all.equal(deviance(m), m$deviance)))
  gl <- fastglmm(y ~ t, db, family = poisson())
  expect_rel(deviance(gl), sum(poisson()$dev.resids(db$y, fitted(gl), 1)), EXACT_REL)
  # Gaussian mixed: -2 logLik on ML; on REML the REML criterion, with a warning.
  # lme4 reads REML = TRUE or FALSE there as the ML deviance at the REML
  # estimates, which is not computed, so both are refused.
  d <- lmm_data()
  ml <- fastglmm(y ~ x + (1 | g), d, REML = FALSE)
  expect_rel(deviance(ml), -2 * as.numeric(logLik(ml)), EXACT_REL)
  reml <- fastglmm(y ~ x + (1 | g), d)
  expect_warning(dv <- deviance(reml), "the REML criterion, not the deviance", fixed = TRUE,
                 class = "fastglmm_deviance_reml_criterion")
  expect_rel(dv, -2 * as.numeric(logLik(reml)), EXACT_REL)
  expect_error(deviance(reml, REML = TRUE), "deviance(REML = TRUE) is not available",
               fixed = TRUE)
  expect_error(deviance(reml, REML = FALSE), "deviance(REML = FALSE) is not available",
               fixed = TRUE)
  # OLS: the weighted residual sum of squares, as deviance.lm, whatever REML
  # says; the weights read at the fit's weight power.
  ols <- fastglmm(y ~ x, d)
  expect_rel(deviance(ols), sum(residuals(ols)^2), EXACT_REL)
  wd <- rep(c(1, 4), length.out = nrow(d))
  wols <- fastglmm(y ~ x, d, weights = wd, weight_power = 0.5, REML = TRUE)
  expect_rel(deviance(wols), sum(sqrt(wd) * residuals(wols)^2), EXACT_REL)
  # A fit without estimates has no deviance.
  failed <- structure(list(family_name = "poisson", fitted = c(NaN, NaN), y = 1:2,
                           re_group_names = list()), class = "fastglmm")
  expect_identical(deviance(failed), NaN)
})

test_that("a weight power reaches every reader of the weights", {
  # weight_power = 0.5 reads the weights raised to 0.5 wherever the claimed fit
  # on w^0.5 reads its own. The weights are squares, so w^0.5 is exact.
  # Mirrors the Python port's test in test_fit_wiring.py - change together.
  d <- lmm_data()
  d$root <- rep(1:4, length.out = nrow(d))
  d$w <- d$root^2
  powered <- fastglmm(y ~ x + z, d, weights = w, weight_power = 0.5)
  claimed <- fastglmm(y ~ x + z, d, weights = root, weight_power = 1)
  expect_identical(c(powered$weight_power, claimed$weight_power), c(0.5, 1))
  expect_identical(c(powered$se_type, claimed$se_type), c("model", "model"))
  expect_identical(powered$weights, d$w)
  for (nm in c("rss", "r_squared", "adj_r_squared")) {
    expect_identical(powered[[nm]], claimed[[nm]], label = nm)
  }
  expect_identical(residuals(powered, type = "pearson"), residuals(claimed, type = "pearson"))
  expect_identical(summary(powered)$scaled_residuals, summary(claimed)$scaled_residuals)
  expect_identical(simulate(powered, nsim = 2, seed = 3), simulate(claimed, nsim = 2, seed = 3))
})

test_that("weight_power without weights is ignored with a warning, bad values are refused", {
  d <- lmm_data()
  expect_warning(m <- fastglmm(y ~ x, d, weight_power = 2),
                 "weight_power = 2 has no effect without weights",
                 class = "fastglmm_argument_ignored")
  expect_true(is.na(m$weight_power))
  expect_no_warning(fastglmm(y ~ x, d, weight_power = 1))
  expect_error(fastglmm(y ~ x, d, weight_power = "Estimate"),
               'weight_power must be a finite number or "estimate", got the string "Estimate"',
               fixed = TRUE)
  expect_error(fastglmm(y ~ x, d, weight_power = NaN), "got NaN$")
  expect_error(fastglmm(y ~ x, d, se_type = "CR2"),
               'se_type must be "model" or "robust", got the string "CR2"', fixed = TRUE)
})

test_that("a fit saved before weight_power and se_type reads power 1 and the model SE", {
  d <- lmm_data()
  d$w <- rep(c(1, 4), length.out = nrow(d))
  fit <- fastglmm(y ~ x, d, weights = w, weight_power = 1)
  old <- fit
  old$weight_power <- NULL
  old$se_type <- NULL
  expect_identical(residuals(old, type = "pearson"), residuals(fit, type = "pearson"))
  expect_identical(summary(old)$scaled_residuals, summary(fit)$scaled_residuals)
  expect_identical(simulate(old, nsim = 1, seed = 1), simulate(fit, nsim = 1, seed = 1))
})
