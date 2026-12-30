# The class bands. A test picks its band by the kind of comparison, never by a
# measured gap. Values mirror `glmm-rs/src/fit/common_tests.rs`,
# `glmm-rs/tests/oracle_support/class.rs`, `glmm-py/tests/bands.py` and
# `validation/grid/tol.R`; change together (the test
# `every_copy_of_the_class_bands_equals_tol_r` in
# `glmm-rs/tests/grid_reference.rs` checks the values). Each constant's reason
# is in `common_tests.rs`.

# The same math through different code, a port or a closed form, relative. `tol.R` `port_rel`.
EXACT_REL <- 1e-10
# A searched estimate against another engine, in units of its SE. `tol.R` `beta_se`.
SE_FRAC <- 0.01
# A searched estimate of glmm against another glmm fit, in units of its SE. `tol.R` `beta_se_own`.
SE_FRAC_OWN <- 1e-4
# A searched quantity with no SE of its own (SEs, df, variance components), relative.
# `tol.R` `se_rel`, `stddev_rel`, `se_hessian_rel`, `coef_df_rel`.
NO_SE_REL <- 1e-3
# Converged deviances on the same objective, absolute; 1e-11 * |dev| when larger.
# `tol.R` `dev_eps`.
DEV_ABS <- 1e-4
# Monte Carlo band: a seeded estimate against its expected value, in units of its SE.
# `tol.R` `MC_SE_K`.
MC_SE_K <- 4.5

# `object` within `band` of `expected`, relative, elementwise: the largest
# |object - expected| / |expected| over the numbers, equal elements (NA against
# NA included) scoring 0. testthat edition 3's expect_equal(tolerance =)
# averages the error over the elements that differ, so one element can hide
# behind the rest. An empty or all-NA reference fails, as nothing is compared.
# Shape, names and every non-numeric part are checked as
# expect_equal checks them; `...` goes to it (`info`, `ignore_attr`).
expect_rel <- function(object, expected, band, ...) {
  expect_equal(object, expected, tolerance = Inf, ...)
  num <- function(v) {
    if (is.list(v)) unlist(Filter(is.numeric, v), use.names = FALSE) else as.numeric(v)
  }
  x <- num(object)
  y <- num(expected)
  if (length(x) != length(y)) return(invisible(object))
  expect(length(y) > 0 && any(!is.na(y)), "nothing is compared: the reference is empty or all NA")
  same <- (is.na(x) & is.na(y)) | (!is.na(x) & !is.na(y) & x == y)
  rel <- ifelse(same, 0, abs(x - y) / abs(y))
  worst <- max(c(0, rel))
  expect(isTRUE(worst <= band), sprintf("largest relative error %.3g, band %g", worst, band))
  invisible(object)
}

# Searched estimates within `frac` of their SE, elementwise.
expect_within_se <- function(object, expected, se, frac = SE_FRAC) {
  stopifnot(length(object) == length(expected), length(se) == length(expected),
            length(expected) > 0, all(is.finite(se) & se > 0))
  z <- max(abs(object - expected) / se)
  expect(isTRUE(z <= frac), sprintf("%.3g SE apart, band %g SE", z, frac))
  invisible(object)
}

# Two deviances on the same objective, in either direction: two glmm fits, or
# glmm against an exact evaluation. A log-likelihood is passed as -2 * logLik.
expect_dev_close <- function(object, expected) {
  band <- max(DEV_ABS, 1e-11 * abs(expected))
  gap <- abs(object - expected)
  expect(isTRUE(gap <= band),
         sprintf("deviance %.17g vs %.17g (gap %.3g, band %.3g)", object, expected, gap, band))
  invisible(object)
}
