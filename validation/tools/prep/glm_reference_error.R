#!/usr/bin/env Rscript
# The stopping error of the frozen R and MASS references in
# glmm-rs/src/fit/glm_tests.rs: one line per `R_*_STOP_REL` constant there,
# plus one line per gated reference that gets no constant.
#
# At R's default tolerance `summary.glm` builds phi-hat and the SEs from the
# working weights of the iterate before the last, and `glm.nb` stops theta-hat
# at `theta.ml`'s default tolerance. For each reference the script:
#   1. refits at the reference's own tolerance and prints its distance to the
#      frozen value (`repro`, ~1e-15: the refit is the reference);
#   2. refits tight, `glm.control(epsilon = 1e-15, maxit = 100)`; for NB, that
#      fixed-theta fit alternated with `theta.ml(eps = 1e-15)` until theta-hat
#      stops moving;
#   3. prints the reference's error, max |frozen - tight| / |tight| over the
#      quantity, next to the constant in the test, and `ok` when the constant
#      is that error rounded up (error <= constant <= 1.01 * error).
# The NB loop resolves theta-hat to about 3e-11 relative, and to about 1e-9 on
# the flat profile of the high-theta fixture. The frozen values and the
# constants are copied from glm_tests.rs; nothing here reads glmm.
#
# R must be at validation/grid/versions.json's `R` pin (4.5.3), or the run
# stops. Needs MASS. Run from the repository root:
#   Rscript validation/tools/prep/glm_reference_error.R

suite_dir <- normalizePath(file.path(dirname(sub(
  "--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "..", ".."))
local({
  grid_dir <- file.path(suite_dir, "grid")
  source(file.path(grid_dir, "engines", "versions.R"), local = TRUE)
  V <- grid_versions(grid_dir)
  if (!identical(norm_version(getRversion()), norm_version(V[["R"]])))
    stop(sprintf("R version mismatch: grid/versions.json pins %s, running %s",
                 V[["R"]], getRversion()), call. = FALSE)
})
cat(R.version.string, "\n")
suppressMessages(library(MASS))
D <- file.path(suite_dir, "data")

rel <- function(a, b) max(abs(a - b) / abs(b))
tight <- glm.control(epsilon = 1e-15, maxit = 100)
se_of <- function(f, disp = NULL) sqrt(diag(summary(f, dispersion = disp)$cov.scaled))

# `const` is the test's constant, or NA where the test has none.
report <- function(test, name, frozen, own, tgt, const) {
  err <- rel(frozen, tgt)
  verdict <- if (is.na(const)) "(no constant)" else
    if (err <= const && const <= 1.01 * err) "ok" else "MISMATCH"
  cat(sprintf("%-50s %-27s repro %.1e  error %.4e  constant %-9s %s\n", test, name,
              rel(own, frozen), err, if (is.na(const)) "-" else format(const), verdict))
}

glm_ref <- function(test, fml, fam, data, se, se_const, disp = NA, disp_const = NA,
                    se_name = "R_SE_STOP_REL", disp_name = "R_DISP_STOP_REL",
                    w = NULL, off = NULL, eps0 = 1e-8, maxit0 = 25) {
  data$.w <- if (is.null(w)) rep(1, nrow(data)) else w
  data$.o <- if (is.null(off)) rep(0, nrow(data)) else off
  f0 <- suppressWarnings(glm(fml, family = fam, data = data, weights = .w, offset = .o,
                             control = glm.control(epsilon = eps0, maxit = maxit0)))
  f1 <- suppressWarnings(glm(fml, family = fam, data = data, weights = .w, offset = .o,
                             control = tight))
  report(test, se_name, se, se_of(f0), se_of(f1), se_const)
  if (!is.na(disp))
    report(test, disp_name, disp, summary(f0)$dispersion, summary(f1)$dispersion, disp_const)
}

nb_tight <- function(fml, data) {
  w <- data$.w
  f <- glm.nb(fml, data = data, weights = .w)
  th <- f$theta
  for (k in 1:200) {
    g <- glm(fml, family = negative.binomial(th), data = data, weights = .w,
             control = tight, start = coef(f))
    th2 <- suppressWarnings(theta.ml(g$y, fitted(g), sum(w), w, limit = 200, eps = 1e-15))
    if (abs(th2 - th) <= 1e-15 * th) break
    th <- th2
    f <- g
  }
  g <- glm(fml, family = negative.binomial(th2), data = data, weights = .w,
           control = tight, start = coef(g))
  list(se = se_of(g, 1), theta = as.numeric(th2))
}

nb_ref <- function(test, fml, data, se, se_const, theta, theta_const,
                   theta_name = "R_THETA_STOP_REL", w = rep(1, nrow(data))) {
  data$.w <- w
  f0 <- glm.nb(fml, data = data, weights = .w)
  t <- suppressWarnings(nb_tight(fml, data))
  report(test, "R_SE_STOP_REL", se, se_of(f0, 1), t$se, se_const)
  report(test, theta_name, theta, f0$theta, t$theta, theta_const)
}

n <- 40
set.seed(42)
x1 <- round(rnorm(n), 4); w <- sample(1:4, n, replace = TRUE)
eta <- 0.4 + 0.8 * x1; yg <- round(rgamma(n, shape = 2, scale = exp(eta) / 2), 6)
glm_ref("fit_glm_gamma_weighted_matches_r", yg ~ x1, Gamma("log"), data.frame(yg, x1),
        c(0.09604840928960116, 0.07639751297009528), 1.39e-9,
        0.885577425465437, 2.78e-9, w = w)
m <- sample(2:6, n, replace = TRUE); s <- rbinom(n, m, plogis(eta))
glm_ref("fit_glm_binomial_weighted_aggregated_matches_r", yp ~ x1, binomial(),
        data.frame(yp = s / m, x1), c(0.181425472435286, 0.170693131259756), 3.93e-6, w = m)

gt <- read.csv(file.path(D, "empirical/grouseticks.csv"))
glm_ref("fit_glm_poisson_matches_r", TICKS ~ factor(YEAR) + cHEIGHT, poisson(), gt,
        c(0.0401455805199035, 0.0453477934183976, 0.0898007150621173, 0.000710396896273056),
        2.68e-7)
set.seed(43)
x1 <- round(rnorm(n), 4); w <- sample(1:4, n, replace = TRUE); y <- rpois(n, exp(0.3 + 0.5 * x1))
glm_ref("fit_glm_poisson_weighted_matches_r", y ~ x1, poisson(), data.frame(y, x1),
        c(0.0863317392574266, 0.0761557350301788), 3.60e-7, w = w)
set.seed(44)
x1 <- round(rnorm(n), 4); w <- sample(1:4, n, replace = TRUE); o <- 0.1 * ((seq_len(n) - 1) %% 7)
y <- rpois(n, exp(0.3 + 0.5 * x1 + o))
glm_ref("fit_glm_poisson_weighted_offset_matches_r", y ~ x1, poisson(), data.frame(y, x1),
        c(0.0859428695879596, 0.0494290057981252), 2.59e-6, w = w, off = o)
hm <- read.csv(file.path(D, "simulated/sim_poisson_highmean.csv"))
glm_ref("fit_glm_poisson_highmean_matches_r", y ~ x + grp, poisson(), hm,
        c(0.00955233157557028, 0.00587180175968696, 0.0125653819843501), NA)
cb <- read.csv(file.path(D, "empirical/cbpp.csv")); cb$period <- factor(cb$period)
glm_ref("fit_glm_probit_matches_r", cbind(incidence, size - incidence) ~ period,
        binomial("probit"), cb,
        c(0.0839559752851447, 0.150778883932662, 0.158774972086234, 0.194512024389745), 9.71e-6)
set.seed(43)
x2 <- round(rnorm(n), 4); m <- sample(2:6, n, replace = TRUE); s <- rbinom(n, m, pnorm(0.2 + 0.6 * x2))
glm_ref("fit_glm_probit_weighted_matches_r", yp ~ x2, binomial("probit"), data.frame(yp = s / m, x2),
        c(0.100794909899017, 0.108744926783315), 9.07e-7, w = m)
pl <- read.csv(file.path(D, "simulated/sim_probit_large.csv"))
glm_ref("fit_glm_cloglog_matches_r", y ~ x1 + x2 + x3 + z, binomial("cloglog"), pl,
        c(0.0199775612287933, 0.0156164313872971, 0.0152923154008697, 0.0148074298207126,
          0.029541138884397), 1.45e-5)

gm <- read.csv(file.path(D, "simulated/sim_gamma.csv"))
glm_ref("fit_glm_gamma_log_matches_r", y ~ x + grp, Gamma("log"), gm,
        c(0.0818215272793177, 0.0596141419705928, 0.119864153173617), 7.72e-8,
        1.0286627876062, 1.55e-7,
        se_name = "GAMMA_LOG_R_SE_STOP_REL", disp_name = "GAMMA_LOG_R_DISP_STOP_REL")
glm_ref("fit_glm_gamma_inverse_matches_r", y ~ x + grp, Gamma("inverse"), gm,
        c(0.0432089466672347, 0.0187898149082593, 0.04188122263817), 1.92e-5,
        1.0354907206002, 5.05e-5)
glm_ref("fit_glm_gamma_offset_matches_r", y ~ x + grp, Gamma("log"), gm,
        c(0.0828872899140855, 0.0603906433037824, 0.1214254383261718), 7.05e-7,
        1.0556349151192, 1.41e-6, off = 0.1 * ((seq_len(nrow(gm)) - 1) %% 7))
ig <- read.csv(file.path(D, "simulated/sim_igauss.csv"))
glm_ref("fit_glm_igauss_matches_r", y ~ x + grp, inverse.gaussian("log"), ig,
        c(0.020676393123407, 0.0149473668365438, 0.0298734973282543), 1.04e-5,
        0.289727973895683, 5.05e-6,
        se_name = "IGAUSS_LOG_R_SE_STOP_REL", disp_name = "IGAUSS_LOG_R_DISP_STOP_REL")
glm_ref("fit_glm_igauss_inverse_squared_matches_r", y ~ x + grp, inverse.gaussian("1/mu^2"), ig,
        c(0.0189525417126228, 0.0125108528341764, 0.0251747245203818), NA,
        0.29048859329441, NA)
glm_ref("fit_glm_igauss_offset_matches_r", y ~ x + grp, inverse.gaussian("log"), ig,
        c(0.0220286758020475, 0.0158884686612027, 0.0317295003334939), 1.55e-5,
        0.314469305573548, 8.31e-6, off = 0.1 * ((seq_len(nrow(ig)) - 1) %% 7))
sl <- read.csv(file.path(D, "simulated/sim_scale_logit.csv"))
glm_ref("fit_glm_scale_variation_matches_r", y ~ x, binomial(), sl,
        c(0.209439712908431, 0.268038942174326), 1.29e-5)
gi <- read.csv(file.path(D, "simulated/sim_scale_gamma_inv.csv"))
glm_ref("fit_glm_gamma_inverse_small_mean_matches_r", y ~ x, Gamma("inverse"), gi,
        c(0.204076575867777, 0.711212166103063), 3.35e-9)

# References frozen at a tight tolerance already.
i <- 0:39; xs <- ((i * 7) %% 40) / 39; ys <- c(rep(0, 30), 3, 1, 4, 1, 5, 9, 2, 6, 5, 3)
glm_ref("fit_glm_small_unit_weights_converge", ys ~ xs, poisson(), data.frame(ys, xs),
        c(0.352733819647417, 0.61603058055554), NA,
        off = log(ifelse(i < 30, 1e-7, 1)), eps0 = 1e-15, maxit0 = 100)
glm_ref("fit_glm_log_link_offset_units_do_not_matter", ys ~ xs, poisson(), data.frame(ys, xs),
        c(0.352733841333684, 0.616030628260301), NA,
        off = log(ifelse(i < 30, 1e-16, 1)), eps0 = 1e-14, maxit0 = 100)
glm_ref("fit_glm_log_link_offset_units_do_not_matter", ys ~ xs, poisson(), data.frame(ys, xs),
        c(0.312495121342981, 0.525981485832405), NA,
        off = log(ifelse(i < 30, 1e16, 1)), eps0 = 1e-14, maxit0 = 100)
yc <- c(rep(0, 8), 1, 0, 0, 1, 0, 0, 1, 1, 0, rep(1, 43)); xc <- (0:59) / 6
glm_ref("fit_glm_cloglog_with_most_rows_at_mu_one_converges", yc ~ xc, binomial("cloglog"),
        data.frame(yc, xc), c(1.506222962011659, 0.613481687178966), NA,
        eps0 = 1e-15, maxit0 = 100)

nb <- read.csv(file.path(D, "simulated/sim_nb.csv"))
nb_ref("fit_glm_nb_matches_mass", y ~ x + grp, nb,
       c(0.120690561977139, 0.0756442004078213, 0.155714256322938), 3.39e-9,
       1.01052181546876, 9.83e-10, theta_name = "NB_MASS_R_THETA_STOP_REL")
set.seed(7)
n <- 60; x1 <- round(rnorm(n), 4); w <- sample(1:3, n, TRUE)
y <- rnbinom(n, size = 1.8, mu = exp(0.5 + 0.6 * x1))
nb_ref("fit_glm_nb_weighted_matches_mass", y ~ x1, data.frame(y, x1),
       c(0.119405783091442, 0.112801176259142), 3.25e-10, 1.23453054082489, NA, w = w)
lo <- read.csv(file.path(D, "simulated/sim_nb_lowtheta.csv"))
nb_ref("fit_glm_nb_theta_low_edge_matches_mass", y ~ x + grp, lo,
       c(1.12744374740952, 0.781254798362756, 1.57118324159906), 3.36e-5,
       0.00409762150621296, 6.65e-5)
hi <- read.csv(file.path(D, "simulated/sim_nb_hightheta.csv"))
nb_ref("fit_glm_nb_theta_high_edge_matches_mass", y ~ x + grp, hi,
       c(0.00809529402417648, 0.00479352480867935, 0.00985794518911199), NA,
       534.632483746729, NA)
