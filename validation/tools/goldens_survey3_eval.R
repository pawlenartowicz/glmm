#!/usr/bin/env Rscript
# Three-level survey pseudo-log-likelihood of a binomial and a Poisson model at
# fixed parameters -> validation/goldens/survey/svy3_eval.json.
#
# THE ORACLE IS SACRED. The JSON is a frozen reference: glmm's three-level count
# terms at the same parameters and node count are held to `terms` in the
# DEVIANCE band (both sides solve the modes to a tolerance). Never edit it to
# absorb a difference.
#
# An evaluator of the nested adaptive Gauss-Hermite rule, written here from the
# model, not from glmm's or WeMix's code. Rows i in classes j in schools k,
# eta = x beta + s3 s_k + s2 t_j with s, t ~ N(0, 1) (s3, s2 the school and
# class SDs), conditional weights a_i = w1/w2, b_j = w2/w3, c_k = w3 from the
# unconditional columns. Per school:
#   1. Joint mode of h(s, t) = sum_j b_j [sum_i a_i log f(y_i | eta_i) - t_j^2/2]
#      - s^2/2, by Newton with step halving from zero, stopped when the squared
#      Newton decrement falls below 1e-12, then one closing full Newton step
#      (quadratic convergence puts the mode error far below rounding; a tighter
#      stop stalls, since step halving then compares values of h that differ
#      by less than their rounding).
#   2. At the mode, H_j = 1 + s2^2 sum_i a_i V_i, C_j = s2 s3 sum_i a_i V_i,
#      H_s = 1 + sum_j b_j (s3^2 sum_i a_i V_i - C_j^2 / H_j).
#   3. Outer nodes s_m = s^ + x_m / sqrt(H_s); inner nodes, per class,
#      t = t^_j - C_j / H_j (s_m - s^) + x_n / sqrt(H_j); with the
#      lme4::GHrule weights p (normalized to N(0, 1)),
#      T_k = c_k [ -1/2 log H_s - 1/2 sum_j b_j log H_j + lse_m( log p_m + x_m^2/2
#            - s_m^2/2 + sum_j b_j lse_n( log p_n + x_n^2/2 - t^2/2
#            + sum_i a_i log f ) ) ].
# log f keeps every constant (the Poisson log y!). `terms` holds sum_k T_k at
# nagq 1, 5 and 13. `first3` holds the same sum over the three schools with the
# smallest ids, and `brute`, that sum by nested integrate() (each level over
# its mode +- 40 standard units, split at the mode, relative tolerance 1e-10,
# no absolute tolerance), a check that the rule converges, not a gate.
#
# The parameters are each cell's WeMix estimates (goldens/survey/<cell>.json)
# rounded to 4 significant digits: `beta`, and the variances `var_class`,
# `var_school`. The data are data/simulated/<cell>.csv.
#
# Run, after svy3_bin_agq.json and svy3_poi_agq.json exist:
#   Rscript validation/tools/goldens_survey3_eval.R
# Needs lme4 (GHrule) and jsonlite at their grid/versions.json pins.

suite_dir <- normalizePath(file.path(dirname(sub(
  "--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), ".."))
local({
  grid_dir <- file.path(suite_dir, "grid")
  source(file.path(grid_dir, "engines", "versions.R"), local = TRUE)
  V <- grid_versions(grid_dir)
  for (pkg in c("lme4", "jsonlite")) assert_pkg_version(pkg, V[[pkg]])
})
suppressMessages(library(jsonlite))

cell_eval <- function(name) {
  d <- read.csv(file.path(suite_dir, "data", "simulated", paste0(name, ".csv")))
  g <- fromJSON(file.path(suite_dir, "goldens", "survey", paste0(name, ".json")),
                simplifyVector = FALSE)
  family <- g$family
  beta <- signif(unlist(g$estimates$beta), 4)
  sd_of <- function(grp) Filter(function(b) b$group == grp, g$estimates$varcomp)[[1]]$stddev[[1]]
  var_class <- signif(sd_of("class")^2, 4)
  var_school <- signif(sd_of("school")^2, 4)
  s2 <- sqrt(var_class); s3 <- sqrt(var_school)
  eta0 <- beta[1] + beta[2] * d$x
  a <- d$w1 / d$w2
  # log f in a form that stays finite in the far tails the brute force visits:
  # binomial y eta - log(1 + e^eta); Poisson y eta - e^eta - log y!
  logf <- function(r, eta) if (family == "binomial")
    d$y[r] * eta - (pmax(eta, 0) + log1p(exp(-abs(eta)))) else
    d$y[r] * eta - exp(eta) - lgamma(d$y[r] + 1)
  mu_of <- function(eta) if (family == "binomial") plogis(eta) else exp(eta)
  var_of <- function(mu) if (family == "binomial") mu * (1 - mu) else mu

  school_term <- function(rk, gh) {
    cls <- split(rk, d$class[rk])
    b <- vapply(cls, function(r) d$w2[r[1]] / d$w3[r[1]], 0)
    J <- length(cls)
    h <- function(p) sum(b * vapply(seq_len(J), function(j) {
      r <- cls[[j]]
      sum(a[r] * logf(r, eta0[r] + s3 * p[1] + s2 * p[j + 1])) - p[j + 1]^2 / 2
    }, 0)) - p[1]^2 / 2
    # gradient and negative Hessian of h (canonical links: d log f / d eta = y - mu)
    newton <- function(p) {
      gr <- numeric(J + 1); H <- diag(J + 1)
      gr[1] <- -p[1]
      for (j in seq_len(J)) {
        r <- cls[[j]]
        mu <- mu_of(eta0[r] + s3 * p[1] + s2 * p[j + 1])
        res <- sum(a[r] * (d$y[r] - mu)); av <- sum(a[r] * var_of(mu))
        gr[1] <- gr[1] + b[j] * s3 * res
        gr[j + 1] <- b[j] * (s2 * res - p[j + 1])
        H[1, 1] <- H[1, 1] + b[j] * s3^2 * av
        H[1, j + 1] <- H[j + 1, 1] <- b[j] * s2 * s3 * av
        H[j + 1, j + 1] <- b[j] * (1 + s2^2 * av)
      }
      step <- solve(H, gr)
      list(step = step, dec = sum(gr * step))
    }
    p <- numeric(J + 1)
    for (it in 1:200) {
      nt <- newton(p)
      if (nt$dec < 1e-12) break
      f0 <- h(p); lam <- 1
      while (h(p + lam * nt$step) < f0 && lam > 1e-10) lam <- lam / 2
      p <- p + lam * nt$step
    }
    if (nt$dec >= 1e-12) stop(name, ": joint mode did not converge")
    p <- p + newton(p)$step
    sh <- p[1]; th <- p[-1]
    Hj <- Cj <- numeric(J); Hs <- 1
    for (j in seq_len(J)) {
      r <- cls[[j]]
      av <- sum(a[r] * var_of(mu_of(eta0[r] + s3 * sh + s2 * th[j])))
      Hj[j] <- 1 + s2^2 * av; Cj[j] <- s2 * s3 * av
      Hs <- Hs + b[j] * (s3^2 * av - Cj[j]^2 / Hj[j])
    }
    lse <- function(v) { m <- max(v); m + log(sum(exp(v - m))) }
    x <- gh[, 1]; lp <- log(gh[, 2])
    outer_v <- vapply(seq_along(x), function(m) {
      s <- sh + x[m] / sqrt(Hs)
      inner <- vapply(seq_len(J), function(j) {
        r <- cls[[j]]
        t <- th[j] - Cj[j] / Hj[j] * (s - sh) + x / sqrt(Hj[j])
        lse(lp + x^2 / 2 - t^2 / 2 + vapply(t, function(tt)
          sum(a[r] * logf(r, eta0[r] + s3 * s + s2 * tt)), 0))
      }, 0)
      lp[m] + x[m]^2 / 2 - s^2 / 2 + sum(b * inner)
    }, 0)
    d$w3[rk[1]] * (lse(outer_v) - 0.5 * log(Hs) - 0.5 * sum(b * log(Hj)))
  }

  # log of the integral of exp(F) over the real line, F the log-integrand of one
  # standardized variable: shifted by its maximum and split there, so a narrow
  # peak far from 0 (an outer node in the tail) is neither missed nor
  # underflows. The range is the mode +- 40: F carries the N(0, 1) log-density,
  # so the part cut off is below exp(-700) of the integral, and the infinite
  # range's extreme points would overflow y eta.
  log_int <- function(F) {
    m <- optimize(F, c(-200, 200), maximum = TRUE)$maximum  # F is concave in t
    Fm <- F(m)
    g <- function(t) vapply(t, function(tt) exp(F(tt) - Fm), 0)
    Fm + log(integrate(g, m - 40, m, rel.tol = 1e-10, abs.tol = 0)$value +
             integrate(g, m, m + 40, rel.tol = 1e-10, abs.tol = 0)$value)
  }
  brute_term <- function(rk) {
    cls <- split(rk, d$class[rk])
    b <- vapply(cls, function(r) d$w2[r[1]] / d$w3[r[1]], 0)
    inner <- function(r, s) log_int(function(t)
      sum(a[r] * logf(r, eta0[r] + s3 * s + s2 * t)) + dnorm(t, log = TRUE))
    d$w3[rk[1]] * log_int(function(s) sum(b * vapply(cls, inner, 0, s = s)) + dnorm(s, log = TRUE))
  }

  schools <- split(seq_len(nrow(d)), d$school)
  first3 <- sort(unique(d$school))[1:3]
  terms <- list(); terms3 <- list()
  for (nq in c(1L, 5L, 13L)) {
    gh <- lme4::GHrule(nq)
    tk <- vapply(schools, school_term, 0, gh = gh)
    terms[[as.character(nq)]] <- sum(tk)
    terms3[[as.character(nq)]] <- sum(tk[as.character(first3)])
  }
  brute <- sum(vapply(schools[as.character(first3)], brute_term, 0))
  cat(sprintf("%-13s nagq 1 %.10f  5 %.10f  13 %.10f | first 3 schools: 13 nodes %.10f  brute %.10f\n",
              name, terms[["1"]], terms[["5"]], terms[["13"]], terms3[["13"]], brute))
  list(dataset = name, family = family, beta = I(beta), var_class = var_class,
       var_school = var_school, terms = terms,
       first3 = list(schools = I(first3), terms = terms3, brute = brute))
}

res <- list(
  generator = "goldens_survey3_eval.R",
  r_version = as.character(getRversion()),
  lme4 = as.character(packageVersion("lme4")),
  weights = "unconditional w1, w2, w3; a = w1/w2, b = w2/w3, c = w3",
  lnl_constants = "full",
  cells = lapply(c("svy3_bin_agq", "svy3_poi_agq"), cell_eval))
write(toJSON(res, auto_unbox = TRUE, pretty = TRUE, digits = NA),
      file.path(suite_dir, "goldens", "survey", "svy3_eval.json"))
cat("wrote goldens/survey/svy3_eval.json\n")
