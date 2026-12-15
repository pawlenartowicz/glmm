#!/usr/bin/env Rscript
# Survey-tier reference fits -> validation/goldens/survey/<name>.json.
#
# THE ORACLE IS SACRED. These JSONs are the frozen references the survey tier
# (the `datasets` rows of manifest.json with `tier: "survey"`) is held to by the
# oracle tier. On any glmm disagreement, glmm is presumed wrong: never relax a
# tolerance or edit a reference. A reference is regenerated only when its model
# spec (formula, family, weights) is proven wrong, with a recorded reason.
#
# Each row is fitted once by WeMix::mix(formula, data, weights = the row's
# `survey_weights`, one unconditional column per level, lowest first), with
# family binomial() or poisson() and nQuad = the row's `nagq` off the Gaussian
# rows, which WeMix fits in closed form. A row with `wemix_conditional` is
# fitted on those columns (w1/w2, w2/w3, w3) with cWeights = TRUE: WeMix 4.0.3's
# three-level binomial and Poisson fits with nQuad > 1 and cWeights = FALSE
# weight each row's inner integrand by w1 w3 / w2 (its getWgtsC divides from the
# top level down), and the conditional route divides nothing. Each JSON keeps
# the weights tier's schema (`dataset`, `engine`, `engine_version`, `family`,
# `converged`, `coef_names`, `estimates`; no `rung`) plus:
#   lnl            WeMix's pseudo-log-likelihood at its optimum (`$lnl`).
#   lnlf           Only on rows above two levels: WeMix's likelihood function
#                  (`$lnlf`) at its own estimates, the pseudo-log-likelihood
#                  the deviance gates against. Gaussian: $lnlf(v = $theta,
#                  beta = $coef, sigma = $sigma)$lnl. Binomial and Poisson:
#                  $lnlf(c($coef, $vars)), the variance parameterization. It
#                  differs from `lnl` on a binomial row at nQuad = 1, where
#                  WeMix's lnl takes binomial()$aic and so rounds the row
#                  weights to trial counts.
#   se_vars        WeMix's sandwich SE of each variance parameter, the
#                  "Std. Error" summary() prints, under WeMix's own name. It is
#                  the SE of the variance, not of the standard deviation. On a
#                  Gaussian row it is `$varDF$SEvcov`, the variances named by
#                  `fullGroup` ("Subject.(Intercept)", ..., "Residual") and a
#                  covariance as mix() names its parameter
#                  ("Subject.Days.(Intercept)"); summary() prints the variances
#                  only. Off it, it is `$var_theta`, named "g:(Intercept)",
#                  "g:x" and, for the covariance, "g:(Intercept):x"; summary()
#                  recomputes the same vector, but fails on a two-effect
#                  binomial or Poisson fit (its row names are one longer than
#                  its table).
#   nquad          the quadrature order, null on a Gaussian row.
#   lnl_constants  "full": WeMix's lnl keeps every constant. The Gaussian path
#                  (analyticSolve) keeps -1/2 log(2 pi sigma^2) per unit of
#                  level-1 weight (nx = sum(w1)); the binomial and Poisson paths
#                  (setup_family's family$lnl) are w * dbinom(y, 1, mu, log =
#                  TRUE) and w * dpois(y, mu, log = TRUE), so a 0/1 row has no
#                  constant and a count row keeps -w log y!; the random effects
#                  enter as a normalized N(0, I) density (makeAdaptedPts with
#                  lme4's GHrule).
# `estimates` holds `beta`, `se` (WeMix's sandwich SE of each fixed effect,
# `$SE`, which summary() prints), `varcomp` (the random-effect SDs and
# correlations from `$varDF`) and, on a Gaussian row, `sigma`.
# On a binomial or Poisson row, WeMix takes the Hessian behind every SE not at
# its optimum when a variance there is below 1: mix() adds 2e-4 times the
# indices of those variances (recycled over all variance parameters, with a
# recycling warning on a two-effect fit) before differentiating. The SEs are
# recorded as WeMix gives them.
# WeMix 4.0.4 (GitHub main, commit of 2026-11-24) takes that Hessian at the
# optimum.
# On a two-effect binomial or Poisson row every SE is null: WeMix's per-group
# likelihood (pirls_u with by_group) raises each entry of the group's 2x2
# Cholesky block to the power w2, and a negative off-diagonal entry to a
# non-integer power is NaN, so the per-group scores and the sandwich are NaN.
# With integer group weights the same fit has finite SEs.
# WeMix 4.0.4 (GitHub main, commit of 2026-11-24) gives finite SEs on
# svy_bin_slope and svy_poi_slope, and its summary() works on them.
# `converged` is WeMix's own verdict, which mix() keeps internal: on a Gaussian
# row bobyqa's ierr == 0, otherwise that its Newton loop met its gradient
# tolerance before max_iteration. It is read with trace() on mix's exit.
#
# Before a Gaussian row above two levels is written, the script evaluates the
# closed-form pseudo-log-likelihood at WeMix's estimates (`closed_form` below:
# one Gram reduction per level, written from the model, not from either
# engine's code) and stops without writing if it differs from WeMix's lnl by
# more than 1e-8.
#
# A BARE RUN REFITS AND OVERWRITES ALL 17 COMMITTED REFERENCES, so it is a
# deliberate act, never a routine step. One row:
#   VALIDATION_ONLY=svy_gau_int taskset -c <P-core list> Rscript validation/tools/goldens_survey.R
# (a comma-separated list names several). WeMix, lme4 and numDeriv must be at
# their grid/versions.json pins and R at its `R` pin, or the run stops before
# fitting anything.
#
# The last digits (up to 1.5e-7 relative on the SEs) depend on where the fit
# runs. On a hybrid CPU an efficiency core gives other bytes than a performance
# core, also under the reference BLAS and with OPENBLAS_CORETYPE fixed:
# lme4's own start fit already differs between the two. So on a hybrid
# CPU the run stops unless every core it may use is a performance core (Linux
# lists them in /sys/devices/cpu_core/cpus). The BLAS runs on one thread: a
# process started without the four thread variables at 1 re-executes itself
# with them set (VALIDATION_ONLY passes through).

thread_vars <- c("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "FLEXIBLAS_NUM_THREADS")
if (!all(Sys.getenv(thread_vars) == "1")) {
  status <- system2(file.path(R.home("bin"), "Rscript"),
                    shQuote(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                    env = paste0(thread_vars, "=1"))
  quit(status = status, save = "no")
}
cpu_list <- function(s)
  unlist(lapply(strsplit(strsplit(trimws(s), ",")[[1]], "-"),
                function(r) seq(as.integer(r[1]), as.integer(r[length(r)]))))
if (file.exists("/sys/devices/cpu_core/cpus")) {
  allowed <- cpu_list(sub("^Cpus_allowed_list:", "",
                          grep("^Cpus_allowed_list:", readLines("/proc/self/status"), value = TRUE)))
  if (!all(allowed %in% cpu_list(readLines("/sys/devices/cpu_core/cpus"))))
    stop("run on performance cores only (cores ", readLines("/sys/devices/cpu_core/cpus"),
         "); pin the run to them with taskset -c <P-core list> Rscript ...; this process may use ",
         paste(allowed, collapse = ","), call. = FALSE)
}

suite_dir <- normalizePath(file.path(dirname(sub(
  "--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), ".."))

# The packages that write numbers into these references, against
# grid/versions.json; a mismatch stops the run.
local({
  grid_dir <- file.path(suite_dir, "grid")
  source(file.path(grid_dir, "engines", "versions.R"), local = TRUE)
  V <- grid_versions(grid_dir)
  for (pkg in c("WeMix", "lme4", "numDeriv")) assert_pkg_version(pkg, V[[pkg]])
  if (!identical(norm_version(getRversion()), norm_version(V[["R"]])))
    stop(sprintf("R version mismatch: grid/versions.json pins %s, running %s",
                 V[["R"]], getRversion()), call. = FALSE)
})

suppressMessages({
  library(WeMix)
  library(jsonlite)
})

manifest <- fromJSON(file.path(suite_dir, "manifest.json"), simplifyDataFrame = FALSE)
out_dir <- file.path(suite_dir, "goldens", "survey")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

read_dataset <- function(spec) {
  df <- read.csv(file.path(suite_dir, "data", "simulated", paste0(spec$name, ".csv")),
                 stringsAsFactors = FALSE)
  for (f in unlist(spec$factors)) df[[f]] <- factor(df[[f]])
  df
}

# mix()'s own convergence state, read in its frame as it returns.
conv <- new.env()
invisible(suppressMessages(trace("mix", where = asNamespace("WeMix"), print = FALSE,
                                 exit = bquote({
  assign("ierr", if (exists("opt", inherits = FALSE)) opt$ierr else NULL, envir = .(conv))
  assign("not_converged", get0("not_converged", inherits = FALSE), envir = .(conv))
}))))

# Per grouping, the random-effect SDs and correlation matrix, from the
# variances (var2 NA) and covariances (var2 set) of `$varDF`.
varcomp_of <- function(m) {
  d <- m$varDF[m$varDF$grp != "Residual", ]
  lapply(unique(d$grp), function(gr) {
    di <- d[d$grp == gr, ]
    terms <- di$var1[is.na(di$var2)]
    S <- diag(di$vcov[is.na(di$var2)], length(terms))
    dimnames(S) <- list(terms, terms)
    for (i in which(!is.na(di$var2)))
      S[di$var1[i], di$var2[i]] <- S[di$var2[i], di$var1[i]] <- di$vcov[i]
    list(group = gr, terms = I(terms), stddev = I(sqrt(diag(S))),
         corr = unname(cov2cor(S)))
  })
}

# Gaussian pseudo-log-likelihood at fixed beta, sigma^2 and covariances, for
# nested levels. levels: lowest first, each list(id = the unit's id on every
# row, Z = the unit's random-effect columns, Lambda with Sigma = s2 Lambda
# Lambda', w = the unit's unconditional weight on every row); e = y - X beta.
# A row enters its class as v v' with v = [Z_2 Lambda_2 | ... | Z_L Lambda_L |
# e]; a unit at level l sums its children's G with the children's conditional
# weights into K, splits off its own q_l columns, and passes up
# G = K22 - K21 M^-1 K12, D = sum c D + ln|M|, M = I + K11. A top unit adds
# -1/2 w [A ln(2 pi s2) + D + G_ee / s2], with A = sum_i w_i / w_top.
closed_form <- function(e, w1, levels, s2) {
  L <- length(levels)
  V <- cbind(do.call(cbind, lapply(levels, function(l) l$Z %*% l$Lambda)), e)
  q <- vapply(levels, function(l) ncol(l$Lambda), 1L)
  reduce <- function(r, l) {
    if (l == 1) {
      kids <- lapply(r, function(i) list(G = tcrossprod(V[i, ]), D = 0, A = 1))
      cw <- w1[r] / levels[[1]]$w[r]
    } else {
      parts <- split(r, levels[[l - 1]]$id[r])
      kids <- lapply(parts, reduce, l = l - 1)
      first <- vapply(parts, `[`, 1L, 1L)
      cw <- levels[[l - 1]]$w[first] / levels[[l]]$w[first]
    }
    K <- Reduce(`+`, Map(function(k, c) c * k$G, kids, cw))
    own <- seq_len(q[l])
    M <- diag(q[l]) + K[own, own, drop = FALSE]
    list(G = K[-own, -own, drop = FALSE] - K[-own, own, drop = FALSE] %*% solve(M, K[own, -own, drop = FALSE]),
         D = sum(cw * vapply(kids, `[[`, 0, "D")) + as.numeric(determinant(M)$modulus),
         A = sum(cw * vapply(kids, `[[`, 0, "A")))
  }
  tot <- 0
  for (r in split(seq_along(e), levels[[L]]$id)) {
    u <- reduce(r, L)
    tot <- tot + levels[[L]]$w[r[1]] * (-0.5) * (u$A * log(2 * pi * s2) + u$D + drop(u$G) / s2)
  }
  tot
}

# closed_form at WeMix's Gaussian estimates; `factors` and `survey_weights`
# are lowest level first.
closed_form_at <- function(spec, df, m, varcomp) {
  f <- as.formula(spec$r_formula)
  e <- df[[all.vars(f)[1]]] - drop(model.matrix(reformulas::nobars(f), df) %*% m$coef)
  w <- lapply(unlist(spec$survey_weights), function(col) df[[col]])
  levels <- lapply(seq_along(spec$factors), function(l) {
    vc <- Filter(function(b) b$group == spec$factors[[l]], varcomp)[[1]]
    S <- diag(vc$stddev, length(vc$stddev)) %*% vc$corr %*% diag(vc$stddev, length(vc$stddev))
    ev <- eigen(S / m$sigma^2, symmetric = TRUE)
    Z <- sapply(vc$terms, function(t) if (t == "(Intercept)") rep(1, nrow(df)) else df[[t]])
    list(id = as.integer(df[[spec$factors[[l]]]]), Z = matrix(Z, nrow(df)),
         Lambda = ev$vectors %*% diag(sqrt(pmax(ev$values, 0)), length(ev$values)),
         w = w[[l + 1]])
  })
  closed_form(e, w[[1]], levels, m$sigma^2)
}

fit_one <- function(spec) {
  df <- read_dataset(spec)
  gaussian <- spec$family == "gaussian"
  n_levels <- length(spec$survey_weights)
  conditional <- !is.null(spec$wemix_conditional)
  args <- list(formula = as.formula(spec$r_formula), data = df,
               weights = unlist(if (conditional) spec$wemix_conditional else spec$survey_weights))
  if (conditional) args$cWeights <- TRUE
  if (!gaussian) {
    args$family <- switch(spec$family, binomial = binomial(), poisson = poisson(),
                          stop("unsupported family: ", spec$family))
    args$nQuad <- as.integer(spec$nagq)
  }
  rm(list = ls(conv), envir = conv)
  m <- withCallingHandlers(do.call(WeMix::mix, args), warning = function(w) {
    cat(sprintf("%s: WeMix warning: %s\n", spec$name, conditionMessage(w)))
    invokeRestart("muffleWarning")
  })
  if (is.null(conv$ierr) && is.null(conv$not_converged))
    stop(spec$name, ": the trace on WeMix::mix did not fire")
  converged <- if (gaussian) isTRUE(conv$ierr == 0) else isFALSE(conv$not_converged)

  est <- list(beta = I(unname(m$coef)), se = I(unname(m$SE)), varcomp = varcomp_of(m))
  if (gaussian) est$sigma <- m$sigma
  v <- m$varDF
  se_vars <- as.list(if (gaussian)
    setNames(v$SEvcov, ifelse(is.na(v$var2), v$fullGroup, paste0(v$grp, ".", v$var2, ".", v$var1)))
    else m$var_theta)

  if (gaussian && n_levels > 2) {
    closed <- closed_form_at(spec, df, m, est$varcomp)
    cat(sprintf("%s: WeMix lnl %.10f  closed form at WeMix's estimates %.10f  diff %.2e\n",
                spec$name, m$lnl, closed, m$lnl - closed))
    if (abs(m$lnl - closed) > 1e-8)
      stop(spec$name, ": WeMix's lnl disagrees with the closed form; nothing written")
  }

  res <- list(
    dataset = spec$name, engine = "WeMix",
    engine_version = as.character(packageVersion("WeMix")),
    family = spec$family,
    converged = converged,
    coef_names = I(names(m$coef)),
    estimates = est,
    lnl = m$lnl,
    se_vars = se_vars,
    nquad = if (gaussian) NA else as.integer(spec$nagq),
    lnl_constants = "full")
  if (n_levels > 2)
    res <- append(res, list(lnlf = if (gaussian) m$lnlf(v = m$theta, beta = m$coef, sigma = m$sigma)$lnl
                                   else m$lnlf(c(m$coef, m$vars))), after = match("lnl", names(res)))
  # digits = NA writes 15 significant digits.
  write(toJSON(res, auto_unbox = TRUE, pretty = TRUE, digits = NA, na = "null"),
        file.path(out_dir, paste0(spec$name, ".json")))
  cat(sprintf("%-6s %-14s converged=%s lnl=%.10g%s\n", res$engine, spec$name,
              converged, m$lnl, if (is.null(res$lnlf)) "" else sprintf(" lnlf=%.10g", res$lnlf)))
}

# The survey tier only. VALIDATION_ONLY=<name>[,<name>...] fits only the named
# rows; a name that is not a survey-tier row stops the run.
specs <- Filter(function(s) identical(s$tier, "survey"), manifest$datasets)
only <- Sys.getenv("VALIDATION_ONLY")
if (nzchar(only)) {
  keep <- strsplit(only, ",")[[1]]
  unknown <- setdiff(keep, vapply(specs, `[[`, "", "name"))
  if (length(unknown) > 0)
    stop("VALIDATION_ONLY names no survey-tier row: ", paste(unknown, collapse = ", "))
  specs <- Filter(function(s) s$name %in% keep, specs)
}
for (spec in specs) fit_one(spec)
