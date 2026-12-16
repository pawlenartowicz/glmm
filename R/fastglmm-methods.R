# S3 methods for "fastglmm". Plain S3, deliberately NOT an
# S4 merMod subclass - merMod has slots this engine cannot fill, and a
# half-filled merMod breaks every downstream package that trusts the class.
# Engine-blocked accessors error with the reason rather than
# returning something silently different from what an lme4 user expects.

# Block `group` (1-based) of a fit's varcorr, `vech` (vech-packed:
# column-major lower-triangular), as its stddevs and correlation matrix, from
# the native stddev_corr.
.stddev_corr <- function(vech, group = 1L) {
  r <- .glmm_call("stddev_corr", list(vech = as.double(vech), group = group - 1L))
  list(stddev = r$stddev, correlation = r$corr)
}

# Whether the fit has variance estimates to print: a fit with random effects
# that did not converge carries NaN blocks.
.varcorr_estimated <- function(x) length(x$varcorr) > 0L && !anyNA(unlist(x$varcorr))

# The title, then the ML note, the survey line and the Weights line, each on
# a line of its own, when the native summary record `s` has them. print() and
# summary() both open with it.
.print_title <- function(s) {
  cat(s$method, "\n")
  if (!is.null(s$ml_note)) cat(s$ml_note, "\n", sep = "")
  if (!is.null(s$survey_header)) cat(s$survey_header, "\n", sep = "")
  if (!is.null(s$weights_line)) cat(s$weights_line, "\n", sep = "")
}

# The title of the coefficient table, naming a survey fit's standard error.
# Mirrors Summary.text() (glmm-py/glmm/summary.py) - change together.
.fixed_title <- function(s) {
  cat(if (is.null(s$se_label)) "Fixed effects:\n" else
    sprintf("Fixed effects (SE: %s):\n", s$se_label))
}

# A fit's `survey` as the native summary, compare_fits and contrast_test take
# it, NULL on a fit without survey weights.
.survey_arg <- function(object) {
  s <- object$survey
  if (is.null(s)) return(NULL)
  # A fit saved before `weights` and `conditional` has neither: the summary
  # then prints no Weights line.
  list(n_groups = as.double(unname(s$n_groups)), levels = as.character(s$levels),
       sum_weights = as.double(s$sum_weights), scaling = s$scaling,
       vcov = as.double(t(s$vcov)), names = rownames(s$vcov),
       estimate = unname(as.double(s$estimate)), variance = unname(as.logical(s$variance)),
       weights = s$weights, conditional = s$conditional)
}

# The number of observations, with each grouping and its level count (the
# groupings alone on a fit saved before the counts were kept).
.obs_line <- function(nobs, groups) {
  if (length(groups$names)) {
    sizes <- if (length(groups$levels) == length(groups$names)) {
      paste0(groups$names, ", ", groups$levels)
    } else {
      groups$names
    }
    cat("Number of obs: ", nobs, ", groups:  ", paste(sizes, collapse = "; "), "\n", sep = "")
  } else {
    cat("Number of obs:", nobs, "\n")
  }
}

#' @export
print.fastglmm <- function(x, digits = max(3L, getOption("digits") - 3L), ...) {
  s <- .summary_record(x)
  .print_title(s)
  cat("Formula: ", x$formula, "\n", sep = "")
  cat(" Family: ", x$family$family, " (", x$family$link, ")\n", sep = "")
  if (.varcorr_estimated(x)) {
    cat("Random effects:\n")
    print(VarCorr(x), digits = digits)
  }
  .obs_line(x$nobs, s$groups)
  .fixed_title(s)
  print.default(format(x$beta, digits = digits), print.gap = 2L, quote = FALSE)
  if (!x$converged) cat("Warning: fit did not converge\n")
  if (x$singular) cat("boundary (singular) fit: see help('isSingular')\n")
  invisible(x)
}

#' Summarize a fastglmm fit
#'
#' lme4's blocks in lme4's order: method line, formula, data, the criterion
#' (`REML criterion at convergence` on a REML fit, the `AIC BIC logLik deviance
#' df.resid` row on an ML fit, whose `deviance` is `-2 * logLik`, not always
#' [deviance()][deviance.fastglmm]), scaled residuals, random effects with
#' variances, the observation/group counts, the coefficient table, the
#' correlation of fixed effects, and a footer. The Python port's
#' `Fit.summary()` prints the same blocks - change together.
#'
#' The coefficient table follows lmerTest, `lm` and `glm`. A Gaussian mixed
#' model gets t tests on lmerTest's Satterthwaite degrees of freedom, with a
#' `df` column, on REML and ML fits. OLS and the Gamma and inverse-Gaussian
#' GLMs with an estimated dispersion get t tests on the residual df `n - p`,
#' printed in the footer (with `summary.lm`'s residual standard error and
#' R-squared lines on OLS). Binomial, Poisson and negative-binomial models, a
#' held dispersion and every GLMM get Wald z tests on the normal, as `glm` and
#' `glmer` do. A Gaussian mixed model fitted with `satterthwaite = FALSE`
#' gets z tests too, and the footer says the df were not computed. The t
#' p-values are the kernel's. The REML criterion is printed on REML fits (a
#' Gaussian mixed model fitted by REML, and an OLS fit made with
#' `REML = TRUE`); the AIC row is printed only on ML fits, because a REML AIC
#' invites exactly the across-models comparison it is not valid for.
#' `glance()` returns AIC/BIC on request either way.
#'
#' A Gaussian mixed model fitted with `REML = FALSE` is titled "Linear mixed
#' model fit by maximum likelihood", and `print()` and `summary()` print one
#' note on a line of its own directly under the title: "Note: p-values can be
#' somewhat anticonservative." It is a printed note, not a warning, and cannot
#' be switched off. REML, OLS, GLM and GLMM fits print no note.
#'
#' A mixed model gets one line under the number of observations with its
#' marginal and conditional R-squared and its adjusted intraclass correlation,
#' as `performance::r2_nakagawa` and `performance::icc` compute them, to
#' three decimals: `Marginal R2: 0.412, conditional R2: 0.705, adjusted ICC:
#' 0.498`. The values are computed when the summary is made. A Poisson or
#' negative binomial GLMM gets instead the line `R2 and ICC need a refit of the
#' null model: call r2(fit) and icc(fit)`, so a summary never refits. The line
#' is left out where the values are `NaN` (a Gamma model with a link other
#' than log, an inverse-Gaussian model, a fit that did not converge) and on a
#' fit saved by a version that did not keep its training data. [r2()] and
#' [icc()] give all four values.
#'
#' A survey-weighted fit (`survey_weights`) shows no R-squared: the line
#' gives the adjusted ICC alone (`Adjusted ICC: 0.498`) where [icc()] gives
#' it, that is on a Gaussian or binomial model with a random intercept and no
#' random slope, and the next line says `R2 is not shown on survey-weighted
#' fits`.
#'
#' On a weighted fit, the lines before `Optimizer evaluations` give the
#' weight power when it was estimated (`Weight power: 0.734 (estimated)`) or
#' fixed at a value other than 1; an estimate outside `[-1, 2]`, the range the
#' simulations behind it searched, adds a line saying so (a line, not a
#' warning: on weights that vary little it happens with nothing wrong); and on
#' a model standard error of an estimated power, a line that the standard
#' errors treat it as known (on an ML fit, also that the simulations
#' estimated it by REML). A robust fit's footnote names CR2 (with its
#' grouping factor) or HC2 and its df.
#'
#' A survey fit (`survey_weights`) prints the line `Survey-weighted fit
#' (pseudo-likelihood), 3 levels` (with its number of levels) under the title,
#' then a line naming each level's weight column and its grouping,
#' `Weights: w1 (rows), w2 (class), w3 (school)`, followed by `, conditional`
#' when `cWeights = TRUE` and by `, rows scaled to class size` or `, rows
#' scaled to effective size` under `survey_scaling` (both lines in `print()`
#' too), z tests
#' in a coefficient table titled `Fixed effects (SE: sandwich (CR1)):`, a
#' `Std.Error` column of the variances in the random-effects table, and its
#' pseudo-log-likelihood as the only criterion (`logLik`), with no AIC or BIC.
#'
#' @param object a [fastglmm] fit.
#' @param ... unused.
#' @return An object of class `"summary.fastglmm"` with `method` (the
#'   title), `ml_note` (the ML note, `NULL` when there is none), `survey_header`,
#'   `weights_line` and `se_label` (a survey fit's two lines and SE name, `NULL`
#'   on other fits), `groups`
#'   (the groupings' `names` and their `levels` counts), `coefficients`
#'   (`Estimate`, `Std. Error`, `df` on a Gaussian mixed model, then
#'   `t value` and `Pr(>|t|)`, or `z value` and `Pr(>|z|)`), `criterion`,
#'   `scaled_residuals` (`NULL` when the fit did not converge),
#'   `corr_fixed` (`NULL` when there is one coefficient) and `effect_sizes`
#'   (the named values `marginal_r2`, `conditional_r2` and `adjusted_icc` of
#'   the R-squared line, `adjusted_icc` alone on a survey-weighted fit, `NULL`
#'   when it is left out or points to [r2()]) and
#'   `r2_need_refit` (`TRUE` when it points to [r2()] and [icc()]) and
#'   `weight_power_lines` (the weight power's lines, empty when there are
#'   none).
#' @export
summary.fastglmm <- function(object, ...) {
  # A fit saved before .kernel_parts cannot lower its rows again, so it has
  # no R-squared line.
  e <- if (is.null(object$.kernel_parts)) list() else .effect_sizes(object, null_refit = FALSE)
  s <- .summary_record(object, if (length(e)) e, is.null(e), residuals = TRUE)
  coefficients <- cbind(Estimate = s$estimate, `Std. Error` = s$std_error)
  if (!is.null(s$coef_df)) coefficients <- cbind(coefficients, df = s$coef_df)
  coefficients <- cbind(coefficients, s$statistic, s$p_value)
  colnames(coefficients)[ncol(coefficients) - 1:0] <-
    c(paste(s$test, "value"), sprintf("Pr(>|%s|)", s$test))
  rownames(coefficients) <- names(object$beta)
  scaled <- s$scaled_residuals
  if (!is.null(scaled)) names(scaled) <- c("Min", "1Q", "Median", "3Q", "Max")
  corr_fixed <- s$corr_fixed
  if (!is.null(corr_fixed)) dimnames(corr_fixed) <- dimnames(object$vcov)
  effect_sizes <- c(marginal_r2 = s$r2_marginal, conditional_r2 = s$r2_conditional,
                    adjusted_icc = s$icc_adjusted)
  # A survey fit has no R-squared, so its values are the adjusted ICC or none.
  if (!length(effect_sizes) || !all(is.finite(effect_sizes))) effect_sizes <- NULL
  criterion <- unlist(s$criterion)
  # A fit without estimates has a NaN df.resid; NA, as glance() reports it.
  criterion[names(criterion) == "df.resid" & is.nan(criterion)] <- NA_real_
  structure(list(
    object = object,
    method = s$method,
    ml_note = s$ml_note,
    survey_header = s$survey_header,
    weights_line = s$weights_line,
    se_label = s$se_label,
    groups = s$groups,
    coefficients = coefficients,
    criterion = criterion,
    scaled_residuals = scaled,
    corr_fixed = corr_fixed,
    effect_sizes = effect_sizes,
    r2_need_refit = s$r2_need_refit,
    residual_df = if (!is.null(s$residual_df)) as.integer(s$residual_df),
    sigma = s$sigma,
    random_effects = s$random_effects,
    residual_variance = s$residual_variance,
    residual_variance_se = s$residual_variance_se,
    dispersion_label = s$dispersion_label,
    weight_power_lines = as.character(s$weight_power_lines),
    footnote = s$footnote
  ), class = "summary.fastglmm")
}

# The native summary record of a fit, which summary(), print() and tidy()
# read. Its scaled residuals need the rows `y` and `fitted`, sent only when
# `residuals` is TRUE (summary()). `%||%` keeps objects saved before a field
# existed printable.
.summary_record <- function(object, effect_sizes = NULL, need_refit = FALSE, residuals = FALSE) {
  .glmm_call("summary", list(
    fit = list(
      formula = object$formula, family = object$family_name, link = object$link,
      reml = isTRUE(object$reml), nagq = object$nAGQ, nobs = object$nobs, df = object$df,
      loglik = as.double(object$loglik), names = as.character(names(object$beta)),
      beta = unname(as.double(object$beta)), se = unname(as.double(object$se)),
      vcov = as.double(t(object$vcov)), aliased = unname(as.logical(object$aliased)),
      df_method = object$df_method %||% "none",
      coef_df = .optional(object$coef_df), coef_p = .optional(object$coef_p),
      dispersion = as.double(object$dispersion),
      dispersion_held = .optional(object$dispersion_held),
      varcorr = lapply(object$varcorr, as.double),
      re_group_names = as.character(object$re_group_names),
      re_group_terms = lapply(object$re_group_terms, as.character),
      re_term_index = object$re_term_index,
      ranef_levels = object$.kernel_parts$ranef_levels,
      re_group_levels = object$.kernel_parts$re_group_levels,
      y = if (residuals) as.double(object$y), fitted = if (residuals) as.double(object$fitted),
      weights = .optional(object$weights),
      weight_power = as.double(object$weight_power %||% 1),
      weight_power_estimated = isTRUE(object$estimated_weight_power),
      n_eval = object$n_eval, converged = isTRUE(object$converged),
      singular = isTRUE(object$singular),
      rss = object$rss %||% NaN, r_squared = object$r_squared %||% NaN,
      adj_r_squared = object$adj_r_squared %||% NaN, survey = .survey_arg(object)),
    effect_sizes = effect_sizes, need_refit = need_refit))
}

# The summary record's random effects and residual variance as the
# VarCorr.fastglmm object its print method lays out. The residual row keeps
# VarCorr's own arithmetic: its standard deviation is sqrt(phi) and its
# variance that value squared.
.varcorr_of_summary <- function(x) {
  out <- lapply(x$random_effects, function(b) {
    structure(list(), stddev = stats::setNames(b$stddev, b$terms),
              correlation = b$corr, term_index = b$term_index, variance_se = b$variance_se)
  })
  names(out) <- vapply(x$random_effects, `[[`, character(1), "group")
  structure(out, class = "VarCorr.fastglmm",
            sc = if (is.null(x$residual_variance)) NA_real_ else sqrt(x$residual_variance),
            sc_variance_se = x$residual_variance_se)
}

#' @export
print.summary.fastglmm <- function(x,
                                   digits = max(3L, getOption("digits") - 3L),
                                   ...) {
  object <- x$object
  .print_title(x)
  cat("Formula: ", object$formula, "\n", sep = "")
  cat("   Data: ", object$data_name, "\n", sep = "")
  cat(" Family: ", object$family$family, " (", object$family$link, ")\n\n",
      sep = "")
  if (length(x$criterion) == 1L) {
    cat(names(x$criterion), ": ", format(x$criterion, digits = digits + 1L),
        "\n\n", sep = "")
  } else {
    print(x$criterion, digits = digits + 1L)
    cat("\n")
  }
  if (!is.null(x$scaled_residuals)) {
    cat("Scaled residuals:\n")
    print(x$scaled_residuals, digits = digits)
    cat("\n")
  }
  if (length(x$random_effects)) {
    cat("Random effects:\n")
    print(.varcorr_of_summary(x), digits = digits, variance = TRUE)
  }
  .obs_line(object$nobs, x$groups)
  # Mirrors Summary._effect_size_lines() (glmm-py/glmm/summary.py) - change
  # together.
  e <- x$effect_sizes
  if (isTRUE(x$r2_need_refit)) {
    cat("R2 and ICC need a refit of the null model: call r2(fit) and icc(fit)\n")
  } else if (!is.null(x$survey_header)) {
    if (!is.null(e)) cat(sprintf("Adjusted ICC: %.3f\n", e[["adjusted_icc"]]))
    cat("R2 is not shown on survey-weighted fits\n")
  } else if (!is.null(e)) {
    cat(sprintf("Marginal R2: %.3f, conditional R2: %.3f, adjusted ICC: %.3f\n",
                e[["marginal_r2"]], e[["conditional_r2"]], e[["adjusted_icc"]]))
  }
  cat("\n")
  .fixed_title(x)
  # printCoefmat prints a lone NaN p-value (an infinite statistic) as "NaN";
  # it is printed "NA", as the Python port prints it.
  cf <- x$coefficients
  p_col <- ncol(cf)
  cf[is.nan(cf[, p_col]), p_col] <- NA
  # The df column is zapped as lme4's print.summary.merMod zaps it.
  if ("df" %in% colnames(cf)) {
    stats::printCoefmat(cf, digits = digits, na.print = "NA", zap.ind = 3L)
  } else {
    stats::printCoefmat(cf, digits = digits, na.print = "NA")
  }
  if (any(object$aliased)) {
    cat("(", sum(object$aliased),
        " coefficient(s) not defined because of singularities)\n", sep = "")
  }
  rdf <- x$residual_df
  if (!is.null(rdf) && identical(object$family_name, "gaussian")) {
    # summary.lm's two lines, printed as print.summary.lm prints them, except
    # that a value that is not finite prints NA. The Python port prints the
    # same - change together.
    num <- function(v, f) if (is.finite(v)) f(v) else "NA"
    cat("\nResidual standard error: ", num(x$sigma, function(v) format(signif(v, digits))),
        " on ", rdf, " degrees of freedom\n", sep = "")
    cat("Multiple R-squared: ", num(object$r_squared, function(v) formatC(v, digits = digits)))
    cat(",\tAdjusted R-squared: ",
        num(object$adj_r_squared, function(v) formatC(v, digits = digits)), "\n")
  }
  if (!is.null(x$corr_fixed)) {
    # Full names on both axes (lme4 abbreviates the columns) - the Python
    # port prints the same; change together.
    cat("\nCorrelation of Fixed Effects:\n")
    p <- nrow(x$corr_fixed)
    cf <- round(x$corr_fixed, 3)
    cf[is.nan(cf)] <- NA  # prints NA, as the Python port does
    m <- format(cf, nsmall = 3)
    m[upper.tri(m, diag = TRUE)] <- ""
    print(noquote(m[-1L, -p, drop = FALSE]), right = TRUE)
  }
  cat("\n")
  label <- x$dispersion_label
  if (!is.null(label)) {
    cat(label, ": ", format(object$dispersion, digits = digits),
        if (!is.null(rdf)) paste(" on", rdf, "degrees of freedom"), "\n", sep = "")
  }
  # Mirrors Summary.weight_power_lines (glmm-py/glmm/summary.py) - change together.
  if (length(x$weight_power_lines)) cat(x$weight_power_lines, sep = "\n")
  cat("Optimizer evaluations: ", object$n_eval,
      ", converged: ", object$converged, "\n", sep = "")
  if (object$singular) cat("boundary (singular) fit: see help('isSingular')\n")
  footer <- if (identical(.df_method(object), "disabled")) .DF_NOT_COMPUTED else x$footnote
  if (!is.null(footer)) cat(footer, "\n", sep = "")
  # Mirrors Summary.text() (glmm-py/glmm/summary.py) - change together. NROW()
  # keeps objects saved before `warnings` existed printable.
  w <- object$warnings
  if (NROW(w)) {
    cat("\nWarnings:\n")
    cat(sprintf("%s%s: %s. %s\n", toupper(substr(w$tier, 1L, 1L)), substring(w$tier, 2L),
                w$title, w$message), sep = "")
  }
  invisible(x)
}

#' @importFrom nlme fixef
#' @export
nlme::fixef

#' Extract fixed effects
#'
#' Adds a method to `nlme::fixef`, the generic `lme4::fixef` also uses (lme4
#' adds methods to nlme's generic rather than declaring its own), so a
#' [fastglmm] fit and an lme4 `merMod` fit dispatch through the same generic
#' regardless of load order, and `fixef(fit)` works without an explicit
#' `library(nlme)`.
#'
#' @param object a [fastglmm] fit.
#' @param ... unused.
#' @return Named numeric vector of fixed-effect estimates; aliased
#'   (rank-deficient) coefficients are `NA`, mirroring `lm`/lme4.
#' @export
fixef.fastglmm <- function(object, ...) object$beta

#' @export
vcov.fastglmm <- function(object, ...) object$vcov

#' @importFrom nlme VarCorr
#' @export
nlme::VarCorr

#' Variance components on the SD/correlation scale
#'
#' Returns one covariance matrix per grouping (declaration order), each with
#' `"stddev"` and `"correlation"` attributes, printed lme4-shaped. This is the
#' load-bearing accessor for parameter-recovery use: `attr(vc$g, "stddev")`
#' are the tau estimates and `attr(vc$g, "correlation")` the rho estimates,
#' straight from the kernel's `varcorr` (validated against lme4's `VarCorr`).
#'
#' For a **gaussian** mixed fit a `Residual` row is printed after the group
#' components, as in lme4, carrying `sigma()` (the residual standard deviation
#' of the fitted criterion, REML or ML with `REML = FALSE`, that the kernel
#' reports as `dispersion`).
#'
#' Adds a method to `nlme::VarCorr`, the generic `lme4::VarCorr` also uses
#' (lme4 adds methods to nlme's generic rather than declaring its own), so a
#' [fastglmm] fit and an lme4 `merMod` fit dispatch through the same generic
#' regardless of load order, and `VarCorr(fit)` works without an explicit
#' `library(nlme)`.
#'
#' @param x a [fastglmm] fit.
#' @param ... unused.
#' @return A list of class `"VarCorr.fastglmm"`, one named element per
#'   grouping.
#' @rdname VarCorr.fastglmm
#' @export
VarCorr.fastglmm <- function(x, ...) {
  out <- lapply(seq_along(x$varcorr), function(g) {
    sc <- .stddev_corr(x$varcorr[[g]], group = g)
    terms <- x$re_group_terms[[g]]
    v <- outer(sc$stddev, sc$stddev) * sc$correlation
    dimnames(v) <- list(terms, terms)
    attr(v, "stddev") <- stats::setNames(sc$stddev, terms)
    corr <- sc$correlation
    dimnames(corr) <- list(terms, terms)
    attr(v, "correlation") <- corr
    # The term of each column (1-based); the print method shows a
    # correlation only within one term.
    attr(v, "term_index") <- x$re_term_index[[g]]
    v
  })
  names(out) <- x$re_group_names
  # "sc" mirrors lme4's residual-sd attribute name; NA for non-gaussian
  # families (phi==1 families have no free residual scale; gamma's
  # sqrt(phi) is a dispersion, reported by sigma(), not a Residual row).
  structure(out, class = "VarCorr.fastglmm",
            family = x$family_name,
            sc = if (x$family_name == "gaussian") sqrt(x$dispersion)
                 else NA_real_)
}

#' @param digits number of significant digits to print.
#' @param variance add a `Variance` column before `Std.Dev.` (lme4's
#'   `print.summary.merMod` shape; the bare `print.fastglmm` header keeps
#'   `Std.Dev.` only, as `lme4::print.merMod` does).
#' @rdname VarCorr.fastglmm
#' @export
print.VarCorr.fastglmm <- function(x,
                                   digits = max(3L,
                                                getOption("digits") - 3L),
                                   variance = FALSE,
                                   ...) {
  # A survey fit's summary carries the standard errors of its variances.
  has_se <- variance && any(vapply(x, function(b) !is.null(attr(b, "variance_se")), NA))
  cols <- c("Groups", "Name", if (variance) "Variance", if (has_se) "Std.Error", "Std.Dev.",
            "Corr")
  cells <- list()
  for (g in seq_along(x)) {
    sd <- attr(x[[g]], "stddev")
    corr <- attr(x[[g]], "correlation")
    term <- attr(x[[g]], "term_index")
    # A grouping the fit has no variance estimate for (a NaN block) prints no rows.
    if (anyNA(sd)) next
    for (i in seq_along(sd)) {
      # As lme4: a correlation only between two columns of one term, whose
      # columns are contiguous; two terms are uncorrelated by the model.
      # as.data.frame.VarCorr.fastglmm uses the same test; change together.
      same <- seq_len(i - 1L)
      if (i <= length(term)) same <- same[term[same] == term[i]]
      corr_cells <- if (length(same)) {
        v <- round(corr[i, same], 2)
        v[is.nan(v)] <- NA  # prints NA, as the Python port does
        paste(format(v, nsmall = 2), collapse = " ")
      } else {
        ""
      }
      row <- c(if (i == 1L) names(x)[g] else "", names(sd)[i])
      if (variance) row <- c(row, format(sd[i]^2, digits = digits))
      if (has_se) row <- c(row, format(attr(x[[g]], "variance_se")[i], digits = digits))
      row <- c(row, format(sd[i], digits = digits), corr_cells)
      cells[[length(cells) + 1L]] <- row
    }
  }
  sc <- attr(x, "sc")
  if (!is.null(sc) && is.finite(sc)) {
    row <- c("Residual", "")
    if (variance) row <- c(row, format(sc^2, digits = digits))
    if (has_se) row <- c(row, format(attr(x, "sc_variance_se") %||% NA_real_, digits = digits))
    row <- c(row, format(sc, digits = digits), "")
    cells[[length(cells) + 1L]] <- row
  }
  # A fit with no variance estimates and no finite residual scale leaves no rows.
  if (!length(cells)) {
    cat("No variance estimates.\n")
    return(invisible(x))
  }
  rows <- as.data.frame(do.call(rbind, cells), stringsAsFactors = FALSE)
  names(rows) <- cols
  print(rows, row.names = FALSE, right = FALSE)
  invisible(x)
}

#' @details `as.data.frame()` returns lme4's long table, in lme4's default
#'   order (`order = "cov.last"`): columns `grp`, `var1`, `var2`, `vcov` and
#'   `sdcor`. Per grouping it has one variance row per column (`var2` is
#'   `NA`), then one covariance row per correlated pair, in lower-triangle
#'   column-major order (`var1` is the earlier column); a grouping with no
#'   estimates has no rows. A gaussian fit ends with a `Residual` row. lme4
#'   also adds a `Residual` row for a Gamma or inverse-Gaussian fit; fastglmm
#'   does not. Unlike lme4, which splits `(1 | g) + (0 + x | g)` into groups `g` and `g.1`,
#'   fastglmm keeps one grouping `g` with two terms, so both rows have
#'   `grp = "g"` and there is no covariance row between them.
#' @param row.names,optional unused; part of the `as.data.frame` signature.
#' @param order only `"cov.last"`, lme4's default; `"lower.tri"` is refused.
#' @rdname VarCorr.fastglmm
#' @export
as.data.frame.VarCorr.fastglmm <- function(x, row.names = NULL,
                                           optional = FALSE,
                                           order = "cov.last", ...) {
  match.arg(order, "cov.last")
  grp <- var1 <- var2 <- character()
  vcov <- sdcor <- numeric()
  for (g in seq_along(x)) {
    v <- x[[g]]
    sd <- attr(v, "stddev")
    if (anyNA(sd)) next
    term <- attr(v, "term_index")
    nm <- names(sd)
    # which() walks the matrix column-major: j outer, i inner, as lme4.
    ij <- which(lower.tri(v), arr.ind = TRUE)
    # print.VarCorr.fastglmm uses the same same-term test; change together.
    keep <- ij[, 1] > length(term) | term[ij[, 2]] == term[ij[, 1]]
    ij <- ij[keep, , drop = FALSE]
    grp <- c(grp, rep(names(x)[g], length(sd) + nrow(ij)))
    var1 <- c(var1, nm, nm[ij[, 2]])
    var2 <- c(var2, rep(NA_character_, length(sd)), nm[ij[, 1]])
    vcov <- c(vcov, diag(v), v[ij])
    sdcor <- c(sdcor, sd, attr(v, "correlation")[ij])
  }
  sc <- attr(x, "sc")
  if (!is.null(sc) && is.finite(sc)) {
    grp <- c(grp, "Residual")
    var1 <- c(var1, NA_character_)
    var2 <- c(var2, NA_character_)
    vcov <- c(vcov, sc^2)
    sdcor <- c(sdcor, sc)
  }
  data.frame(grp = grp, var1 = var1, var2 = var2, vcov = unname(vcov),
             sdcor = unname(sdcor), stringsAsFactors = FALSE)
}

#' Residual scale
#'
#' The residual standard deviation for **gaussian** fits (`sqrt` of the
#' kernel's dispersion: `RSS/(n-p)` for a linear model, matching
#' `summary.lm`'s sigma; for a mixed model the residual variance of the
#' fitted criterion, REML or ML with `REML = FALSE`, matching `lme4::sigma`),
#' `sqrt(phi)` for Gamma and inverse-Gaussian, and
#' `1` for binomial/poisson/negative-binomial (the scale is fixed, as in
#' lme4).
#'
#' @param object a [fastglmm] fit.
#' @param ... unused.
#' @export
sigma.fastglmm <- function(object, ...) {
  fam <- object$family_name
  if (fam %in% c("gaussian", "gamma", "inversegaussian")) {
    sqrt(object$dispersion)
  } else {
    1
  }
}

#' @export
nobs.fastglmm <- function(object, ...) object$nobs

#' Formula, family, and model frame accessors
#'
#' `formula()` returns the model formula as given, as a formula object, so
#' `update(m, . ~ . + z)` works. The R side never builds a `terms` object
#' (the parser is Rust-side), and synthesizing one would disagree with how
#' the model was actually built, which is also why `terms()` errors.
#'
#' @param x,formula,object a [fastglmm] fit.
#' @param ... unused.
#' @export
formula.fastglmm <- function(x, ...) {
  # The fit keeps the formula as a string (print, summary, anova and the
  # comparison read it). The global environment is safe because the formula
  # reaches Rust as a string and every variable is read from `data`; any
  # calling frame could hold a fit, which update() would then carry along in
  # the new fit's call.
  stats::as.formula(x$formula, env = globalenv())
}

#' @rdname formula.fastglmm
#' @export
family.fastglmm <- function(object, ...) object$family

#' @rdname formula.fastglmm
#' @export
model.frame.fastglmm <- function(formula, ...) formula$frame

#' Confidence intervals: Wald, or profile likelihood
#'
#' `method = "Wald"` (the default) gives intervals off the Wald standard errors
#' that follow [summary()][summary.fastglmm] coefficient by coefficient: the t
#' quantile on the row's degrees of freedom where the summary tests with t
#' (Satterthwaite df on a Gaussian mixed model, `n - p` on OLS and the Gamma and
#' inverse-Gaussian GLMs, as [stats::confint.lm]), the normal quantile where it
#' tests with z. On a Gaussian mixed model fitted with `satterthwaite = FALSE`
#' the intervals are normal and a message says the df were not computed. A row
#' whose df was lost on a fit that tests with t gives a `NaN` interval. The
#' Python port's `Fit.confint()` computes the same intervals through the same
#' kernel function.
#'
#' `method = "profile"` gives profile-likelihood intervals of a Gaussian mixed
#' model, as lme4's `confint(method = "profile")` computes them: one row per
#' random-effect SD and correlation, the residual SD and coefficient, named as
#' lme4 names them (`"sd_(Intercept)|Subject"`, `"cor_Days.(Intercept)|Subject"`,
#' `"sigma"`, then the coefficients). Each parameter is held at points on each
#' side of its estimate while the others are re-optimized, and a bound is where
#' the signed root of the deviance change reaches the normal quantile of
#' `level`. The profiles are of the ML deviance: a REML fit is refitted by ML
#' first, as lme4 does. An SD estimated at 0 has 0 as its lower bound, and a
#' correlation whose profile stays inside the cutoff up to -1 or 1 has that
#' limit. An undetermined bound is `NA`. A random-slope column far from zero
#' can leave poor or undetermined bounds on the rows of its own random-effect
#' block; centering the column avoids this. A GLMM, a model without random
#' effects, a design with an aliased column, and a survey fit
#' (`survey_weights`) are refused with an error. The
#' Python port's `Fit.profile_confint()` computes the same intervals.
#'
#' `method = "boot"` is not available: bootstrap intervals need refitting
#' infrastructure not built yet.
#'
#' @param object a [fastglmm] fit.
#' @param parm the rows to include (default all). With `method = "Wald"`,
#'   coefficient names or indices; with `method = "profile"`, row names, or
#'   lme4's shortcuts `"theta_"` (the SDs, correlations and `"sigma"`) and
#'   `"beta_"` (the coefficients).
#' @param level confidence level.
#' @param method `"Wald"` or `"profile"`.
#' @param ... unused.
#' @return A matrix of lower and upper bounds. With `method = "Wald"`, one row
#'   per coefficient, aliased coefficients `NaN` rows; with
#'   `method = "profile"`, one row per profiled parameter in glmm's order
#'   (per grouping the SDs and correlations column-major, each SD followed by
#'   its correlations, then `sigma`, then the coefficients; lme4 2.0 lists a
#'   block's SDs before its correlations, so match rows to lme4's by name),
#'   `NA` for an undetermined bound, and the attribute `notes`: a character
#'   vector that says the profiles ran on the ML fit (and that a REML fit was
#'   refitted by ML), then names each row with an `NA` bound.
#' @export
confint.fastglmm <- function(object, parm, level = 0.95,
                             method = c("Wald", "profile"), ...) {
  if (identical(method, c("Wald", "profile"))) method <- "Wald"
  if (!(is.character(method) && length(method) == 1L && method %in% c("Wald", "profile"))) {
    stop("confint(method = ", paste(deparse(method), collapse = ""), ") is not available; ",
         "method = \"Wald\" and method = \"profile\" are supported",
         call. = FALSE)
  }
  if (identical(method, "profile")) {
    return(.profile_confint(object, if (missing(parm)) NULL else as.character(parm), level))
  }
  est <- object$beta
  if (missing(parm)) parm <- names(est)
  # A fit saved before `coef_df` existed has no df: normal intervals, as such a
  # fit's summary() tests with z.
  coef_df <- object$coef_df %||% rep(NaN, length(est))
  ci <- .glmm_call("confint", list(beta = as.double(est), se = as.double(object$se),
                                   coef_df = as.double(coef_df),
                                   df_method = .df_method(object), level = level))
  out <- cbind(stats::setNames(ci$lower, names(est)),
               stats::setNames(ci$upper, names(est)))[parm, , drop = FALSE]
  colnames(out) <- .ci_colnames(level)
  if (identical(.df_method(object), "disabled")) message(.DF_NOT_COMPUTED)
  out
}

# confint()'s column names, "2.5 %" and "97.5 %" at level 0.95, as stats
# names them.
.ci_colnames <- function(level) {
  a <- (1 - level) / 2
  paste(format(100 * c(a, 1 - a), trim = TRUE, scientific = FALSE, digits = 3), "%")
}

# confint(method = "profile"): the native profile_intervals on the fit's
# training columns, as lme4's bounds matrix; NaN (an undetermined bound)
# becomes NA, and the native notes ride as the attribute "notes".
.profile_confint <- function(object, parm, level) {
  r <- .glmm_call("profile_intervals", c(.training_columns(object), list(
    reml = isTRUE(object$reml), weight_power = as.double(object$weight_power %||% 1),
    weight_power_estimated = isTRUE(object$estimated_weight_power),
    level = level, parm = parm)))
  out <- cbind(r$lower, r$upper)
  out[is.nan(out)] <- NA_real_
  dimnames(out) <- list(r$names, .ci_colnames(level))
  attr(out, "notes") <- r$notes
  out
}

#' Is the fit singular?
#'
#' `TRUE` when a variance component is at zero or a random-effect standard
#' deviation is at most 1e-3 times the fit's largest (the kernel computes it;
#' see `glmm::Fit::singular`). This is fastglmm's own rule: `lme4::isSingular`
#' compares its `tol` with the relative covariance factor, which is on
#' another scale, so `tol` is not used here.
#'
#' Two packages, one generic name, and neither one may depend on the other.
#' `isSingular` is lme4's own generic (unlike `fixef`/`ranef`/`VarCorr`
#' above, it has no shared upstream generic such as nlme's to add a method
#' to). fastglmm declares its own `isSingular` generic too, so
#' `isSingular(fit)` on a [fastglmm] fit works even with lme4 not installed
#' at all.
#'
#' Whichever package is attached last wins the bare `isSingular` name in the
#' search path, so both directions still need to work. When lme4's generic
#' is the one left in scope, this method also being registered directly on
#' lme4's generic (by delayed S3 registration - it only activates if and
#' when lme4 happens to be loaded) is what makes a [fastglmm] fit still
#' dispatch correctly. When fastglmm's generic is the one left in scope
#' instead, `isSingular.default` below is what makes a `merMod` fit still
#' dispatch correctly - by forwarding to lme4's generic **only for a
#' `merMod` object, and only when the lme4 namespace is already loaded**,
#' never by loading it: a `merMod` object cannot exist without lme4 already
#' loaded in the first place, so this never needs to load anything, and this
#' package still does not depend on lme4 (not even as a Suggests - the one
#' place lme4 is used live is the hand-run comparison in `tools/`). The
#' `merMod` check also matters on its own: lme4's S4 default method calls
#' `UseMethod("isSingular")`, which lands back here for any object that is
#' neither a `fastglmm` fit nor a `merMod` - forwarding unconditionally
#' would call lme4's generic again and recurse until the C stack fills up,
#' so anything else still falls through to the plain error below.
#'
#' @param x a [fastglmm] fit.
#' @param tol not used; giving it raises a `"fastglmm_argument_ignored"`
#'   warning.
#' @param ... unused.
#' @export
isSingular <- function(x, ...) UseMethod("isSingular")

#' @rdname isSingular
#' @export
#' @exportS3Method lme4::isSingular
isSingular.fastglmm <- function(x, tol, ...) {
  if (!missing(tol)) {
    warning(warningCondition(paste(
      "tol is not used: isSingular() on a fastglmm fit returns its singular flag,",
      "which is TRUE when a variance component is at zero or a random-effect",
      "standard deviation is at most 1e-3 times the fit's largest."),
      class = .note_class("argument_ignored"), call = NULL))
  }
  x$singular
}

#' @rdname isSingular
#' @export
isSingular.default <- function(x, ...) {
  if (isNamespaceLoaded("lme4") && inherits(x, "merMod")) {
    getExportedValue("lme4", "isSingular")(x, ...)
  } else {
    stop("isSingular() does not know how to handle an object of class '",
         class(x)[[1L]], "'. This package's own method handles a fastglmm ",
         "fit directly; any other class needs its own package loaded ",
         "first (a merMod fit needs lme4, for example).", call. = FALSE)
  }
}

# -- Conditional modes, predictions and simulated responses. ---------------

#' @importFrom nlme ranef
#' @export
nlme::ranef

#' Random-effect conditional modes
#'
#' The conditional modes (BLUPs) `b-hat`, in `lme4::ranef`'s shape: a named list
#' of data frames, one per grouping factor in the order the formula declares
#' them, with one row per level and one column per random-effect term.
#'
#' The labels come from the kernel, not from this package: which internal layout
#' a grouping factor lands in is a data-dependent speed decision, so only the
#' layer that made it can say which level a number belongs to. Padded slots of a
#' nested grouping carry no level and are not reported.
#'
#' With `condVar = TRUE` (the default) each data frame carries a `postVar`
#' attribute, as lme4's does: an array of terms x terms x levels holding each
#' level's conditional covariance of its random effects given the data, at the
#' fitted parameters. A fit made with `condvar = FALSE` has none, and some
#' layouts form none: a model with random slopes on two or more groupings, a
#' Gaussian model where the fit cannot pick a first grouping that leaves at most
#' 500 levels, and no random slope, in the other crossed groupings, one over
#' the dense size limit (all fitted by the sparse solver), and a GLMM on the
#' packed layout. There an explicit `condVar = TRUE` is an error, and
#' the default leaves the attribute off.
#'
#' Adds a method to `nlme::ranef`, the generic `lme4::ranef` also uses (lme4
#' adds methods to nlme's generic rather than declaring its own), so a
#' [fastglmm] fit and an lme4 `merMod` fit dispatch through the same generic
#' regardless of load order, and `ranef(fit)` works without an explicit
#' `library(nlme)`.
#'
#' @param object a [fastglmm] fit.
#' @param condVar `TRUE` (the default) to attach the conditional variances as
#'   a `postVar` attribute, `FALSE` for the modes alone.
#' @param ... unused.
#' @return A named `list` of `data.frame`s, empty for a fit with no random
#'   effects or one that did not converge.
#' @export
ranef.fastglmm <- function(object, condVar = TRUE, ...) {
  if (!(is.logical(condVar) && length(condVar) == 1L && !is.na(condVar))) {
    stop(sprintf("condVar must be TRUE or FALSE, got %s", .arg_repr(condVar)), call. = FALSE)
  }
  asked <- !missing(condVar)
  blocks <- object$ranef_blocks
  out <- lapply(blocks, function(b) {
    q <- length(b$terms)
    n <- length(b$levels)
    # `values` arrives row-major (level-major, terms within a level), which is
    # byrow = TRUE for R's column-major matrix().
    m <- matrix(as.double(b$values), nrow = n, ncol = q, byrow = TRUE,
                dimnames = list(b$levels, b$terms))
    re <- as.data.frame(m, stringsAsFactors = FALSE)
    if (condVar) {
      cv <- as.double(b$condvar %||% double())
      if (length(cv)) {
        attr(re, "postVar") <- .post_var(cv, q, n)
      } else if (asked && n && !is.null(object$survey)) {
        stop("a survey-weighted fit has no conditional variances; use condVar = FALSE ",
             "for the modes alone.", call. = FALSE)
      } else if (asked && n) {
        stop("this fit has no conditional variances: it was fitted with condvar = FALSE, ",
             "or its random effects were fitted on a layout that does not form them (an ",
             "extra grouping with a random slope, a model over the dense size limit, or a ",
             "GLMM on the packed layout). Refit with condvar = TRUE, or use ",
             "condVar = FALSE for the modes alone.", call. = FALSE)
      }
    }
    re
  })
  names(out) <- vapply(blocks, function(b) b$group, character(1))
  out
}

# lme4's postVar, terms x terms x levels, from `cv`: per level the vech of its
# q x q block (column-major lower triangle), level after level.
.post_var <- function(cv, q, n) {
  v <- q * (q + 1L) / 2L
  low <- lower.tri(diag(q), diag = TRUE)
  out <- array(0, c(q, q, n))
  for (l in seq_len(n)) {
    m <- matrix(0, q, q)
    # A logical index walks the matrix column-major, as the vech is packed.
    m[low] <- cv[(l - 1L) * v + seq_len(v)]
    m[upper.tri(m)] <- t(m)[upper.tri(m)]
    out[, , l] <- m
  }
  out
}

#' Predictions
#'
#' Predictions on new rows, as `lme4::predict.merMod`: the linear predictor at
#' the fixed effects and, by default, the conditional modes of every grouping
#' (`re.form = NULL`), or the fixed effects alone (`re.form = NA`).
#'
#' `newdata` is lowered as the model frame was: each factor coded with the
#' fit's levels by label (a level of a fixed factor the fit did not see is an
#' error), the fit's column order and transforms, and an `offset()` term
#' evaluated on the new rows. A grouping level the fit did not see gets a
#' random effect of zero for that grouping, with a warning of class
#' `fastglmm_new_grouping_levels`; `allow.new.levels = FALSE` makes it an
#' error, as it is by default in lme4. A `newdata` without the grouping
#' columns predicts with `re.form = NA` only. A row with a missing value is
#' refused. A model fitted with the `offset=` argument predicts its own rows
#' only: give the offset as an `offset()` term in the formula to predict new
#' rows.
#'
#' The standard error is lme4's (`se.fit = TRUE`), with the variance
#' parameters held at their estimates; on a GLMM it uses the fit's
#' fixed-effect covariance (`wald.se`), where lme4 uses the RX one. On the
#' response scale it is the delta method's, and the interval is the inverse
#' link of the link-scale one. A fit with no conditional variances (see
#' [ranef()][ranef.fastglmm]) has a standard error in `re.form = NA` mode
#' only. On a robust fit (`$se_type` `"robust"`) the standard error and
#' interval are model-based, as on the same fit with `se_type = "model"`,
#' with a `"fastglmm_predict_se_model_based"` warning: their formula holds
#' only with the model's covariance. A fit with no estimates (every
#' coefficient `NA`: a fit that stopped before estimating anything, such as
#' too few rows or a degenerate design) predicts `NA`, with an `NA` standard
#' error and `NA` bounds. A row outside the row space of a rank-deficient fit
#' (one with aliased columns) is not estimable: its prediction, standard
#' error, interval and future bounds are `NaN`, with a warning of class
#' `fastglmm_rows_not_estimable`, as `predict.lm(rankdeficient = "NA")` gives
#' `NA`; rows inside the row space use the kept coefficients as before. On the
#' response scale of a Gamma inverse-link or
#' inverse-Gaussian `1/mu^2` model, a row whose linear predictor is at or
#' below 0 has no mean, so its prediction, standard error, interval and
#' future bounds are `NaN`; on a row with a linear predictor above 0, an
#' interval end at or below 0 maps to `Inf`.
#'
#' @param object a [fastglmm] fit.
#' @param newdata a data frame of new rows with the columns the formula reads
#'   other than the response; missing for the model frame's rows.
#' @param re.form `NULL` (the default) or `NA`; see above.
#' @param type `"link"` (the default) for the linear predictor, `"response"`
#'   for the mean.
#' @param allow.new.levels whether a grouping level the fit did not see is
#'   accepted (the default) or an error.
#' @param se.fit whether to return the standard error and the interval at
#'   `level`.
#' @param level the coverage of the interval and of the future bounds.
#' @param future whether to return the bounds of a future observation on the
#'   response scale (a non-Gaussian mixed model only): the family's quantiles
#'   mixed over the uncertainty of the linear predictor.
#' @param ... unused.
#' @return A numeric vector named by the rows; with `se.fit` or `future`, a
#'   list: `fit`, then `se.fit`, `lower` and `upper` with `se.fit`, and
#'   `future.lower` and `future.upper` with `future`.
#' @export
predict.fastglmm <- function(object, newdata, re.form = NULL, type = c("link", "response"),
                             allow.new.levels = TRUE, se.fit = FALSE, level = 0.95,
                             future = FALSE, ...) {
  type <- .choice(type, c("link", "response"))
  # re.form = NA is R's spelling of "no random effects"; the native code reads
  # it as the string "NA" and refuses any other value but NULL.
  re_form <- if (is.atomic(re.form) && length(re.form) == 1L && is.na(re.form)) {
    "NA"
  } else if (inherits(re.form, "formula")) {
    paste(deparse(re.form, width.cutoff = 500L), collapse = " ")
  } else {
    re.form
  }
  train <- .training_columns(object)
  if (missing(newdata) || is.null(newdata)) {
    has_new <- FALSE
    new <- list()
    rows <- .row_labels(object)
  } else {
    newdata <- as.data.frame(newdata)
    # The columns the formula reads on new rows, the response left out (the
    # native predict_columns); one it reads but newdata lacks is left to the
    # native predict to name, as a grouping column may be absent.
    vars <- .glmm_call("predict_columns", list(formula = object$formula,
                                               available = names(newdata)))
    # Mirrors `_prepare_columns` in the Python port: change together.
    dup <- intersect(names(newdata)[duplicated(names(newdata))], vars)
    if (length(dup)) {
      stop("data has duplicate column name(s): ", paste(dup, collapse = ", "), call. = FALSE)
    }
    if (anyNA(newdata[vars])) {
      stop("newdata has a missing value in a column the formula uses; drop those rows first",
           call. = FALSE)
    }
    has_new <- TRUE
    new <- .marshal(newdata, vars, .formula_columns(object$formula, newdata)$numeric_only)
    rows <- rownames(newdata)
  }
  r <- .glmm_call("predict", c(train, list(
    parts = .stored_numbers(object), new_numeric = new$numeric,
    new_factors = new$factors, n_rows = as.double(length(rows)), scale = type,
    re_form = re_form, allow_new_levels = allow.new.levels, se = se.fit,
    level = level, future = future,
    # New rows are the caller's own: newdata with a missing value is refused.
    row_index = if (has_new) integer() else .row_index(object), row_base = 1L)))
  for (note in r$notes) {
    if (note$kind %in% c("predict_se_model_based", "rows_not_estimable",
                         "new_grouping_levels")) {
      warning(warningCondition(note$message,
        class = c(paste0("fastglmm_", note$kind), "fastglmm_diagnostic"), call = NULL))
    }
  }
  named <- function(v) stats::setNames(as.double(v), rows)
  fit <- named(r$fit)
  if (!se.fit && !future) return(fit)
  out <- list(fit = fit)
  if (se.fit) {
    out$se.fit <- named(r$se)
    out$lower <- named(r$lower)
    out$upper <- named(r$upper)
  }
  if (future) {
    out$future.lower <- named(r$future_lower)
    out$future.upper <- named(r$future_upper)
  }
  out
}

#' Simulated responses
#'
#' `nsim` draws of the response on the model frame's rows, as
#' `lme4::simulate.merMod`: each draw takes new random effects from the fitted
#' covariance, then the family's draw around the conditional mean with the
#' fitted dispersion; a binomial draw is a proportion of the row's trials.
#' The draws come from the crate's own generator, so a seed gives the same
#' draws on every platform.
#'
#' @param object a [fastglmm] fit.
#' @param nsim the number of draws, a whole number from 1 to 1000000.
#' @param seed a whole number from 0 to 2^53, or `NULL` (the default) to take
#'   one from R's random number generator (so `set.seed()` fixes it).
#' @param ... unused.
#' @return A data frame of `nobs(object)` rows and columns `sim_1`, ...,
#'   `sim_<nsim>`, with the seed used as its `"seed"` attribute.
#' @export
simulate.fastglmm <- function(object, nsim = 1, seed = NULL, ...) {
  if (is.null(seed)) seed <- sample.int(.Machine$integer.max, 1L)
  draws <- .glmm_call("simulate", c(.training_columns(object), list(
    parts = .stored_numbers(object), nsim = nsim, seed = seed,
    row_index = .row_index(object), row_base = 1L)))
  out <- as.data.frame(matrix(draws, nrow = object$nobs, ncol = nsim))
  names(out) <- paste0("sim_", seq_len(nsim))
  rownames(out) <- .row_labels(object)
  attr(out, "seed") <- seed
  out
}

# Each model frame row's 1-based position in the caller's data, or integer()
# (the frame's own rows, counted from 1) on a fit saved before it was kept.
.row_index <- function(object) as.integer(object$.row_index %||% integer())

# The names of the model frame's rows: its row names, except on a tibble,
# which drops row names on subsetting, where the 1-based positions in the
# caller's data stand in (`lm` names a tibble's rows the same way).
.row_labels <- function(object) {
  if (inherits(object$frame, "tbl_df") && !is.null(object$.row_index)) {
    as.character(object$.row_index)
  } else {
    rownames(object$frame)
  }
}

# The fit's training data as fastglmm() passed it to the native code: the
# formula, the factor columns the fit kept, the other columns of the model
# frame marshalled again, the family, the weights and the offset.
.training_columns <- function(object) {
  if (is.null(object$.kernel_parts)) {
    stop("this fit was made by a fastglmm version that did not keep what predict(), ",
         "simulate(), pairwise(), r2() and icc() read. Refit the model with this version.",
         call. = FALSE)
  }
  frame <- object$frame
  read <- .formula_columns(object$formula, frame)
  kept <- object$.factor_columns
  cols <- .marshal(frame, setdiff(read$used, names(kept)), read$numeric_only)
  list(formula = object$formula, numeric = cols$numeric, factors = c(kept, cols$factors),
       family = object$family_name, link = object$link,
       weights = .optional(frame[["(weights)"]]), offset = .optional(frame[["(offset)"]]),
       survey_levels = .survey_levels(frame))
}

# The fit's numbers as the native predict, simulate and effect_sizes take
# them (`parts`).
.stored_numbers <- function(object) {
  c(list(beta = as.double(object$beta), vcov = as.double(t(object$vcov)),
         model_vcov = .model_vcov_arg(object), varcorr = object$varcorr, dispersion = as.double(object$dispersion),
         weight_power = as.double(object$weight_power %||% 1)),
    object$.kernel_parts)
}

# The native effect_sizes of a fit: list(marginal, conditional, adjusted,
# unadjusted), or NULL on a Poisson or negative binomial GLMM when null_refit
# is FALSE (the values need a refit of the null model).
.effect_sizes <- function(object, null_refit) {
  .glmm_call("effect_sizes", c(.training_columns(object), list(
    parts = .stored_numbers(object), aliased = unname(as.logical(object$aliased)),
    converged = isTRUE(object$converged), objective = object$objective,
    objective_nodes = as.integer(object$objective_nodes), null_refit = null_refit)))
}

#' Fitted values
#'
#' The conditional means `mu-hat` per row of the model frame - `lme4::fitted`'s
#' quantity, including the random-effect contribution and any offset, on the
#' response scale.
#'
#' @param object a [fastglmm] fit.
#' @param ... unused.
#' @return A named numeric vector, named by the model frame's row names. NaN
#'   for a fit that did not converge.
#' @export
fitted.fastglmm <- function(object, ...) {
  v <- as.double(object$fitted)
  if (length(v) == nrow(object$frame)) names(v) <- .row_labels(object)
  v
}

#' Residuals
#'
#' `type = "response"` is `y - fitted(object)`; `type = "pearson"` divides by
#' `sqrt(phi * V(mu) / w)` with the family's variance function. Deviance and
#' working residuals are not offered: a wrong default would silently differ
#' from `lme4::residuals(type=)`. Their sum of squares is
#' [deviance()][deviance.fastglmm].
#'
#' @param object a [fastglmm] fit.
#' @param type `"response"` or `"pearson"`.
#' @param ... unused.
#' @export
residuals.fastglmm <- function(object, type = "response", ...) {
  if (!(is.character(type) && length(type) == 1L && type %in% c("response", "pearson"))) {
    stop(sprintf("type must be 'response' or 'pearson', got %s", .arg_repr(type)),
         call. = FALSE)
  }
  mu <- as.double(object$fitted)
  if (anyNA(mu)) {
    stop("residuals are unavailable: the fit did not converge, so no fitted values are available",
         call. = FALSE)
  }
  r <- if (type == "pearson") {
    .glmm_call("pearson_residuals", list(
      family = object$family_name, y = as.double(object$y), fitted = mu,
      weights = .optional(object$weights), dispersion = as.double(object$dispersion),
      weight_power = as.double(object$weight_power %||% 1)))
  } else {
    as.double(object$y) - mu
  }
  names(r) <- .row_labels(object)
  r
}

#' @export
coef.fastglmm <- function(object, ...) {
  stop("coef() is not implemented: lme4's coef() means fixed + random ",
       "effects per group, and returning fixed effects only would silently ",
       "differ from what an lme4 user expects from the same call. Combine ",
       "fixef() and ranef(), or use fixef() alone.", call. = FALSE)
}

#' Log-likelihood of a fastglmm fit
#'
#' On `stats::logLik`'s scale, which [AIC()][AIC.fastglmm] and `BIC()` read.
#' This is `glmm::Fit::loglik`, not `$deviance` - the latter is the optimizer
#' criterion. For an LMM it is lme4's REMLcrit (on an ML fit, lme4's ML
#' deviance) minus a data-independent constant. For a GLMM it differs from
#' `-2*logLik` by a data-only saturated constant on binomial/Poisson fits, and
#' equals `-2*logLik` exactly on Gamma and negative-binomial fits.
#'
#' On a REML fit (a Gaussian mixed model fitted with the default `REML`, or an
#' OLS fit made with `REML = TRUE`) the value is the **REML criterion**,
#' matching `lme4::logLik` on a REML fit (and `logLik(lm, REML = TRUE)` on
#' OLS), and the returned object carries `REML = TRUE`. It stays the REML value
#' because that is the quantity for comparing random-effect structures with the
#' same fixed effects. REML criteria are comparable only between models with
#' identical fixed effects: `AIC()`, `BIC()` and `anova(m0, m1)` refuse REML
#' fits with different fixed effects. To compare fixed effects, use
#' [compare()], which fits both models by ML, or fit both models with
#' `REML = FALSE`; an ML fit returns the ML log-likelihood, with `REML = FALSE`.
#'
#' A survey fit (`survey_weights`) returns its pseudo-log-likelihood, which
#' prints as `'pseudo log Lik.'`.
#'
#' @param object a [fastglmm] fit.
#' @param ... unused.
#' @return A `"logLik"` object with `df`, `nobs` and `REML` attributes (also of
#'   class `"fastglmm_pseudo_logLik"` on a survey fit). `NaN` wherever the fit
#'   failed, matching `$loglik`.
#' @export
logLik.fastglmm <- function(object, ...) {
  val <- object$loglik
  attr(val, "df") <- object$df
  attr(val, "nobs") <- object$nobs
  attr(val, "REML") <- object$reml
  # A survey fit's is a pseudo-log-likelihood, and prints as one.
  class(val) <- c(if (!is.null(object$survey)) "fastglmm_pseudo_logLik", "logLik")
  val
}

#' @export
print.fastglmm_pseudo_logLik <- function(x, digits = getOption("digits"), ...) {
  cat("'pseudo log Lik.' ", paste(format(c(x), digits = digits), collapse = ", "),
      " (df=", format(attr(x, "df")), ")\n", sep = "")
  invisible(x)
}

#' Deviance of a fastglmm fit
#'
#' As `lme4::deviance` (lme4 2.0-6), `lm` and `glm`. A Gaussian mixed model
#' fitted by ML gives `-2 * logLik`. A Gaussian mixed model fitted by REML
#' gives the REML criterion (`-2 * logLik` of its REML log-likelihood), with a
#' warning that it is not the deviance. Every
#' other fit gives the sum of squared deviance residuals: on OLS the weighted
#' residual sum of squares (as `deviance.lm`, whatever `REML` the fit was made
#' with), on a GLM or GLMM the sum over rows of `w * d(y, mu)`, `d` the
#' family's unit deviance at the conditional mean ([fitted()][fitted.fastglmm],
#' which includes the random effects). The weights are read at the fit's
#' `weight_power`. On a GLM, a GLMM and OLS this is not `glance()$deviance`, which
#' is `-2 * logLik`, and never `$deviance`, the optimizer criterion.
#'
#' On a survey fit (`survey_weights`) the value is `NA`, as for [AIC()][AIC.fastglmm]:
#' the fit maximizes a pseudo-likelihood, which has no deviance.
#'
#' @param object a [fastglmm] fit.
#' @param REML `NULL` (the default), `TRUE` or `FALSE`; read only on a
#'   Gaussian mixed model fitted by REML, where `TRUE` and `FALSE` are refused:
#'   lme4 returns the ML deviance at the REML estimates for either, and that is
#'   not computed. `-2 * logLik(fit)` gives the REML criterion without the
#'   warning.
#' @param ... unused.
#' @return One number; `NaN` on a GLM, GLMM or OLS fit that did not converge,
#'   which has no fitted values.
#' @export
deviance.fastglmm <- function(object, REML = NULL, ...) {
  if (!(is.null(REML) || (is.logical(REML) && length(REML) == 1L && !is.na(REML)))) {
    stop(sprintf("REML must be NULL, TRUE or FALSE, got %s", .arg_repr(REML)), call. = FALSE)
  }
  if (!is.null(object$survey)) return(NA_real_)
  if (identical(object$family_name, "gaussian") && length(object$re_group_names) > 0L) {
    if (isTRUE(object$reml) && !is.null(REML)) {
      stop("deviance(REML = ", REML, ") is not available on a REML fit: the ML deviance at ",
           "the REML estimates is not computed. Refit with REML = FALSE, or use ",
           "-2 * logLik(fit) for the REML criterion", call. = FALSE)
    }
    if (isTRUE(object$reml) && is.null(REML)) {
      warning(warningCondition(paste0(
        "deviance() of a REML fit returns the REML criterion, not the deviance. ",
        "Use -2 * logLik(fit) to get it without this warning, or refit ",
        "with REML = FALSE for the deviance"),
        class = c("fastglmm_deviance_reml_criterion", "fastglmm_diagnostic"), call = NULL))
    }
    return(-2 * as.numeric(object$loglik))
  }
  mu <- as.double(object$fitted)
  if (anyNA(mu)) return(NaN)
  .glmm_call("deviance_residual_sum", list(
    family = object$family_name, y = as.double(object$y), fitted = mu,
    weights = .optional(object$weights), dispersion = as.double(object$dispersion),
    weight_power = as.double(object$weight_power %||% 1)))
}

#' AIC and BIC of fastglmm fits
#'
#' On one fit, the value, as [stats::AIC()] and [stats::BIC()] compute it from
#' [logLik()][logLik.fastglmm]: `-2 * logLik + k * df`, with `k = 2` for AIC
#' and `log(nobs)` for BIC. On a REML fit (a Gaussian mixed model fitted by
#' REML, or an OLS fit made with `REML = TRUE`) the value is built on the REML
#' log-likelihood, as lme4's `AIC()` on a REML fit.
#'
#' On a survey fit (`survey_weights`) the value is `NA`, in the table too: a
#' pseudo-likelihood has no information criterion.
#'
#' On several fits, the `stats` table (`df` and `AIC` or `BIC`), except for the
#' two comparisons that are always wrong, which stop with an error:
#'
#' * a REML fit beside an ML fit: the two log-likelihoods are on different
#'   scales. The error names which fit is which and points to [compare()],
#'   which fits both models the same way. This holds for the fits of
#'   other packages in the call too: an lme4 fit is REML when
#'   `lme4::isREML()` says so, an `lm` or `glm` fit is ML, and any other fit
#'   whose `logLik()` carries a `REML` attribute is read from it.
#' * REML fits with different fixed effects: the REML log-likelihood depends on
#'   the fixed-effects design. The error points to [compare()], which fits
#'   both models by ML, or says to refit both with `REML = FALSE`.
#'
#' The fixed effects are compared as the sets of fixed terms of the stored
#' formulas: term order and the spelling of an interaction do not matter, and
#' `y ~ x` and `y ~ 0 + x` differ. With more than two fits both rules apply to
#' every pair, the fixed-effects rule to every pair of fastglmm REML fits. ML
#' fits compare as in `stats`, whatever their fixed parts.
#'
#' Four uses are not checked: an AIC built from `logLik()` by hand or by a
#' package that does not call `AIC()` (`logLik()` returns the REML value with a
#' `REML = TRUE` attribute); a call whose first argument is not a fastglmm
#' fit, such as `AIC(m_lm, m_reml)`, which `stats` dispatches to its default
#' method; the fixed effects of another package's REML fit, such as
#' `AIC(m_reml, m_lmer)` with different fixed effects (its formula is not
#' compared); and the estimator of another package's fit that is neither an
#' lme4, `lm` nor `glm` fit and whose `logLik()` carries no `REML` attribute,
#' such as an nlme `lme` fit.
#'
#' @param object a [fastglmm] fit.
#' @param ... further fitted models.
#' @param k the penalty per parameter (AIC only), as in [stats::AIC()].
#' @return A number for one fit; for several, a `data.frame` with columns `df`
#'   and `AIC` (or `BIC`), one row per fit.
#' @export
AIC.fastglmm <- function(object, ..., k = 2) {
  .check_ic_fits(list(object, ...), as.list(substitute(list(object, ...)))[-1L], "AIC")
  value <- NextMethod()
  .survey_ic_na(list(object, ...), value, "AIC")
}

#' @rdname AIC.fastglmm
#' @export
BIC.fastglmm <- function(object, ...) {
  .check_ic_fits(list(object, ...), as.list(substitute(list(object, ...)))[-1L], "BIC")
  value <- NextMethod()
  .survey_ic_na(list(object, ...), value, "BIC")
}

# `value`, AIC() or BIC() of `fits`, with NA for each survey fit: a
# pseudo-likelihood has no information criterion.
.survey_ic_na <- function(fits, value, what) {
  survey <- vapply(fits, function(f) is.list(f) && !is.null(f$survey), NA)
  if (is.data.frame(value)) {
    value[[what]][survey] <- NA_real_
  } else if (survey[1L]) {
    value <- NA_real_
  }
  value
}

# Stops on the two comparisons AIC()/BIC() refuse. `exprs` are the call's
# unevaluated argument expressions; only an error deparses them, so a
# do.call() with fits passed by value never deparses a whole fit. The stored
# formula is one string (fastglmm()'s f_str), as the Rust check needs.
.check_ic_fits <- function(fits, exprs, what) {
  if (length(fits) < 2L) return(invisible())
  label <- function(i) {
    e <- exprs[[i]]
    if (is.symbol(e) || is.call(e)) {
      s <- deparse1(e)
      if (nchar(s) <= 60L) return(s)
    }
    paste("fit", i)
  }
  reml <- vapply(fits, .fit_is_reml, NA)
  if (any(reml, na.rm = TRUE) && !all(reml, na.rm = TRUE)) {
    stop(sprintf(paste("%s was fitted by REML and %s by ML; comparing their %s needs both",
                       "fitted the same way. Refit %s with REML = FALSE, or use",
                       "compare(data, f0, f1), which picks the estimator itself."),
                 label(which(reml)[1L]), label(which(!reml)[1L]), what,
                 label(which(reml)[1L])), call. = FALSE)
  }
  # The fixed parts are compared on fastglmm REML fits only: another
  # package's formula is not in the form the Rust check reads.
  ours <- which(vapply(fits, inherits, NA, what = "fastglmm") & reml %in% TRUE)
  # "Same fixed part" is an equivalence, so checking each fit against the
  # first checks every pair.
  for (i in ours[-1L]) {
    same <- .glmm_call("same_fixed_part", list(f0 = fits[[ours[1L]]]$formula,
                                               f1 = fits[[i]]$formula))
    if (!same) {
      stop(sprintf(paste0("%s and %s are REML fits with different fixed effects; the ",
                          "REML likelihood depends on the fixed effects, so comparing ",
                          "their %s needs ML fits. Refit both with REML = FALSE, or use ",
                          "compare(data, f0, f1), which fits both models by ML."),
                   label(ours[1L]), label(i), what), call. = FALSE)
    }
  }
  invisible()
}

# TRUE for a REML fit, FALSE for an ML fit, NA when the estimator cannot be
# read. lme4's logLik() carries no REML attribute, so a merMod is read with
# lme4's isREML(). lme4 is not a dependency and is never loaded from here:
# its isREML() is used only when lme4 is already loaded, as it must be for
# stats::AIC() to reach logLik() on a merMod at all. stats' logLik() of an
# lm or glm fit is the ML value.
.fit_is_reml <- function(x) {
  if (inherits(x, "fastglmm")) return(isTRUE(x$reml))
  if (inherits(x, "merMod")) {
    if (!isNamespaceLoaded("lme4")) return(NA)
    return(isTRUE(getExportedValue("lme4", "isREML")(x)))
  }
  if (inherits(x, "lm")) return(FALSE)
  r <- attr(stats::logLik(x), "REML")
  if (isTRUE(r)) TRUE else if (isFALSE(r)) FALSE else NA
}

# -- broom-shaped accessors. Registered on `generics::tidy`/`generics::glance`
# (re-exported the same way as fixef/ranef/VarCorr above, off nlme instead of
# generics): modelsummary, texreg, gt and kableExtra call `broom::tidy(fit)`,
# which IS generics::tidy re-exported, so a local generic would never be
# found. `generics` is the import, never `broom` (21 non-base recursive
# dependencies; nothing here calls a broom function). ---------------------

#' @importFrom generics tidy
#' @export
generics::tidy

#' @importFrom generics glance
#' @export
generics::glance

#' Tidy the fixed effects
#'
#' One row per fixed effect: `term`, `estimate`, `std.error`, `statistic`,
#' `df` (only where [summary()][summary.fastglmm] has a df column: the
#' Satterthwaite df of a Gaussian mixed model) and `p.value`. The statistic
#' and p-value are the summary's: t where it tests with t, Wald z on the
#' normal otherwise. Aliased coefficients are `NA` rows.
#'
#' @param x a [fastglmm] fit.
#' @param ... unused.
#' @return A `data.frame`.
#' @export
tidy.fastglmm <- function(x, ...) {
  s <- .summary_record(x)
  out <- data.frame(
    term = names(x$beta),
    estimate = unname(x$beta),
    std.error = unname(x$se),
    statistic = s$statistic,
    stringsAsFactors = FALSE
  )
  if (!is.null(s$coef_df)) out$df <- s$coef_df
  out$p.value <- s$p_value
  out
}

#' One-row model summary
#'
#' `nobs`, `logLik`, `AIC`, `BIC`, `deviance` (`-2 * logLik`, the value the
#' summary's criterion row prints - not `$deviance`, the optimizer criterion,
#' and on a GLMM, a GLM and OLS not [deviance()][deviance.fastglmm], which
#' follows lme4, `glm` and `lm`),
#' `df.residual` (`nobs - df`; `NA` when `df` is 0, where the parameters are
#' not counted: a fit that stopped before estimating anything, such as too few
#' rows or a degenerate design, and a GLMM that did not converge) and `REML`. AIC/BIC are returned on REML fits
#' too: computing a number somebody asked for is not printing one they did
#' not, and the `REML` column says what it is. A REML AIC is comparable only
#' across models with identical fixed effects. On a survey fit
#' (`survey_weights`) AIC and BIC are `NA`, as from [AIC()][AIC.fastglmm]: a
#' pseudo-likelihood has no AIC.
#'
#' @param x a [fastglmm] fit.
#' @param ... unused.
#' @return A one-row `data.frame`.
#' @export
glance.fastglmm <- function(x, ...) {
  ic <- .ml_criteria(x)
  if (!is.null(x$survey)) ic$AIC <- ic$BIC <- NA_real_
  data.frame(
    nobs = x$nobs,
    logLik = x$loglik,
    AIC = ic$AIC,
    BIC = ic$BIC,
    deviance = ic$deviance,
    df.residual = ic$df.residual,
    REML = x$reml
  )
}

# The fit's df_method; objects saved before `df_method` existed test with z.
.df_method <- function(object) object$df_method %||% "none"

# The footer of a fit with `satterthwaite = FALSE`; the Python port spells its
# argument `satterthwaite=False`.
.DF_NOT_COMPUTED <- "df not computed (satterthwaite = FALSE)"

# AIC / BIC / deviance (-2 logLik) / residual df, as glance() reports them,
# from the native criteria.
.ml_criteria <- function(object) {
  ic <- .glmm_call("criteria", list(loglik = as.double(object$loglik), df = object$df,
                                    nobs = object$nobs))
  # df.resid is NaN where df is not counted (a fit without estimates); NA here.
  list(AIC = ic$AIC, BIC = ic$BIC, deviance = ic$deviance,
       df.residual = if (is.nan(ic$df.resid)) NA_real_ else ic$df.resid)
}

#' @export
terms.fastglmm <- function(x, ...) {
  stop("terms() is not implemented: the formula machinery is Rust-side (one ",
       "parser shared with the Python port), and a ",
       "synthesized R terms object could disagree with how the model was ",
       "actually built. formula() returns the model formula as given.", call. = FALSE)
}
