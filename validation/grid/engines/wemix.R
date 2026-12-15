#!/usr/bin/env Rscript
# WeMix fits of the survey cells, for timing only: one JSONL record per cell
# whose `timing_oracles` name WeMix, appended to $GRID_OUT. summarize_timing.R
# reads these records for its survey table; compare.R never reads them, since
# WeMix is no grid oracle (runs.R's ORACLES). glmm's accuracy against WeMix is
# checked by the oracle tier, against the frozen fits that
# validation/tools/goldens_survey.R wrote.
#
# The fit is goldens_survey.R's call: WeMix::mix(formula, data, weights =
# <the cell's survey-weight columns, one per level>), with the family and nQuad =
# the cell's nagq off the Gaussian cells, which WeMix fits in closed form. A cell
# with `wemix_conditional` is fitted on those columns with cWeights = TRUE -- change
# together. `converged` is WeMix's own verdict, read the same way as there.

here <- normalizePath(dirname(sub("--file=", "",
  grep("--file=", commandArgs(FALSE), value = TRUE))))
source(file.path(here, "versions.R"))
source(file.path(here, "common.R"))

env <- grid_env()
# Thread limits BEFORE library(WeMix): a threaded BLAS reads them at load.
grid_threads()
suppressMessages({
  library(WeMix)
  library(jsonlite)
})

V <- grid_versions(env$grid_dir)
ENGINE_VERSION <- assert_pkg_version("WeMix", V[["WeMix"]])

# mix() keeps its convergence state internal: on a Gaussian cell bobyqa's ierr
# (0 = converged), otherwise its Newton loop's not_converged flag. Read in its
# frame as it returns, as goldens_survey.R does.
conv <- new.env()
invisible(suppressMessages(trace("mix", where = asNamespace("WeMix"), print = FALSE,
                                 exit = bquote({
  assign("ierr", if (exists("opt", inherits = FALSE)) opt$ierr else NULL, envir = .(conv))
  assign("not_converged", get0("not_converged", inherits = FALSE), envir = .(conv))
}))))

fit_cell <- function(env, cell) {
  rec <- grid_record(cell, "WeMix", ENGINE_VERSION)
  df <- grid_read_cell(env, cell)
  gaussian <- identical(cell[["family"]], "gaussian")
  conditional <- !is.null(cell[["wemix_conditional"]])
  args <- list(formula = as.formula(cell[["r_formula"]]), data = df,
               weights = unlist(cell[[if (conditional) "wemix_conditional" else "survey_weights"]]))
  if (conditional) args$cWeights <- TRUE
  if (!gaussian) {
    args$family <- switch(cell[["family"]], binomial = binomial(), poisson = poisson(),
                          stop("unsupported family for WeMix: ", cell[["family"]]))
    args$nQuad <- as.integer(cell[["nagq"]])
  }
  rm(list = ls(conv), envir = conv)
  # Reading the data stays outside the timed region, as in the other engines.
  timed <- grid_time(env, function() with_warnings(do.call(WeMix::mix, args)))
  if (!is.null(timed$wall_seconds)) rec$wall_seconds <- timed$wall_seconds
  rec$fits_per_sample <- timed$fits_per_sample
  m <- timed$value$value
  if (length(timed$value$warnings))
    rec$message <- paste(unique(timed$value$warnings), collapse = "; ")
  rec$converged <- if (gaussian) isTRUE(conv$ierr == 0) else isFALSE(conv$not_converged)
  rec$status <- if (rec$converged) "ok" else "engine-fail"
  rec$coef_names <- I(names(m$coef))
  rec$beta <- I(unname(m$coef))
  grid_set_loglik(rec, m$lnl)
}

con <- grid_open_out(env)
for (cell in grid_cells(env)) {
  if (!("WeMix" %in% unlist(cell[["timing_oracles"]]))) next
  rec <- tryCatch(fit_cell(env, cell),
                  error = function(e) grid_fail(
                    grid_record(cell, "WeMix", ENGINE_VERSION), conditionMessage(e)))
  grid_write(con, rec)
  cat(sprintf("WeMix  %-42s  %s\n", cell[["cell"]], rec$status))
}
