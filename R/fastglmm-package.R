#' @details An error from the native code has the condition class
#'   `"fastglmm_error_<code>"`, `code` one of `invalid_argument` (a bad
#'   argument), `fit_error` (the data cannot be fitted), `compare_error` (two
#'   fits cannot be compared) and `internal` (a bug in fastglmm), so
#'   `tryCatch()` can select it without matching message text. Ctrl+C (or
#'   Escape in RStudio) stops a running fit; `tryCatch(interrupt = )` takes it.
#' @keywords internal
#' @import stats
"_PACKAGE"

# Run glmm-bind's function `name` on the named list `args` through the one
# native entry point, raising its error here as an R error of class
# "fastglmm_error_<code>". A call stopped by Ctrl+C or by a time limit raises
# the condition R stopped it with; an interrupt with no handler returns to the
# prompt without a message, as R's own does.
.glmm_call <- function(name, args) {
  r <- glmm_call(name, args)
  if (!is.null(r$condition)) {
    if (inherits(r$condition, "error")) stop(r$condition)
    signalCondition(r$condition)
    invokeRestart("abort")
  }
  if (!is.null(r$error)) {
    stop(errorCondition(r$error, class = paste0("fastglmm_error_", r$code), call = NULL))
  }
  r$value
}
