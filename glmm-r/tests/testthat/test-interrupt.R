# Ctrl+C during a fit: an `interrupt` condition soon after the signal, and R
# goes on. A time limit during a fit: R's own error. The child runs in the
# foreground: a shell makes a background child ignore SIGINT.

test_that("SIGINT and a time limit stop a running fit with their own conditions", {
  skip_on_os("windows")
  script <- tempfile(fileext = ".R")
  on.exit(unlink(script))
  writeLines(c(
    sprintf(".libPaths(%s)", paste(deparse(.libPaths()), collapse = "")),
    "library(fastglmm)",
    "set.seed(5)",
    "n <- 20000",
    "g <- sample(600, n, TRUE); h <- sample(60, n, TRUE); x <- rnorm(n)",
    "b <- matrix(rnorm(1200, sd = 0.4), 600); c <- matrix(rnorm(120, sd = 0.3), 60)",
    "eta <- 0.4 + 0.2 * x + b[g, 1] + b[g, 2] * x + c[h, 1] + c[h, 2] * x",
    "d <- data.frame(y = rpois(n, exp(eta)), x, g = factor(g), h = factor(h))",
    # Without the parentheses R waits for the `sleep`.
    "system(sprintf('(sleep 0.5; kill -INT %d)', Sys.getpid()), wait = FALSE)",
    "start <- proc.time()[[3]]",
    "got <- tryCatch({",
    "  fastglmm(y ~ x + (1 + x | g) + (1 + x | h), d, family = poisson())",
    "  'finished'",
    "}, interrupt = function(e) 'interrupted')",
    "cat(got, proc.time()[[3]] - start < 1.5, '\\n')",
    "cat(is.finite(logLik(fastglmm(y ~ x, d[1:50, ], family = poisson()))), '\\n')",
    "got <- tryCatch({",
    "  setTimeLimit(elapsed = 0.5, transient = TRUE)",
    "  fastglmm(y ~ x + (1 + x | g) + (1 + x | h), d, family = poisson())",
    "  'finished'",
    "}, interrupt = function(e) 'interrupted', error = function(e) 'error')",
    "cat(got)"
  ), script)
  out <- system2(file.path(R.home("bin"), "Rscript"), script, stdout = TRUE)
  expect_equal(trimws(out), c("interrupted TRUE", "TRUE", "error"))
})
