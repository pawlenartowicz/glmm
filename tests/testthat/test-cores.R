# `max_cores`: the values it takes, the limits on its default, what a fit
# reports, and a fit in a forked child. No fit here may use more than two
# cores, so every check of the default is a fit without quadrature.

cores_data <- benchmark_data(1, n_g = 200L)

# An adaptive-quadrature fit of `cores_data` with several blocks of clusters
# (a block closes at 64 rows), so it can use more than one core.
cores_agq <- function(...) {
  fastglmm(y ~ t + d + (1 | g), cores_data, family = binomial(), nAGQ = 5, ...)
}

cores_allowed <- function(...) fastglmm(y ~ t, cores_data, ...)$cores_allowed

# Every core this process may use: a number above them all is cut to them.
all_cores <- cores_allowed(max_cores = 1e6)

# Runs `code` with exactly these limits set, "" and NULL being not set.
with_limits <- function(code, mc.cores = NULL, thread_limit = "", check = "") {
  vars <- c("OMP_THREAD_LIMIT", "_R_CHECK_LIMIT_CORES_")
  env <- Sys.getenv(vars, unset = NA, names = TRUE)
  opt <- options(mc.cores = mc.cores)
  on.exit({
    options(opt)
    Sys.unsetenv(vars)
    set <- env[!is.na(env)]
    if (length(set)) do.call(Sys.setenv, as.list(set))
  })
  do.call(Sys.setenv, stats::setNames(list(thread_limit, check), vars))
  force(code)
}

test_that("max_cores is -1 or a whole number of at least 1", {
  expect_identical(cores_allowed(max_cores = 1), 1)
  expect_identical(cores_allowed(max_cores = 2L), min(2, all_cores))
  expect_identical(with_limits(cores_allowed(max_cores = -1L)), all_cores)

  says <- "max_cores must be -1 (every available core) or a whole number of at least 1, got "
  for (bad in list(0, -2, 1.5, NaN, Inf, NA, NA_integer_, "2", TRUE, c(1, 2), NULL)) {
    # A limit replaces only the default, never a bad value.
    expect_error(with_limits(cores_allowed(max_cores = bad), mc.cores = 1), says,
                 fixed = TRUE, info = deparse(bad))
  }
  expect_error(compare(cores_data, y ~ 1, y ~ t, max_cores = 0), says, fixed = TRUE)
})

test_that("the default keeps to the smallest limit that is set", {
  cases <- list(
    list(want = Inf),
    list(want = 1, mc.cores = 1),
    list(want = 1, mc.cores = "1"),
    list(want = 1, thread_limit = "1"),
    list(want = 1, thread_limit = " 1 ,4"),
    list(want = 2, check = "TRUE"),
    list(want = 2, check = "warn"),
    list(want = Inf, check = "false"),
    list(want = 2, mc.cores = 2, thread_limit = "3"),
    list(want = 2, mc.cores = 3, thread_limit = "2"),
    list(want = 1, mc.cores = 1, check = "TRUE"),
    list(want = 2, mc.cores = 1000, check = "TRUE"),
    # A bad value of another program's setting counts as not set.
    list(want = 1, mc.cores = 1, thread_limit = "abc"),
    list(want = 1, mc.cores = "abc", thread_limit = "1"))
  for (v in list(0, -1, 1.5, NA, Inf, TRUE, "", "abc", integer(), list(), mean)) {
    cases <- c(cases, list(list(want = Inf, mc.cores = v)))
  }
  for (v in c("0", "-1", "1.5", "NA", "abc", ",1", "\xff")) {
    cases <- c(cases, list(list(want = Inf, thread_limit = v)))
  }
  for (case in cases) {
    limits <- case[names(case) != "want"]
    got <- do.call(with_limits, c(list(quote(cores_allowed())), limits))
    expect_identical(got, min(case$want, all_cores), info = deparse(limits))
  }

  # An explicit number is the caller's own, so no limit lowers it.
  expect_identical(
    with_limits(cores_allowed(max_cores = 2), mc.cores = 1, thread_limit = "1", check = "TRUE"),
    min(2, all_cores))

  cmp <- with_limits(compare(cores_data, y ~ 1, y ~ t), mc.cores = 1)
  expect_identical(c(cmp$fit0$cores_allowed, cmp$fit1$cores_allowed), c(1, 1))
})

test_that("cores_used is above 1 only on an adaptive-quadrature fit", {
  expect_identical(cores_agq(max_cores = 2)$cores_used, min(2, all_cores))
  expect_identical(cores_agq(max_cores = 1)$cores_used, 1)
  laplace <- fastglmm(y ~ t + d + (1 | g), cores_data, family = binomial(), max_cores = 2)
  expect_identical(laplace$cores_used, 1)
})

test_that("a fit in a forked child gives the parent's fit", {
  skip_on_os("windows")
  numbers <- function() cores_agq(max_cores = 2)[c("deviance", "beta", "se", "cores_used")]
  parent <- numbers()
  job <- parallel::mcparallel(numbers())
  child <- parallel::mccollect(job, wait = FALSE, timeout = 120)
  # A child that hangs is stopped, so the test leaves no process behind.
  if (is.null(child)) tools::pskill(job$pid, tools::SIGKILL)
  suppressWarnings(parallel::mccollect(job))
  expect_identical(child[[1L]], parent)
})
