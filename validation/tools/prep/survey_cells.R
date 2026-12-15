#!/usr/bin/env Rscript
# Data of the survey tier (the `tier: "survey"` rows of validation/manifest.json)
# -> ../../data/simulated/<cell>.csv. Run ONCE; the CSVs are committed and are
# the input both WeMix (tools/goldens_survey.R) and glmm read. The CSV, not the
# seed, is the artifact. A bare run rewrites all eighteen CSVs; one cell:
#   Rscript validation/tools/prep/survey_cells.R svy_gau_int
# (several names may follow).
#
# Six two-stage samples, columns y, x, g, w1, w2 (w1 the unconditional row
# weight, w2 the group weight, constant within g). Seeds:
#   svy_gau_int 20261121, svy_gau_slope 20261122, svy_bin_int 20261123,
#   svy_bin_slope 20261124, svy_poi_int 20261125, svy_poi_slope 20261126.
# Population: 400 groups of 20 to 80 rows, x ~ N(0, 1), eta = 0.5 + 0.8 x +
# u0 [+ u1 x], u0 SD 0.7; on the slope cells u1 SD 0.4 with corr(u0, u1) 0.3.
# y is eta + N(0, 1), Bernoulli(plogis(eta)) or Poisson(exp(eta)).
# Stage 1 draws 100 groups by systematic PPS with inclusion probability
# pi_j = 100 exp(0.5 u0j) / sum(exp(0.5 u0)), so w2 = 1 / pi_j exactly.
# Stage 2 keeps each row of a drawn group independently with probability 0.3
# when its y is above its group's median, 0.6 otherwise: w1 = w2 / pi_i|j.
#
# Two sleepstudy cells copy data/empirical/sleepstudy.csv and add W1 = 2 for
# subjects 308, 309, 310 (else 1), and W2 = 1 (svy_ss_int) or W2 = 2 for
# subjects 330 to 337 (svy_ss_slope).
#
# Seven three-stage samples, columns y, x, class, school, w1, w2, w3 (unconditional:
# rows, classes, schools) and the conditional c1 = w1/w2, c2 = w2/w3, c3 = w3.
# Seeds: svy3_gau_int 20261201, svy3_gau_slope3 20261202, svy3_gau_slope2
# 20261203, svy3_bin_agq 20261204, svy3_poi_agq 20261205, svy3_poi_lap 20261206,
# svy3_bin_int 20261209 (the grid's ports-only cell, not an oracle-tier row).
# Two four-stage samples add district and w4 (no conditional columns). Seeds:
# svy4_gau_int 20261207, svy4_gau_slope 20261208.
# Population: eta = 0.5 + 0.8 x + the intercepts of every level [+ u1 x at one
# level], intercept SD 0.5 (class), 0.6 (school), 0.4 (district); on a slope
# cell the slope SD is 0.3 with corr(u0, u1) 0.3, at the level the name says
# (slope3: school, slope2 and svy4_gau_slope: class). y as in the two-stage cells.
# Top stage: 60 of 300 schools (three stages) or 20 of 60 districts (four) by
# systematic PPS on exp(0.5 u0). Middle stages, within each drawn unit: 3 of
# 5 to 8 schools, then 2 of 3 to 6 classes, by systematic PPS on size
# 1 + 0.5 [u0 > 0]. Each stage's weight is its parent's over its inclusion
# probability. Last stage: 15 to 35 students per class, kept as in the two-stage
# cells. Unit labels are integers unique in the whole cell.
#
# svy3_ss is WeMix 4.0.3's three-level sleepstudy test (tests/testthat/
# test-1-main.R, "three_level"): Group = 2 for subjects 349, 335, 330, 352, 337,
# 369 (else 1), W1 as above, W2 = 1, W3 = 2 on Group 2 (else 1).
#
# Every sampled group must keep at least 2 rows, and every unit above it at
# least 2 children. The checks at the end run before anything is written and
# stop the script if a cell breaks them; the sample is never redrawn.

suppressMessages(library(MASS))  # mvrnorm

suite_dir <- normalizePath(file.path(dirname(sub(
  "--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "..", ".."))
out_dir <- file.path(suite_dir, "data", "simulated")

two_stage <- function(seed, family, slope) {
  set.seed(seed)
  n_g <- 400L
  size <- sample(20:80, n_g, replace = TRUE)
  g <- rep(seq_len(n_g), size)
  n <- length(g)
  x <- rnorm(n)
  sd_re <- c(0.7, 0.4)
  u <- if (slope) mvrnorm(n_g, c(0, 0), diag(sd_re) %*% matrix(c(1, 0.3, 0.3, 1), 2) %*% diag(sd_re))
       else cbind(rnorm(n_g, sd = 0.7), 0)
  eta <- 0.5 + 0.8 * x + u[g, 1] + u[g, 2] * x
  y <- switch(family,
    gaussian = eta + rnorm(n),
    binomial = rbinom(n, 1, plogis(eta)),
    poisson  = rpois(n, exp(eta)))

  pi_g <- 100 * exp(0.5 * u[, 1]) / sum(exp(0.5 * u[, 1]))
  # Systematic PPS needs every pi_j below 1, so no group can be drawn twice.
  stopifnot("a stage-1 inclusion probability reaches 1" = all(pi_g < 1))
  drawn <- findInterval(runif(1) + 0:99, c(0, cumsum(pi_g)))

  p_row <- ifelse(y > ave(y, g, FUN = median), 0.3, 0.6)
  keep <- g %in% drawn & runif(n) < p_row
  w2 <- 1 / pi_g[g]
  data.frame(y = y, x = x, g = g, w1 = w2 / p_row, w2 = w2)[keep, ]
}

# Systematic PPS: m distinct draws with probability m size / sum(size).
pps <- function(size, m) {
  pi <- m * size / sum(size)
  stopifnot("an inclusion probability reaches 1" = all(pi < 1))
  list(drawn = findInterval(runif(1) + 0:(m - 1), c(0, cumsum(pi))), pi = pi)
}

# Three stages (schools, classes, students) or four (districts first).
multi_stage <- function(seed, family, depth, slope_level = 0L) {
  set.seed(seed)
  sd0 <- c(NA, 0.5, 0.6, 0.4)
  re <- function(n, level)
    if (level == slope_level) mvrnorm(n, c(0, 0), diag(c(sd0[level], 0.3)) %*%
                                        matrix(c(1, 0.3, 0.3, 1), 2) %*% diag(c(sd0[level], 0.3)))
    else cbind(rnorm(n, sd = sd0[level]), 0)
  unit <- c("class", "school", "district")
  n_top <- if (depth == 4) 60L else 300L
  u <- re(n_top, depth)
  top <- pps(exp(0.5 * u[, 1]), if (depth == 4) 20L else 60L)
  cur <- data.frame(w = 1 / top$pi[top$drawn], e0 = u[top$drawn, 1], e1 = u[top$drawn, 2])
  cur[[unit[depth - 1]]] <- seq_along(top$drawn)
  cur[[paste0("w", depth)]] <- cur$w
  for (level in (depth - 1):2) {
    k <- sample(if (level == 2) 3:6 else 5:8, nrow(cur), replace = TRUE)
    m <- if (level == 2) 2L else 3L
    cur <- do.call(rbind, lapply(seq_len(nrow(cur)), function(p) {
      v <- re(k[p], level)
      s <- pps(1 + 0.5 * (v[, 1] > 0), m)
      child <- cur[rep(p, m), ]
      child$w <- child$w / s$pi[s$drawn]
      child$e0 <- child$e0 + v[s$drawn, 1]
      child$e1 <- child$e1 + v[s$drawn, 2]
      child
    }))
    cur[[unit[level - 1]]] <- seq_len(nrow(cur))
    cur[[paste0("w", level)]] <- cur$w
  }
  d <- cur[rep(seq_len(nrow(cur)), sample(15:35, nrow(cur), replace = TRUE)), ]
  d$x <- rnorm(nrow(d))
  eta <- 0.5 + 0.8 * d$x + d$e0 + d$e1 * d$x
  d$y <- switch(family,
    gaussian = eta + rnorm(nrow(d)),
    binomial = rbinom(nrow(d), 1, plogis(eta)),
    poisson  = rpois(nrow(d), exp(eta)))
  p_row <- ifelse(d$y > ave(d$y, d$class, FUN = median), 0.3, 0.6)
  d$w1 <- d$w2 / p_row
  out <- d[runif(nrow(d)) < p_row, c("y", "x", unit[seq_len(depth - 1)], paste0("w", seq_len(depth)))]
  if (depth == 3) {
    out$c1 <- out$w1 / out$w2
    out$c2 <- out$w2 / out$w3
    out$c3 <- out$w3
  }
  out
}

sleepstudy_cell <- function(w2_subjects) {
  ss <- read.csv(file.path(suite_dir, "data", "empirical", "sleepstudy.csv"),
                 colClasses = c(Subject = "character"))
  ss$W1 <- ifelse(ss$Subject %in% c("308", "309", "310"), 2, 1)
  ss$W2 <- ifelse(as.integer(ss$Subject) %in% w2_subjects, 2, 1)
  ss
}

cells <- list(
  svy_ss_int    = function() sleepstudy_cell(integer(0)),
  svy_ss_slope  = function() sleepstudy_cell(330:337),
  svy_gau_int   = function() two_stage(20261121, "gaussian", FALSE),
  svy_gau_slope = function() two_stage(20261122, "gaussian", TRUE),
  svy_bin_int   = function() two_stage(20261123, "binomial", FALSE),
  svy_bin_slope = function() two_stage(20261124, "binomial", TRUE),
  svy_poi_int   = function() two_stage(20261125, "poisson", FALSE),
  svy_poi_slope = function() two_stage(20261126, "poisson", TRUE),
  svy3_gau_int    = function() multi_stage(20261201, "gaussian", 3),
  svy3_gau_slope3 = function() multi_stage(20261202, "gaussian", 3, 3L),
  svy3_gau_slope2 = function() multi_stage(20261203, "gaussian", 3, 2L),
  svy3_bin_agq    = function() multi_stage(20261204, "binomial", 3),
  svy3_poi_agq    = function() multi_stage(20261205, "poisson", 3),
  svy3_poi_lap    = function() multi_stage(20261206, "poisson", 3),
  svy3_bin_int    = function() multi_stage(20261209, "binomial", 3),
  svy3_ss = function() {
    ss <- sleepstudy_cell(integer(0))
    ss$Group <- ifelse(ss$Subject %in% c("349", "335", "330", "352", "337", "369"), 2, 1)
    ss$W3 <- ifelse(ss$Group == 2, 2, 1)
    ss
  },
  svy4_gau_int   = function() multi_stage(20261207, "gaussian", 4),
  svy4_gau_slope = function() multi_stage(20261208, "gaussian", 4, 2L))

only <- commandArgs(trailingOnly = TRUE)
unknown <- setdiff(only, names(cells))
if (length(unknown)) stop("not a survey cell: ", paste(unknown, collapse = ", "))
if (length(only)) cells <- cells[only]
built <- lapply(cells, function(make) make())

# Cells above two levels: units lowest level first, weights w1 (rows) first.
for (name in grep("^svy[34]_", names(built), value = TRUE)) {
  d <- built[[name]]
  ss <- name == "svy3_ss"
  units <- if (ss) list(d$Subject, d$Group) else d[intersect(c("class", "school", "district"), names(d))]
  w <- if (ss) list(d$W1, d$W2, d$W3) else d[paste0("w", seq_len(length(units) + 1))]
  ok <- c("every weight positive" = all(unlist(w) > 0),
          "at least 2 rows per class" = all(table(units[[1]]) >= 2))
  for (l in seq_along(units)) {
    ok[sprintf("w%d constant within each level-%d unit", l + 1, l + 1)] <-
      all(tapply(w[[l + 1]], units[[l]], function(v) all(v == v[1])))
    if (l > 1) {
      ok[sprintf("level %d nests in level %d", l, l + 1)] <-
        all(tapply(units[[l]], units[[l - 1]], function(v) all(v == v[1])))
      ok[sprintf("at least 2 children per level-%d unit", l + 1)] <-
        all(tapply(units[[l - 1]], units[[l]], function(v) length(unique(v))) >= 2)
    }
    if (!ss) ok[sprintf("w%d >= w%d on every row", l, l + 1)] <- all(w[[l]] >= w[[l + 1]])
  }
  if (!is.null(d$c1))
    ok["c1 c2 c3 = w1/w2, w2/w3, w3"] <- all(d$c1 == d$w1 / d$w2 & d$c2 == d$w2 / d$w3 & d$c3 == d$w3)
  cat(sprintf("%-15s %4d rows  units %s  w1 %.4g-%.4g  top w %.4g-%.4g  %s\n", name, nrow(d),
              paste(vapply(units, function(u) length(unique(u)), 1L), collapse = "/"),
              min(w[[1]]), max(w[[1]]), min(w[[length(w)]]), max(w[[length(w)]]),
              if (all(ok)) "ok" else "FAILED"))
  if (!all(ok)) stop(name, ": ", paste(names(ok)[!ok], collapse = "; "))
}

for (name in grep("^svy_", names(built), value = TRUE)) {
  d <- built[[name]]
  sim <- !startsWith(name, "svy_ss_")
  g <- if (sim) d$g else d$Subject
  w1 <- if (sim) d$w1 else d$W1
  w2 <- if (sim) d$w2 else d$W2
  rows <- table(g)
  ok <- c(
    "w2 constant within each group" = all(tapply(w2, g, function(v) all(v == v[1]))),
    "every weight positive" = all(w1 > 0 & w2 > 0),
    "w1 >= w2 on every row" = !sim || all(w1 >= w2),
    "100 groups" = !sim || length(rows) == 100L,
    "at least 2 rows per group" = all(rows >= 2))
  cat(sprintf("%-14s %4d rows  %3d groups  rows/group %d-%d  w1 %.4g-%.4g  w2 %.4g-%.4g  %s\n",
              name, nrow(d), length(rows), min(rows), max(rows), min(w1), max(w1),
              min(w2), max(w2), if (all(ok)) "ok" else "FAILED"))
  if (!all(ok)) stop(name, ": ", paste(names(ok)[!ok], collapse = "; "))
}

for (name in names(built))
  write.csv(built[[name]], file.path(out_dir, paste0(name, ".csv")), row.names = FALSE)
cat("wrote", length(built), "CSVs to", out_dir, "\n")
