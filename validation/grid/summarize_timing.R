#!/usr/bin/env Rscript
# TIMING summary of the accuracy grid -- pure REPORTING. The pass/fail gate
# lives in compare.R; the accuracy views live in summarize_accuracy.R (shares
# runs.R's run-discovery vocabulary -- change together).
#
# Reads TIMED runs only (run_meta.json's `timed` is non-null). Prints
# provenance per engine FIRST, always -- seconds do not transfer across
# machines (only ratios do, and only weakly), so this block exists to stop
# two boxes' rows from being silently read as one comparison. If the runs it
# found span more than one machine, it prints their provenance and REFUSES
# the seconds table rather than guess which one to keep.
#
# Then: median seconds per fit (the grid's timing protocol already reduces
# each cell to one number -- N samples, first discarded, median of the rest --
# so there is no further reduction to do here), and glmm's speedup factor
# against every oracle that has a timed run. An unlocked-clock run is never
# dropped -- its numbers are still shown, with a loud warning naming it, both
# in the provenance block and right above the table.
#
# The survey cells (manifest `timing_oracles`) leave that table for a second
# one, glmm against WeMix, the only engine besides glmm that times them
# (run.sh's wemix engine). The provenance block and the one-machine check cover
# the WeMix runs too.
#
# --pipeline: the same report over the --pipeline runs of glmm_r, lmertest and
# glmmtmb, which time fit + t tests + F tests (run.sh). The default report skips
# every pipeline run, so the two tables never mix.
#
# NEVER FAILS THE BUILD: the whole body runs inside one tryCatch that always
# ends in quit(status = 0).

suppressMessages(library(jsonlite))

opt_glmm_run <- NULL
opt_pipeline <- FALSE
parse_args <- function() {
  for (a in commandArgs(TRUE)) {
    if (startsWith(a, "--glmm-run=")) opt_glmm_run <<- sub("^--glmm-run=", "", a)
    else if (a == "--pipeline") opt_pipeline <<- TRUE
    else stop(sprintf("unknown argument `%s`. Usage: summarize_timing.R [--glmm-run=DIR] [--pipeline]", a),
              call. = FALSE)
  }
}

safe <- function(expr, what) tryCatch(expr, error = function(e) {
  cat(sprintf("  (%s unavailable: %s)\n", what, conditionMessage(e))); NULL })

# runs.R answers "the newest UNTIMED subset:full run" (the accuracy
# reference) and deliberately excludes timed ones. Timing needs the
# opposite question -- the TIMED runs of one engine directory -- which
# is not a rewrite of newest_oracle_run/newest_glmm_run, just a different one
# built the same way (full+scratch search, newest date first) and reusing
# their `read_run`.
#
# Every timed run of the engine is merged cell by cell, newest run first, so a
# timed run of a few named cells adds its rows to the last fast-subset run
# instead of hiding it. `metas` keeps the run_meta of every run that
# contributed a cell, including the runs a kept last-timed/ run lists under
# `carried` (promote.sh): provenance, the unlocked warning and the one-machine
# check below read all of them.
#
# `pipeline` picks which timed runs count: a --pipeline run (fit + tests) or a
# fit-only one. Both kinds sit under runs/<engine>/ (last-pipeline/ beside
# last-timed/), so without this test one table would mix the two.
merged_timed_runs <- function(grid_dir, dir_name, pipeline = FALSE) {
  root <- file.path(grid_dir, "runs", dir_name)
  dirs <- c(list.dirs(root, recursive = FALSE),
            list.dirs(file.path(root, "scratch"), recursive = FALSE))
  dirs <- Filter(function(d) file.exists(file.path(d, "run_meta.json")) &&
                             file.exists(file.path(d, "results.jsonl")), dirs)
  ok <- list()
  for (d in dirs) {
    m <- jsonlite::fromJSON(file.path(d, "run_meta.json"), simplifyVector = TRUE)
    if (is.null(m$timed) || is.na(m$timed)) next
    if (isTRUE(m$pipeline) != pipeline) next
    ok[[length(ok) + 1L]] <- list(dir = d, date = m$date)
  }
  if (!length(ok)) return(NULL)
  ok <- ok[order(run_time(vapply(ok, `[[`, "", "date")), decreasing = TRUE)]
  recs <- list()
  metas <- list()
  for (o in ok) {
    r <- read_run(o$dir)
    new <- setdiff(names(r$recs), names(recs))
    if (!length(new)) next
    recs[new] <- r$recs[new]
    metas[[length(metas) + 1L]] <- r$meta
    # simplifyDataFrame = FALSE: the default would turn the array of objects
    # into a data frame, and each carried run_meta is needed as its own list.
    carried <- jsonlite::fromJSON(file.path(o$dir, "run_meta.json"),
                                  simplifyDataFrame = FALSE)$carried
    metas <- c(metas, carried)
  }
  list(meta = metas[[1]], metas = metas, recs = recs)
}

LABEL <- c(glmm = "glmm", lme4 = "lme4", glmmTMB = "glmmTMB",
           GLMMadaptive = "MA", MixedModels = "mmjl",
           glmm_r = "glmm", lmertest = "lmerTest", WeMix = "WeMix")

fmt_t <- function(x) if (is.null(x) || is.na(x)) "-" else sprintf("%.6f", x)
fmt_x <- function(other, mine) if (is.na(other) || is.na(mine) || mine == 0) "-" else sprintf("%.1fx", other / mine)

# A timed run is UNLOCKED when run.sh's own no_turbo probe (recorded verbatim
# in run_meta.json) read anything but 1, or the run was explicitly launched
# with --timed-unlocked (timed_unlocked: true). Either way its seconds are
# powersave noise, not measurements, and every place that shows them says so.
is_unlocked <- function(m) isTRUE(m$timed_unlocked) || !identical(as.character(m$no_turbo), "1")

main <- function() {
  # `ref` is both the run key and the runs/ directory of the engine every
  # speedup is taken against; `others` maps each other run key to its runs/
  # directory. The pipeline table's reference is the R port, glmm_r, which
  # starts from a typed data frame exactly as lmerTest and glmmTMB do.
  if (opt_pipeline) {
    ref <- "glmm_r"
    others <- c(lmertest = "lmertest", glmmTMB = "glmmtmb")
  } else {
    ref <- "glmm"
    # One column per ORACLE that actually has a timed run -- whichever of the
    # four are present -- never a fixed engine list and never a port
    # (glmm_python/glmm_r) column: a port's time is the same kernel plus FFI
    # tax, not a speed comparison this table is answering. WeMix times only the
    # survey cells (manifest `timing_oracles`), which get a table of their own.
    others <- c(setNames(ENGINE_DIR[ORACLES], ORACLES), WeMix = "wemix")
  }
  glmm_run <- safe(if (!is.null(opt_glmm_run)) {
                     r <- read_run(opt_glmm_run); r$metas <- list(r$meta); r
                   } else merged_timed_runs(GRID, ref, opt_pipeline), LABEL[[ref]])
  oracle_runs <- setNames(lapply(names(others), function(o)
    safe(merged_timed_runs(GRID, others[[o]], opt_pipeline), o)), names(others))
  runs <- c(setNames(list(glmm_run), ref), oracle_runs)
  # "Timed run" means run_meta.json$timed is set -- a run object that slipped
  # through with timed == NULL (e.g. a bad --glmm-run= override) is dropped
  # here rather than trusted.
  runs <- Filter(function(r) !is.null(r) && !is.null(r$meta$timed) && !is.na(r$meta$timed), runs)

  cat("== timing provenance ==\n")
  if (!length(runs)) {
    cat("  no timed run present\n")
    return(invisible(NULL))
  }
  for (e in names(runs)) for (m in runs[[e]]$metas) {
    cat(sprintf("  %-6s %-30s no_turbo=%-2s pin=%-8s load=%-16s %s  %s  timed=%s  %s\n",
                LABEL[[e]], m$machine, m$no_turbo, m$pin_cores, m$loadavg_start,
                sub("^([0-9a-f]{8})[0-9a-f]*", "\\1", m$glmm_git_rev), m$date, m$timed,
                m$label))
    if (is_unlocked(m)) {
      cat(sprintf("  WARNING: clock NOT locked on %s (no_turbo=%s) -- its numbers below are noise, not measurements\n",
                  LABEL[[e]], m$no_turbo))
    }
  }
  cat("\n")

  machines <- unique(unlist(lapply(runs, function(r)
    vapply(r$metas, function(m) m$machine, ""))))
  if (length(machines) > 1) {
    cat(sprintf("REFUSING the seconds table: %d different machines in this set of runs (%s).\n",
                length(machines), paste(machines, collapse = " | ")))
    cat("Seconds do not transfer across machines (only ratios do, and only weakly).\n")
    return(invisible(NULL))
  }

  if (!(ref %in% names(runs))) {
    cat(sprintf("no %s timed run -- nothing to report a speedup against\n", LABEL[[ref]]))
    return(invisible(NULL))
  }

  if (!opt_pipeline)
    cat("NOTE: glmm's wall_seconds times the fit only (model-matrix lowering and the\n",
        "Satterthwaite pass excluded);\n",
        "the R/Julia engines time the whole fit call, lowering included.\n", sep = "")

  cells_all <- grid_cells_by_id(file.path(GRID, "manifest.json"))
  # Only the manifest's current fast cells: an older merged run can still hold
  # a cell that has since left the fast set.
  fast_ids <- names(Filter(function(cl) "fast" %in% cl$tags, cells_all))
  cids <- intersect(fast_ids, names(runs[[ref]]$recs))
  survey_ids <- names(Filter(function(cl) length(cl$timing_oracles) > 0, cells_all))
  if (!length(cids)) {
    cat(sprintf("\nno cell in the %s timed run is a known manifest cell\n", LABEL[[ref]]))
    return(invisible(NULL))
  }

  # One table over `cids`, one column per engine in `timing_engines` (ref
  # first, then `runs`'s own key order) and one speedup column per other
  # engine. Every engine with a timed run gets a column -- unlocked ones
  # included, per the warning printed above the table.
  print_table <- function(title, cids, timing_engines) {
    speedup_vs <- setdiff(timing_engines, ref)
    unlocked_here <- Filter(function(e) any(vapply(runs[[e]]$metas, is_unlocked, TRUE)),
                            timing_engines)
    if (length(unlocked_here)) {
      for (e in unlocked_here)
        cat(sprintf("WARNING: %s's seconds below are UNLOCKED-CLOCK numbers -- treat as noise, not measurements.\n",
                    LABEL[[e]]))
    }

    cat(title)
    # A speedup column is as wide as its header: vs_lmerTest is 11 characters.
    vs_width <- setNames(pmax(10L, nchar(paste0("vs_", LABEL[speedup_vs]))), speedup_vs)
    header <- sprintf("%-34s %-17s", "cell", "family")
    for (e in timing_engines) header <- paste0(header, sprintf(" %9s", LABEL[[e]]))
    for (e in speedup_vs) header <- paste0(header, sprintf(" %*s", vs_width[[e]], paste0("vs_", LABEL[[e]])))
    cat(header, "\n")

    # fits_per_sample is always 1 in the grid; dividing by it keeps
    # this column honestly "seconds per fit" even if that ever changes.
    secs_of <- function(cid) setNames(vapply(timing_engines, function(e) {
      r <- runs[[e]]$recs[[cid]]
      if (is.null(r) || is.null(r$wall_seconds)) NA_real_ else r$wall_seconds / r$fits_per_sample
    }, 0), timing_engines)
    print_row <- function(cid, label) {
      secs <- secs_of(cid)
      row <- sprintf("%-34s %-17s", label, cells_all[[cid]]$family)
      for (e in timing_engines) row <- paste0(row, sprintf(" %9s", fmt_t(secs[[e]])))
      for (e in speedup_vs) row <- paste0(row, sprintf(" %*s", vs_width[[e]], fmt_x(secs[[e]], secs[[ref]])))
      cat(row, "\n")
    }

    # Row order: empirical cells, then simulated ones (generated cells and
    # committed fixtures), each block fastest-first by glmm's own seconds. An AGQ
    # copy `<parent>_agq<K>` is printed right under its Laplace parent as
    # "above_agq" rather than repeating the id; one whose parent is not in the run
    # is sorted as a row of its own. The empirical test mirrors gen_manifest.R's
    # EMPIRICAL_IDS -- change together.
    parent_of <- function(cid) sub("_agq[0-9]+$", "", cid)
    copies <- cids[parent_of(cids) != cids & parent_of(cids) %in% cids]
    heads <- setdiff(cids, copies)
    empirical <- vapply(heads, function(cid)
      startsWith(cells_all[[cid]]$data, "../data/empirical/"), TRUE)
    glmm_secs <- vapply(heads, function(cid) secs_of(cid)[[ref]], 0)
    heads <- heads[order(!empirical, glmm_secs)]

    block <- ""
    for (cid in heads) {
      b <- if (empirical[[cid]]) "empirical" else "simulated"
      if (b != block) { cat(sprintf("-- %s --\n", b)); block <- b }
      print_row(cid, cid)
      for (cp in copies[parent_of(copies) == cid]) print_row(cp, "    above_agq")
    }
  }

  print_table(if (opt_pipeline) "\n== median seconds per pipeline (fast Gaussian mixed cells) ==\n"
              else "\n== median seconds per fit (fast subset) ==\n",
              setdiff(cids, survey_ids), setdiff(names(runs), "WeMix"))
  # The survey cells against WeMix, the one engine that times them besides glmm.
  if (!opt_pipeline && "WeMix" %in% names(runs) && length(intersect(cids, survey_ids)))
    print_table("\n== median seconds per fit (survey cells, vs WeMix) ==\n",
                intersect(cids, survey_ids), c(ref, "WeMix"))

  # The timed steps per engine, mirroring the timed closures in
  # engines/glmm_r.R, lmertest.R and glmmtmb.R -- change together.
  if (opt_pipeline)
    cat("\nTimed per sample, each engine starting from a typed data frame:\n",
        "  glmm      fastglmm() with its defaults, summary(), anova()  (Type III F, Satterthwaite DenDF)\n",
        "  lmerTest  lmerTest::lmer(), summary(), anova()              (Type III F, Satterthwaite DenDF)\n",
        "  glmmTMB   glmmTMB(), summary(), dof_satt()                  (per-coefficient Satterthwaite df)\n",
        "glmmTMB runs no F tests: it has no per-term F test with Satterthwaite df.\n", sep = "")
}

# GRID is this script's own directory, resolved from `--file=` exactly as
# compare.R resolves it, so a throwaway grid tree that symlinks the scripts
# and holds its own runs/ is reported on as itself. The whole body runs
# inside one tryCatch so a missing runs.R, a bad flag or any unexpected error
# still exits 0 -- a report script must never fail a build.
tryCatch({
  GRID <- normalizePath(dirname(sub(
    "--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))))
  source(file.path(GRID, "runs.R"))
  parse_args()
  main()
}, error = function(e) {
  cat("ERROR (report continues, exit stays 0): ", conditionMessage(e), "\n", sep = "")
})
quit(status = 0)
