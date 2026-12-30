"""Shared helper for the worked-examples recipes: load a frozen golden JSON
from validation/goldens/ and print a pass/fail comparison against a fitted
value. Not part of the public glmm API — a doc-build convenience so every
recipe's printed comparison numbers come from the golden file, never typed by
hand.

Tolerance constants mirror the class bands (an R script and Rust tests, not
machine-parsed from here, hence duplicated as constants with the source noted).
"""

import json
from pathlib import Path

GOLDENS_DIR = Path(__file__).resolve().parents[3] / "validation" / "goldens"

# The class bands of validation/grid/tol.R and glmm-rs/src/fit/common_tests.rs,
# mirrored in documentation/examples/r/_oracle.R; change together
# (every_copy_of_the_class_bands_equals_tol_r in glmm-rs/tests/grid_reference.rs
# checks the values). beta is read in units of glmm's own SE; a log-likelihood
# against the reference is one-sided in deviance units: worse by more than the
# deviance band fails, better passes up to TOL_DEV_BIG.
TOL_SE_FRAC = 0.01
TOL_SE_REL = 1e-3
TOL_SE_HESSIAN_REL = 1e-3
TOL_STDDEV_REL = 1e-3
TOL_DEV_ABS = 1e-4
TOL_DEV_BIG = 0.5


def load_golden(name):
    with open(GOLDENS_DIR / f"{name}.json") as f:
        return json.load(f)


def rel_err(got, ref):
    return abs(got - ref) / abs(ref) if ref != 0 else abs(got - ref)


def check_rel(label, got, ref, tol):
    err = rel_err(got, ref)
    status = "PASS" if err <= tol else "FAIL"
    print(f"  {label:<28} got={got:<18.10g} ref={ref:<18.10g} rel_err={err:.3g}  tol={tol:.3g}  [{status}]")
    return err <= tol


def check_se(label, got, ref, se, frac=TOL_SE_FRAC):
    err = abs(got - ref) / se
    status = "PASS" if err <= frac else "FAIL"
    print(f"  {label:<28} got={got:<18.10g} ref={ref:<18.10g} se_err={err:.3g}  tol={frac:.3g}  [{status}]")
    return err <= frac


def check_loglik(label, got, ref):
    worse = -2 * (got - ref)
    band = max(TOL_DEV_ABS, 1e-11 * abs(2 * ref))
    ok = -TOL_DEV_BIG <= worse <= band
    status = "PASS" if ok else "FAIL"
    print(f"  {label:<28} got={got:<18.10g} ref={ref:<18.10g} dev_worse={worse:.3g}  tol={band:.3g}  [{status}]")
    return ok
