"""The class bands. A test picks its band by the kind of comparison, never by a
measured gap. Values mirror glmm-rs/src/fit/common_tests.rs,
glmm-rs/tests/oracle_support/class.rs, glmm-r/tests/testthat/helper-bands.R and
validation/grid/tol.R; change together (the test
every_copy_of_the_class_bands_equals_tol_r in glmm-rs/tests/grid_reference.rs
checks the values). Each constant's reason is in common_tests.rs."""

import numpy as np
import pytest

# The same math through different code, a port or a closed form, relative. `tol.R` `port_rel`.
EXACT_REL = 1e-10
# A searched estimate of glmm against another glmm fit, in units of its SE. `tol.R` `beta_se_own`.
SE_FRAC_OWN = 1e-4
# A searched quantity with no SE of its own (SEs, df, variance components), relative.
# `tol.R` `se_rel`, `stddev_rel`, `se_hessian_rel`, `coef_df_rel`.
NO_SE_REL = 1e-3
# Converged deviances on the same objective, absolute; 1e-11 * |dev| when larger.
# `tol.R` `dev_eps`.
DEV_ABS = 1e-4


def _approx(want, rel):
    # An empty reference compares nothing, so it fails, as Rust's assert_rel does.
    assert np.size(want) > 0, "nothing is compared: the reference is empty"
    return pytest.approx(want, rel=rel, abs=0)


def exact(want):
    """`want` within EXACT_REL relative, elementwise: `assert got == exact(want)`."""
    return _approx(want, EXACT_REL)


def no_se(want):
    """`want` within NO_SE_REL relative, elementwise: `assert got == no_se(want)`."""
    return _approx(want, NO_SE_REL)


def assert_dev_close(got, want):
    """Two deviances on the same objective, in either direction: two glmm fits,
    or glmm against an exact evaluation. A log-likelihood is passed as -2 * loglik."""
    band = max(DEV_ABS, 1e-11 * abs(want))
    gap = abs(got - want)
    assert gap <= band, f"deviance {got!r} vs {want!r} (gap {gap:.3g}, band {band:.3g})"
