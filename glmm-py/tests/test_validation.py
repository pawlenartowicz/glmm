import datetime
import re
import warnings

import numpy as _np
import pytest
from bands import assert_dev_close, no_se

import glmm

DATA = {"y": [1.0, 2.0, 3.0], "x": [0.0, 1.0, 2.0], "g": ["a", "b", "a"]}

# A larger, family-appropriate dataset for tests whose call reaches the
# kernel (unlike DATA above, which is deliberately too small/malformed to fit
# — it only exercises the pure-Python validation that runs before any native
# call, so it must stay unchanged for those tests).
_rng = _np.random.default_rng(0)
_N = 200
_GROUPS = _np.repeat(_np.arange(20), _N // 20)
_X = _rng.normal(size=_N)


def _wald_rng(mu, lam, rng):
    # Michael-Schucany-Haas transform: a chi-square(1) draw via a squared
    # normal, folded into the two-root Wald solution by an acceptance test on
    # which root has the right mean (Wald 1947 identity, see also Chhikara &
    # Folks 1989 §4.5). Used only to build a positive, inverse-Gaussian-shaped
    # test fixture — not part of the fitted model.
    v = rng.normal(size=mu.shape) ** 2
    x = mu + mu**2 * v / (2 * lam) - (mu / (2 * lam)) * _np.sqrt(4 * mu * lam * v + mu**2 * v**2)
    return _np.where(rng.uniform(size=mu.shape) <= mu / (mu + x), x, mu**2 / x)


FIT_DATA = {
    "x": _X.tolist(),
    "g": [f"g{i}" for i in _GROUPS.tolist()],
    "y_gauss": (1.0 + 2.0 * _X + _rng.normal(scale=0.5, size=_N)).tolist(),
    # Binomial's kernel domain is {0, 1} (see glmm-rs/src/glm.rs) — a proper 0/1
    # draw, unlike the count-valued y_pois below, which must never be fit as
    # family="binomial".
    "y_bin": _rng.binomial(1, 1.0 / (1.0 + _np.exp(-(0.2 + 0.8 * _X)))).astype(float).tolist(),
    "y_pois": _rng.poisson(_np.exp(0.5 + 0.3 * _X)).astype(float).tolist(),
    "y_gamma": _rng.gamma(shape=2.0, scale=_np.exp(0.5 + 0.1 * _X) / 2.0).tolist(),
    "y_invgauss": _wald_rng(_np.exp(0.3 + 0.2 * _X), 3.0, _rng).tolist(),
}


def test_unknown_family_message_matches_the_r_port():
    # Exact text, including the family list order. The R port gets the same
    # text from the shared layer.
    with pytest.raises(
        ValueError,
        match=(
            r"^unknown family 'logistic'; expected one of gaussian, binomial, poisson, "
            r"gamma, negativebinomial, inversegaussian$"
        ),
    ):
        glmm.fit(DATA, "y ~ x", "logistic")


def test_link_not_offered_message_matches_the_r_port():
    with pytest.raises(
        ValueError,
        match=r"^family 'binomial' does not support link 'identity'; expected one of logit, probit, cloglog$",
    ):
        glmm.fit(DATA, "y ~ x", "binomial", link="identity")


@pytest.mark.parametrize("formula", ["y ~ .", "y ~ . - x", "y ~ x * ."])
def test_dot_formula_raises(formula):
    with pytest.raises(ValueError, match="'.' is not supported"):
        glmm.fit(DATA, formula)


def test_intercept_free_re_term_reports_its_slope_only():
    # y_gauss has no random slope, so the variance lands at zero.
    with pytest.warns(glmm.SingularFitWarning):
        result = glmm.fit(FIT_DATA, "y_gauss ~ x + (0 + x | g)")
    assert result.re_groups == [("g", ["x"])]
    assert len(result.varcorr[0]) == 1


def test_inversegaussian_mixed_raises():
    # GLM-only family: a mixed formula must be a clean Python error,
    # never a kernel panic.
    with pytest.raises(ValueError, match="GLM-only"):
        glmm.fit(DATA, "y ~ x + (1 | g)", "inversegaussian")


def test_inversegaussian_dispersion_estimate_is_accepted():
    # "estimate" is the family default for a phi family; it must be stripped
    # to None rather than reaching the kernel as a string.
    result = glmm.fit(FIT_DATA, "y_invgauss ~ x", "inversegaussian", dispersion="estimate")
    assert result.converged


def test_wald_se_invalid_raises():
    with pytest.raises(ValueError, match="wald_se"):
        glmm.fit(DATA, "y ~ x", wald_se="observed")


@pytest.mark.parametrize("nagq", [0, 2, 4, 26, 27, -1, 1.5, "3"])
def test_nagq_invalid_raises(nagq):
    with pytest.raises(ValueError, match="nagq"):
        glmm.fit(DATA, "y ~ x + (1 | g)", "binomial", nagq=nagq)


def test_nagq_zero_refused_with_lme4_meaning():
    message = "nagq = 0 (lme4's fast fit) is not supported; use None for automatic or 1 for Laplace"
    with pytest.raises(ValueError) as caught:
        glmm.fit(DATA, "y ~ x + (1 | g)", "binomial", nagq=0)
    assert str(caught.value) == message


def test_nagq_max_odd_fits():
    result = glmm.fit(FIT_DATA, "y_bin ~ x + (1 | g)", "binomial", nagq=25)
    assert result.converged
    assert result.nagq == 25
    assert (result.objective, result.objective_nodes) == ("agq", 25)


def test_dispersion_on_negativebinomial_warns_then_fits():
    # negbin's distribution param is theta, not phi.
    with pytest.warns(glmm.ArgumentIgnoredWarning, match="dispersion"):
        result = glmm.fit(FIT_DATA, "y_pois ~ x", "negativebinomial", dispersion=1.5)
    assert result.converged


def test_quasi_on_glm_poisson_is_a_kernel_gap():
    # Non-mixed: dispersion reaches the family check un-stripped, and
    # quasi-Poisson has no kernel implementation yet.
    with pytest.raises(
        ValueError,
        match=r"^quasi-likelihood dispersion on family 'poisson' is not yet implemented in the "
        r"kernel$",
    ) as caught:
        glmm.fit(FIT_DATA, "y_pois ~ x", "poisson", dispersion="estimate")
    assert caught.value.code == "invalid_argument"


def test_dispersion_bad_value_message_matches_the_r_port():
    with pytest.raises(
        ValueError,
        match=r'^dispersion must be None, \'estimate\', or a number, got the string "pearson"$',
    ):
        glmm.fit(DATA, "y ~ x", "gamma", dispersion="pearson")


def test_dispersion_bool_raises():
    # bool is an int subclass — must not pass as a numeric dispersion.
    with pytest.raises(ValueError, match="dispersion"):
        glmm.fit(DATA, "y ~ x", "gamma", dispersion=True)


def test_init_theta_seeds_the_negbin_shape_search():
    # init_theta is the starting value of the shape search, the same kernel
    # slot as warm_start["dispersion"]: both give the same fit, and the
    # optimum does not depend on the seed.
    cold = glmm.fit(FIT_DATA, "y_pois ~ x + (1 | g)", "negativebinomial")
    a = glmm.fit(FIT_DATA, "y_pois ~ x + (1 | g)", "negativebinomial", init_theta=1.5)
    b = glmm.fit(
        FIT_DATA, "y_pois ~ x + (1 | g)", "negativebinomial", warm_start={"dispersion": 1.5}
    )
    assert a.converged and b.converged
    assert a.n_eval == b.n_eval
    assert abs(a.deviance - b.deviance) == 0.0
    assert_dev_close(a.deviance, cold.deviance)
    glm = glmm.fit(FIT_DATA, "y_pois ~ x", "negativebinomial", init_theta=1.5)
    assert glm.converged


def test_init_theta_and_warm_start_dispersion_together_raise():
    with pytest.raises(ValueError, match="once"):
        glmm.fit(
            FIT_DATA,
            "y_pois ~ x + (1 | g)",
            "negativebinomial",
            init_theta=1.5,
            warm_start={"dispersion": 1.5},
        )


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), True, "1"])
def test_warm_start_dispersion_must_be_a_positive_number(bad):
    with pytest.raises(ValueError, match="dispersion"):
        glmm.fit(FIT_DATA, "y_gamma ~ x + (1 | g)", "gamma", warm_start={"dispersion": bad})


def test_warm_start_dispersion_reaches_the_cold_gamma_optimum():
    cold = glmm.fit(FIT_DATA, "y_gamma ~ x + (1 | g)", "gamma", link="log")
    warm = glmm.fit(
        FIT_DATA,
        "y_gamma ~ x + (1 | g)",
        "gamma",
        link="log",
        warm_start={"dispersion": cold.dispersion},
    )
    assert warm.converged
    assert_dev_close(warm.deviance, cold.deviance)
    assert warm.dispersion == no_se(cold.dispersion)
    assert warm.n_eval != cold.n_eval, "the warm dispersion never reached the kernel"


def test_init_theta_and_warm_start_theta_are_independent(recwarn):
    # The collision: `init_theta` (negative-binomial shape) and
    # `warm_start["theta"]` (RE Cholesky vector) are unrelated knobs that may
    # legally appear in one call. `init_theta` on a Gaussian is inapplicable and
    # strips with a warning; the warm start still takes effect.
    result = glmm.fit(
        FIT_DATA,
        "y_gauss ~ x + (1 | g)",
        warm_start={"beta": [0.0, 0.0], "theta": [1.0]},
        init_theta=2.0,
    )
    assert result.converged
    assert any("init_theta" in str(w.message) for w in recwarn)
    alone = glmm.fit(
        FIT_DATA, "y_gauss ~ x + (1 | g)", warm_start={"beta": [0.0, 0.0], "theta": [1.0]}
    )
    assert result.n_eval == alone.n_eval
    _np.testing.assert_array_equal(result.beta, alone.beta)
    cold = glmm.fit(FIT_DATA, "y_gauss ~ x + (1 | g)")
    assert alone.n_eval != cold.n_eval, "the warm start never reached the kernel"


def test_warm_start_not_dict_message_matches_the_r_port():
    with pytest.raises(
        ValueError,
        match=(
            r"^warm_start must be a dict with keys 'beta', 'theta' and/or 'dispersion' \(theta "
            r"is the random-effect Cholesky vector, not the negative-binomial shape - that is "
            r"init_theta or dispersion\), got a numeric vector$"
        ),
    ):
        glmm.fit(DATA, "y ~ x", warm_start=[0.0, 0.0])


@pytest.mark.parametrize(
    ("warm_start", "message"),
    [
        ({"beta": [0.0]}, r"^warm-start beta has 1 entries but the model has 2 fixed-effect"),
        (
            {"theta": [1.0, 0.0]},
            r"^warm-start theta has 2 entries but the model has 1 random-effect",
        ),
        ({"beta": [float("nan"), 0.0]}, r"^warm-start beta must be finite numbers, got NaN$"),
        ({"theta": [float("inf")]}, r"^warm-start theta must be finite numbers, got inf$"),
    ],
)
def test_wrong_width_warm_start_names_the_argument(warm_start, message, capfd):
    with pytest.raises(ValueError, match=message):
        glmm.fit(FIT_DATA, "y_gauss ~ x + (1 | g)", warm_start=warm_start)
    assert "panicked" not in capfd.readouterr().err


def test_non_finite_offset_term_names_the_term():
    data = dict(DATA, o=[0.0, float("inf"), 0.0])
    with pytest.raises(ValueError, match=r"^term 'offset\(o\)' is not finite at row 1$"):
        glmm.fit(data, "y ~ x + offset(o)")


@pytest.mark.parametrize("column", ["x", "y"])
def test_infinite_response_or_predictor_names_the_column(column, capfd):
    data = dict(DATA, **{column: [0.0, float("inf"), 1.0]})
    with pytest.raises(ValueError, match=rf"^term '{column}' is not finite at row 1$"):
        glmm.fit(data, "y ~ x")
    assert "panicked" not in capfd.readouterr().err


def test_an_error_row_counts_the_callers_rows_after_a_dropped_row():
    # Row 0 is dropped for its missing x, so the bad count at row 3 is the
    # third row passed to the kernel (its row 2), and the message names 3.
    data = {"k": [1.0, 2.0, 0.0, -1.0, 3.0], "x": [float("nan"), 0.5, 1.0, 1.5, 2.0]}
    refused = r"^Poisson response must be >= 0 \(row 3\)$"
    with pytest.warns(glmm.RowsDroppedWarning), pytest.raises(ValueError, match=refused):
        glmm.fit(data, "k ~ x", family="poisson")
    with pytest.warns(glmm.RowsDroppedWarning), pytest.raises(ValueError, match=refused):
        glmm.compare(data, "k ~ 1", "k ~ x", family="poisson")


def test_simulate_names_the_callers_row_of_the_fits_rows():
    # The fit keeps 19 rows; its kernel row 2 is the caller's row 3.
    rng = _np.random.default_rng(4)
    x = rng.normal(size=20)
    x[0] = _np.nan
    # Whole success counts (p * w), so the only refusal is row 3's weight.
    p = rng.integers(1, 4, size=20) / 4
    p[3] = 0.0
    data = {"p": p.tolist(), "x": x.tolist()}
    w = _np.full(20, 4.0)
    w[3] = 4.5
    with pytest.warns(glmm.RowsDroppedWarning):
        m = glmm.fit(data, "p ~ x", family="binomial", weights=w)
    with pytest.raises(ValueError, match=r"whole trial counts as weights \(row 3 has 4\.5\)$"):
        m.simulate(seed=1)


def test_predict_names_a_newdata_row_and_a_fits_own_row():
    rng = _np.random.default_rng(5)
    n = 40
    x = rng.normal(size=n)
    x[0] = _np.nan
    p = rng.integers(1, 4, size=n) / 4
    p[5] = 0.0
    data = {"p": p.tolist(), "x": x.tolist(), "g": [f"g{i % 8}" for i in range(n)]}
    w = _np.full(n, 4.0)
    w[5] = 4.5
    # The groups carry no effect here, so the fit is singular; that is not under test.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", glmm.SingularFitWarning)
        with pytest.warns(glmm.RowsDroppedWarning):
            m = glmm.fit(data, "p ~ x + (1 | g)", family="binomial", weights=w, condvar=True)
    # Row 5 of data is the fit's row 4.
    with pytest.raises(ValueError, match=r"whole trial counts as weights \(row 5\)$"):
        m.predict(future=True)
    # A newdata row is the caller's own, whatever rows the fit dropped.
    new = {"x": [0.0, 0.5, 1.0], "g": ["g1", "g9", "g2"]}
    with pytest.raises(
        ValueError,
        match=r'^grouping "g" has a level the fit did not see at row 1; set allow_new_levels=True '
        r"to predict it with a zero random effect$",
    ):
        m.predict(new, allow_new_levels=False)


# Same table and inputs in glmm-r/tests/testthat/test-errors.R - change together.
_RANGE_DATA = {
    "y": [0.5, 1.25, 2.0, 1.5, 3.0, 2.25, 1.0, 2.75],
    "x": [0.25 * i for i in range(8)],
    "k": [0.0, 1.0, 2.0, 1.0, 3.0, 2.0, 4.0, 3.0],
    "p": [0.0, 0.5, 1.0, 0.5, 0.5, 0.0, 1.0, 0.5],
}


def _at_row_2(fill, value):
    v = [fill] * 8
    v[2] = value
    return v


@pytest.mark.parametrize(
    ("data", "formula", "family", "kwargs", "message"),
    [
        pytest.param(
            {**_RANGE_DATA, "x": _at_row_2(0.0, 2.0**333)},
            "y ~ x",
            "gaussian",
            {},
            "x must be finite with |x| <= 1e100 (row 2, column 1, value 1.7498005798264095e100; "
            "glmm::limits::MAX_DATA_ABS)",
            id="x_past_data_bound",
        ),
        pytest.param(
            _RANGE_DATA,
            "y ~ x",
            "gaussian",
            {"weights": _at_row_2(1.0, 2.0**-336)},
            "Data weights must be within [1e-100, 1e100] (row 2, value 7.143671195514219e-102; "
            "glmm::limits::MAX_DATA_ABS)",
            id="weight_below_its_interval",
        ),
        pytest.param(
            _RANGE_DATA,
            "k ~ x",
            "poisson",
            {"offset": _at_row_2(0.0, 231.0)},
            "Data offset must be finite with |offset| <= 2.3e2 on this link (row 2, value 2.31e2; "
            "glmm::limits::MAX_LOG_OFFSET_ABS)",
            id="log_offset_past_230",
        ),
        pytest.param(
            _RANGE_DATA,
            "p ~ x",
            "binomial",
            {"weights": _at_row_2(2.0, 2.0**54)},
            "binomial weights (trial counts) must be <= 9.007199254740992e15 "
            "(row 2, value 1.8014398509481984e16; glmm::limits::MAX_TRIALS)",
            id="trials_past_2_to_53",
        ),
        pytest.param(
            _RANGE_DATA,
            "y ~ x",
            "gamma",
            {"link": "log", "dispersion": 1e7},
            "dispersion on a Gamma model must be within [1e-6, 1e6] "
            "(value 1e7; glmm::limits::GAMMA_PHI_LO, glmm::limits::GAMMA_PHI_HI)",
            id="gamma_dispersion_outside_its_box",
        ),
        pytest.param(
            _RANGE_DATA,
            "y ~ x",
            "inversegaussian",
            {"link": "log", "dispersion": 2.0**335},
            "dispersion on an inverse-Gaussian model must be within [1e-100, 1e100] "
            "(value 6.999202319305638e100; glmm::limits::MAX_DATA_ABS)",
            id="inverse_gaussian_dispersion_outside_its_interval",
        ),
        pytest.param(
            _RANGE_DATA,
            "k ~ x",
            "negativebinomial",
            {"init_theta": 1e-7},
            "warm-start dispersion (the negative-binomial shape seed) must be within "
            "[1e-6, 1e4] (value 1e-7; glmm::limits::NB_THETA_LO, glmm::limits::NB_THETA_HI)",
            id="negative_binomial_shape_seed_outside_its_box",
        ),
    ],
)
def test_an_input_outside_its_range_is_refused_with_the_limit_name(
    data, formula, family, kwargs, message
):
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        glmm.fit(data, formula, family, **kwargs)


def test_clean_call_emits_no_warnings_and_fits():
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning becomes an error
        result = glmm.fit(
            FIT_DATA,
            "y_pois ~ x + (1 | g)",
            "poisson",
            warm_start={"beta": [0.0, 0.0], "theta": [1.0]},
        )
    assert result.converged


@pytest.mark.parametrize("arg", ["weights", "offset"])
def test_wrong_length_weights_or_offset_is_a_plain_valueerror(arg):
    with pytest.raises(ValueError, match=rf"^{arg} must be a numeric array with one entry per row"):
        glmm.fit(DATA, "y ~ x", **{arg: [1.0, 2.0]})


def test_missing_formula_column_is_reported_even_with_wrong_length_weights():
    data = {"y": [1.0, 2.0, 3.0], "x": [0.0, 1.0, 2.0]}
    with pytest.raises(ValueError, match=r"^column\(s\) not found in data: z$"):
        glmm.fit(data, "y ~ x + z", weights=[1.0, 2.0])


def test_missing_column_through_a_transform_names_the_underlying_column():
    # log(z): "z" is missing, not the literal spelling "log(z)".
    data = {"y": [1.0, 2.0, 3.0], "x": [0.0, 1.0, 2.0]}
    with pytest.raises(ValueError, match=r"^column\(s\) not found in data: z$"):
        glmm.fit(data, "y ~ x + log(z)")


def test_one_level_bool_factor_in_the_fixed_part_raises():
    # A bool column crosses as a FALSE/TRUE factor; with every value
    # the same, that factor has one level, same as a one-level character one.
    data = {"y": [1.0, 2.0, 3.0], "x": [0.0, 1.0, 2.0], "b": [True, True, True]}
    with pytest.raises(
        ValueError, match=r"contrasts can be applied only to factors with 2 or more levels"
    ):
        glmm.fit(data, "y ~ b + x")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), None])
@pytest.mark.parametrize("arg", ["weights", "offset"])
def test_non_finite_weights_or_offset_is_a_plain_valueerror(arg, bad, capfd):
    # Checked before the native call, the way the R port checks them, so the
    # kernel's entry assert never fires and prints a Rust panic to stderr.
    kwargs = {arg: [1.0, bad, 1.0]}
    with pytest.raises(ValueError, match=rf"^{arg} must be finite"):
        glmm.fit(DATA, "y ~ x", **kwargs)
    assert "panicked" not in capfd.readouterr().err


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_non_positive_weights_is_a_plain_valueerror(bad):
    with pytest.raises(ValueError, match=r"^weights must be positive"):
        glmm.fit(DATA, "y ~ x", weights=[1.0, bad, 1.0])


def test_nan_weight_on_a_row_dropped_for_na_is_still_rejected():
    # Validated against data's original rows, before the NA row drop, as R's
    # fastglmm() does: a NaN weight is a bad argument, not a missing value.
    data = {"y": [1.0, 2.0, 3.0, 4.0], "x": [0.0, 1.0, float("nan"), 3.0]}
    with pytest.raises(ValueError, match=r"^weights must be finite"):
        glmm.fit(data, "y ~ x", weights=[1.0, 2.0, float("nan"), 4.0])


def test_unused_column_with_an_unconvertible_dtype_is_never_touched():
    # A column the formula does not name must not even be read: a value that
    # crashes both the numeric and factor conversions (float() and str()
    # both "work" on it, but a real datetime/object column with no sane
    # scalar form would not) is fine to leave in `data` as long as the
    # formula never mentions it.
    class Unconvertible:
        def __iter__(self):
            raise AssertionError("an unused column must never be iterated")

    data = {"y": [1.0, 2.0, 3.0, 4.0], "x": [0.0, 1.0, 2.0, 3.0], "stamp": Unconvertible()}
    result = glmm.fit(data, "y ~ x")
    assert result.converged


def test_column_named_like_a_transform_function_is_not_treated_as_used():
    # `y ~ log(x)` reads "x" through the log transform; a data column
    # literally named "log" must not be pulled in just because that word
    # appears in the formula text (it would crash if it ever reached the
    # numeric/factor conversion).
    data = {
        "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "log": [datetime.date(2020, 1, 1)] * 6,
    }
    result = glmm.fit(data, "y ~ log(x)")
    assert result.converged
    assert result.names == ["(Intercept)", "log(x)"]


def test_column_named_like_a_transform_function_keeps_its_own_missing_values():
    # Same name collision, but the unused "log" column has missing values of
    # its own — a false positive here would drop rows the formula has no
    # reason to drop.
    data = {
        "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "log": ["a", "b", None, "d", "e", "f"],
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = glmm.fit(data, "y ~ log(x)")
    assert result.nobs == 6


def test_non_ascii_column_name_is_used():
    # `_formula_columns` asks the Rust parser's own (Unicode-aware)
    # identifier grammar, so a column name outside ASCII keeps working.
    data = {"y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "café": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}
    result = glmm.fit(data, "y ~ café")
    assert result.converged
    assert result.names == ["(Intercept)", "café"]


def test_all_rows_missing_in_a_used_column_is_a_plain_error():
    data = {"y": [1.0, 2.0, 3.0], "x": [float("nan"), float("nan"), float("nan")]}
    with pytest.raises(ValueError, match="no rows left to fit"):
        glmm.fit(data, "y ~ x")


@pytest.mark.parametrize(
    "formula, message",
    [
        (
            "y ~ x + ",
            (
                "formula syntax error: the formula ends with '+' "
                "at position 6: a term is missing after it"
            ),
        ),
        (
            "y ~ (x + g)^1 + (1 | g)",
            (
                "formula syntax error: invalid power (an integer of 2 or more "
                "after '^') in term '(x+g)^1'"
            ),
        ),
    ],
)
def test_dangling_plus_and_a_crossing_power_below_two_raise(formula, message):
    # The R port tests only `^`: R's own parser refuses a formula ending in `+`.
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        glmm.fit(DATA, formula)


def test_bad_formula_syntax_surfaces_the_parse_error_not_an_unrelated_column_error():
    # The formula is parsed before any column is read. An unrelated column the
    # formula never uses (a date, which crashes both the numeric and factor
    # conversions) must not get a chance to raise first with an error that has
    # nothing to do with the formula.
    data = {
        "y": [1.0, 2.0, 3.0, 4.0],
        "x": [0.0, 1.0, 2.0, 3.0],
        "g": [0, 0, 1, 1],
        "stamp": [datetime.date(2020, 1, 1)] * 4,
    }
    with pytest.raises(ValueError, match="both writes the intercept"):
        glmm.fit(data, "y ~ x + (1 + x - 1 | g)")


def test_weights_and_offset_are_dropped_in_lockstep_with_na_rows():
    # weights=/offset= are separate arrays aligned to data's original rows;
    # dropping a row for a missing `x` must drop the same position from both,
    # or they silently misalign against the surviving rows.
    data = {"y": [1.0, 2.0, 3.0, 4.0], "x": [0.0, 1.0, float("nan"), 3.0]}
    with pytest.warns(glmm.RowsDroppedWarning):
        result = glmm.fit(data, "y ~ x", weights=[1.0, 2.0, 3.0, 4.0], offset=[0.0, 0.0, 5.0, 0.0])
    assert result.converged
    assert result.nobs == 3
    assert list(result.weights) == [1.0, 2.0, 4.0]  # row index 2 (weight 3.0) is the one dropped


def test_ragged_dict_with_a_missing_value_in_the_short_column_is_refused():
    # The per-column missing-value masks are combined row by row; a short
    # column must not shrink the fit to its own length.
    data = {"y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], "x": [0.0, 1.0, float("nan"), 3.0, 4.0, 5.0]}
    with pytest.raises(ValueError, match=r'^columns have mismatched lengths \("x": 6, "y": 7\)'):
        glmm.fit(data, "y ~ x")


def test_pyarrow_null_in_a_used_numeric_column_drops_its_row():
    # A pyarrow Array/ChunkedArray iterates as Scalar wrappers, not bare
    # None/float; `float()` on a null Scalar raises TypeError instead of
    # comparing as missing, so `_is_na` needs the column read through
    # `.to_pylist()` first to see a real `None`.
    pa = pytest.importorskip("pyarrow")
    t = pa.table({"y": [1.0, 2.0, 3.0, 4.0], "x": pa.array([0.0, 1.0, None, 3.0])})
    with pytest.warns(glmm.RowsDroppedWarning, match=r"Dropped 1 of 4 row"):
        result = glmm.fit(t, "y ~ x")
    assert result.converged
    assert result.nobs == 3


def test_pyarrow_null_in_a_used_string_column_drops_its_row():
    pa = pytest.importorskip("pyarrow")
    t = pa.table(
        {"y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "f": pa.array(["a", "b", None, "a", "b", "a"])}
    )
    with pytest.warns(glmm.RowsDroppedWarning, match=r"Dropped 1 of 6 row"):
        result = glmm.fit(t, "y ~ f")
    assert result.converged
    assert result.nobs == 5


@pytest.mark.parametrize("dtype", ["Int64", "Float64"])
def test_pandas_nullable_numeric_missing_value_drops_its_row(dtype):
    pd = pytest.importorskip("pandas")
    x = pd.array([0, 1, None, 3, 4], dtype=dtype)
    df = pd.DataFrame({"y": [1.0, 2.0, 3.5, 4.0, 6.0], "x": x})
    with pytest.warns(glmm.RowsDroppedWarning, match=r"Dropped 1 of 5 row"):
        result = glmm.fit(df, "y ~ x")
    plain = glmm.fit({"y": [1.0, 2.0, 4.0, 6.0], "x": [0.0, 1.0, 3.0, 4.0]}, "y ~ x")
    assert result.names == ["(Intercept)", "x"]
    _np.testing.assert_array_equal(result.beta, plain.beta)


def test_polars_null_in_a_used_column_drops_its_row():
    pl = pytest.importorskip("polars")
    df = pl.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "x": [0.0, 1.0, None, 3.0]})
    with pytest.warns(glmm.RowsDroppedWarning, match=r"Dropped 1 of 4 row"):
        result = glmm.fit(df, "y ~ x")
    assert result.converged
    assert result.nobs == 3


def _frame_columns():
    rng = _np.random.default_rng(9)
    g = _np.repeat(_np.arange(6), 10)
    x = rng.normal(size=60)
    y = 1 + x + rng.normal(size=6)[g] + rng.normal(size=60)
    return y, x, g


def test_a_non_string_column_label_is_ignored():
    pd = pytest.importorskip("pandas")
    y, x, g = _frame_columns()
    with_int = glmm.fit(pd.DataFrame({"y": y, "x": x, "g": g, 0: x}), "y ~ x + (1|g)")
    plain = glmm.fit(pd.DataFrame({"y": y, "x": x, "g": g}), "y ~ x + (1|g)")
    assert with_int.names == plain.names
    _np.testing.assert_array_equal(with_int.beta, plain.beta)


def test_a_duplicate_column_name_the_formula_uses_is_refused():
    pd = pytest.importorskip("pandas")
    y, x, g = _frame_columns()
    df = pd.DataFrame(_np.column_stack([y, x, -x, g]), columns=["y", "x", "x", "g"])
    with pytest.raises(ValueError, match=r"^data has duplicate column name\(s\): x$"):
        glmm.fit(df, "y ~ x + (1|g)")
    unused = pd.DataFrame(_np.column_stack([y, x, g, x, x]), columns=["y", "x", "g", "z", "z"])
    assert glmm.fit(unused, "y ~ x + (1|g)").names == ["(Intercept)", "x"]


def test_numpy_scalars_are_accepted_for_nagq_dispersion_and_init_theta():
    f = "y_bin ~ x + (1 | g)"
    np5 = glmm.fit(FIT_DATA, f, "binomial", nagq=_np.int64(5))
    _np.testing.assert_array_equal(np5.beta, glmm.fit(FIT_DATA, f, "binomial", nagq=5).beta)
    with pytest.raises(ValueError, match=r"^nagq must be an odd integer in 1\.\.=25, got 4$"):
        glmm.fit(FIT_DATA, f, "binomial", nagq=_np.int64(4))
    c = glmm.compare(FIT_DATA, "y_bin ~ 1 + (1 | g)", f, "binomial", nagq=_np.int64(3))
    assert c.fit1.nagq == 3
    nb = glmm.fit(FIT_DATA, "y_pois ~ x", "negativebinomial", init_theta=_np.float32(2.0))
    nb_plain = glmm.fit(FIT_DATA, "y_pois ~ x", "negativebinomial", init_theta=2.0)
    _np.testing.assert_array_equal(nb.beta, nb_plain.beta)
    held = glmm.fit(FIT_DATA, "y_gamma ~ x", "gamma", dispersion=_np.int64(2))
    _np.testing.assert_array_equal(
        held.se, glmm.fit(FIT_DATA, "y_gamma ~ x", "gamma", dispersion=2).se
    )


def test_family_case_is_ignored_as_in_the_r_port():
    upper = glmm.fit(FIT_DATA, "y_gamma ~ x", "Gamma")
    assert upper.family == "gamma"
    _np.testing.assert_array_equal(upper.beta, glmm.fit(FIT_DATA, "y_gamma ~ x", "gamma").beta)
    c = glmm.compare(FIT_DATA, "y_bin ~ 1 + (1 | g)", "y_bin ~ x + (1 | g)", "Binomial")
    assert c.fit1.family == "binomial"
    dotted = glmm.fit(FIT_DATA, "y_gamma ~ x", "inverse.gaussian")
    assert dotted.family == "inversegaussian"
    with pytest.raises(ValueError, match=r"^unknown family 'Logistic'; expected one of gaussian, "):
        glmm.fit(DATA, "y ~ x", "Logistic")


@pytest.mark.parametrize(
    ("arg", "bad"),
    [
        ("weights", _np.array(["1.5"] * _N)),
        ("weights", _np.ones(_N, dtype=bool)),
        ("weights", _np.array(["1.5"] * _N, dtype=object)),
        ("weights", _np.array([True] * _N, dtype=object)),
        ("offset", _np.full(_N, 1 + 2j)),
    ],
)
def test_string_bool_and_complex_weights_or_offset_are_refused(arg, bad):
    with pytest.raises(
        ValueError, match=rf"^{arg} must be a numeric array with one entry per row of data$"
    ):
        glmm.fit(FIT_DATA, "y_gauss ~ x", **{arg: bad})


def test_bind_errors_carry_their_code():
    with pytest.raises(ValueError) as bad_option:
        glmm.fit(FIT_DATA, "y_gauss ~ x", nagq=2)
    assert bad_option.value.code == "invalid_argument"
    # A held dispersion the kernel refuses is still an argument error.
    with pytest.raises(ValueError) as bad_value:
        glmm.fit(FIT_DATA, "y_gamma ~ x", "gamma", dispersion=1e300)
    assert bad_value.value.code == "invalid_argument"
    # A count response fitted as binomial: the kernel refuses the data.
    with pytest.raises(ValueError) as bad_data:
        glmm.fit(FIT_DATA, "y_pois ~ x", "binomial")
    assert bad_data.value.code == "fit_error"
