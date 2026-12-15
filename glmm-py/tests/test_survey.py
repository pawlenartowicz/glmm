"""Survey weights (`survey_weights=`, `conditional_weights=`,
`survey_scaling=`): the argument
checks, the rows dropped with a missing weight, the summary's wording and the
refusals of a pseudo-likelihood. The numbers are the kernel's. Mirrors
glmm-r/tests/testthat/test-survey.R - change together."""

import math
import re
import warnings

import numpy as np
import pytest
from bands import SE_FRAC_OWN, exact

import glmm

PSEUDO = "pseudo-likelihood, so likelihood-ratio tests do not apply"


def _data():
    """A binomial frame of 12 groups of 8 rows with unconditional level-1
    weights `w1` and group weights `w2`, as glmm-rs/src/orchestrate/fit_tests.rs
    builds it."""
    i = np.arange(96)
    j = i // 8
    u = np.array([-0.9, 0.4, 0.1, -0.3, 0.8, -0.5, 0.6, -0.1, 0.3, -0.7, 0.2, 0.5])
    x = np.sin(1.7 * i + 0.3)
    t = 0.618034 * i + 0.1
    y = (t - np.floor(t) < 1.0 / (1.0 + np.exp(-(0.5 * x + u[j])))).astype(float)
    w2 = 1.0 + 0.25 * (j % 4)
    w1 = w2 * (1.0 + 0.5 * (i % 3))
    return {
        "y": y,
        "x": x,
        "z": 1.0 + 0.5 * x + 0.3 * u[j] + 0.4 * np.cos(2.3 * i),
        "g": np.array([f"s{v:02d}" for v in j]),
        "w1": w1,
        "w2": w2,
    }


def _fit(data, formula="y ~ x + (1 | g)", family="binomial", **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return glmm.fit(data, formula, family, survey_weights=("w1", "w2"), **kw)


@pytest.fixture(scope="module")
def m():
    return _fit(_data())


def test_survey_weights_needs_two_or_more_names():
    for bad in ("w1", ("w1",), ("w1", 2), 5, {"w1", "w2"}):
        with pytest.raises(
            ValueError, match="survey_weights must be two or more column names of data"
        ):
            glmm.fit(_data(), "y ~ x + (1 | g)", "binomial", survey_weights=bad)


def test_survey_weights_names_must_be_columns():
    with pytest.raises(ValueError, match="not found in data: nope"):
        glmm.fit(_data(), "y ~ x + (1 | g)", "binomial", survey_weights=("w1", "nope"))


def test_a_string_weight_column_is_refused_by_name():
    d = _data()
    d["w1"] = np.array([f"{v}" for v in d["w1"]])
    with pytest.raises(ValueError, match="^survey_weights must be a numeric array"):
        glmm.fit(d, "y ~ x + (1 | g)", "binomial", survey_weights=("w1", "w2"))


def test_an_infinite_weight_gets_the_kernels_refusal_naming_its_row():
    d = _data()
    d["w1"] = d["w1"].copy()
    d["w1"][3] = np.inf
    with pytest.raises(
        ValueError, match=r"survey_weights level1 must be within \[1e-100, 1e100\] \(row 3,"
    ):
        _fit(d)


def test_conditional_weights_must_be_a_bool():
    with pytest.raises(ValueError, match="conditional_weights must be True or False"):
        _fit(_data(), conditional_weights=1)


def test_conditional_weights_need_survey_weights():
    with pytest.raises(ValueError, match="conditional_weights=True needs survey_weights"):
        glmm.fit(_data(), "y ~ x + (1 | g)", "binomial", conditional_weights=True)


def test_survey_scaling_must_be_a_known_value():
    with pytest.raises(
        ValueError,
        match=re.escape('survey_scaling must be "none", "size" or "effective", got "Size"'),
    ):
        _fit(_data(), survey_scaling="Size")


def test_survey_scaling_needs_survey_weights():
    with pytest.raises(ValueError, match="^survey_scaling needs survey_weights$"):
        glmm.fit(_data(), "y ~ x + (1 | g)", "binomial", survey_scaling="size")


def test_survey_scaling_reaches_the_kernel_and_the_summary(m):
    assert m.survey["scaling"] == "none"
    for scaling, line in [
        ("size", "Weights: w1 (rows), w2 (g), rows scaled to g size\n"),
        ("effective", "Weights: w1 (rows), w2 (g), rows scaled to effective size\n"),
    ]:
        ms = _fit(_data(), survey_scaling=scaling)
        assert ms.survey["scaling"] == scaling
        assert ms.loglik != m.loglik
        assert line in ms.summary()


def test_cbind_response_is_refused():
    d = _data()
    d["s"] = d["y"] + 1.0
    d["f"] = np.full(96, 2.0)
    with pytest.raises(ValueError, match="must be 0 or 1"):
        _fit(d, "cbind(s, f) ~ x + (1 | g)")


def test_level2_refusal_names_the_group_by_its_label():
    d = _data()
    d["w2"] = d["w2"].copy()
    d["w2"][27] *= 2.0  # the fourth row of group s03
    with pytest.raises(ValueError, match=r"\(group s03 of g: .* on row 27\)"):
        _fit(d)


def test_conditional_weights_give_the_same_fit(m):
    d = _data()
    d["w1"] = d["w1"] / d["w2"]
    mc = _fit(d, conditional_weights=True)
    # Twin searches from inputs that differ by round-off: glmm against glmm.
    gap = np.abs(mc.beta - m.beta) / m.se
    assert np.all(gap <= SE_FRAC_OWN), gap


def test_a_missing_weight_drops_its_row(m):
    d = _data()
    d["w1"] = d["w1"].copy()
    d["w1"][5] = np.nan
    with pytest.warns(glmm.RowsDroppedWarning, match="or a survey weight had a missing value"):
        dropped = glmm.fit(d, "y ~ x + (1 | g)", "binomial", survey_weights=("w1", "w2"))
    kept = {k: np.delete(v, 5) for k, v in _data().items()}
    want = _fit(kept)
    assert dropped.nobs == 95
    np.testing.assert_array_equal(dropped.beta, want.beta)


def test_summary_labels_the_fit(m):
    text = m.summary()
    assert "Survey-weighted fit (pseudo-likelihood), 2 levels\nWeights: w1 (rows), w2 (g)\n" in text
    assert "Fixed effects (SE: sandwich (CR1)):" in text
    assert "z value" in text
    assert "Std.Error" in text
    assert "AIC" not in text
    s = m.summary_object()
    for out in (s.html(), s.latex(), s.typst()):
        assert "Fixed effects (SE: sandwich (CR1))" in out


def test_aic_and_bic_are_nan(m):
    assert math.isnan(m.aic)
    assert math.isnan(m.bic)
    assert m.se_type == "robust"


def test_survey_is_none_on_an_ordinary_fit_and_named_on_a_survey_fit(m):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m0 = glmm.fit(_data(), "y ~ x + (1 | g)", "binomial")
    assert m0.survey is None
    assert m.survey["names"] == ["(Intercept)", "x", "g.(Intercept)"]
    assert m.survey["vcov"].shape == (3, 3)
    assert m.survey["n_groups"] == {"g": 12}
    assert m.survey["levels"] == ["g"]
    assert m.survey["estimate"].tolist()[:2] == m.beta.tolist()
    assert m.survey["variance"].tolist() == [False, False, True]


def test_contrast_test_takes_an_l_over_the_survey_parameters(m):
    # The group variance of this fit is held at 0, so its sandwich row is NaN.
    b = float(m.survey["estimate"][1])
    tab = m.contrast_test([0, 1, 0], rhs=[b + 1])
    assert tab.columns == ["Chisq", "Df", "Pr(>Chisq)"]
    assert tab["Chisq"][0] == exact(1 / m.survey["vcov"][1, 1])
    held = m.contrast_test([0, 0, 1], rhs=[0.5])
    assert math.isnan(held["Chisq"][0])
    assert held.notes[0].startswith(
        "contrast: The parameter g.(Intercept) was held fixed in the fit"
    )
    with pytest.raises(
        ValueError, match=re.escape("the hypothesis sets the variance g.(Intercept) to 0")
    ):
        m.contrast_test([0, 0, 1])
    with pytest.raises(ValueError, match=re.escape("or 3, one per survey parameter")):
        m.contrast_test(np.zeros(4))


def test_lrt_and_two_fit_anova_refuse(m):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m0 = glmm.fit(_data(), "y ~ 1 + (1 | g)", "binomial")
    with pytest.raises(ValueError, match=PSEUDO):
        glmm.anova(_fit(_data(), anova_test="LRT"), test="LRT")
    for fits in ((m, m0), (m0, m)):
        with pytest.raises(ValueError, match=PSEUDO):
            glmm.anova(*fits)


def test_simulate_refuses(m):
    with pytest.raises(ValueError, match="not available on a survey-weighted fit"):
        m.simulate()


R2_SHOWN_NOT = "R2 is not shown on survey-weighted fits"


def test_random_intercept_binomial_fit_gives_the_icc_and_no_r2(m):
    with pytest.raises(ValueError, match="R2 is not available on a survey-weighted fit"):
        m.r2()
    icc = m.icc()
    assert math.isnan(icc["unadjusted"])
    text = m.summary()
    assert f"Adjusted ICC: {icc['adjusted']:.3f}\n{R2_SHOWN_NOT}" in text
    assert "Marginal R2" not in text


@pytest.mark.parametrize(
    ("formula", "family", "message"),
    [
        (
            "z ~ x + (1 + x | g)",
            "gaussian",
            "the ICC of a random-slope model is not available on a survey-weighted fit",
        ),
        ("y ~ x + (1 | g)", "poisson", "the ICC is not available on a Poisson survey-weighted fit"),
    ],
)
def test_icc_refusals_leave_the_summary_without_values(formula, family, message):
    fit = _fit(_data(), formula, family)
    with pytest.raises(ValueError, match=message):
        fit.icc()
    with pytest.raises(ValueError, match="R2 is not available"):
        fit.r2()
    text = fit.summary()
    assert R2_SHOWN_NOT in text
    assert "ICC:" not in text
    assert "need a refit" not in text


def test_profile_intervals_refuse():
    mg = _fit(_data(), "z ~ x + (1 | g)", "gaussian")
    with pytest.raises(ValueError, match=PSEUDO):
        mg.profile_confint()


def test_a_singular_survey_fit_prints_its_labels_and_warning():
    d = _data()
    # Gaussian y with every group mean taken out: the group variance is 0.
    z = d["z"]
    group = np.unique(d["g"], return_inverse=True)[1]
    d["z"] = z - (np.bincount(group, z) / np.bincount(group))[group]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mg = glmm.fit(d, "z ~ x + (1 | g)", survey_weights=("w1", "w2"))
    assert mg.singular
    assert any(issubclass(w.category, glmm.SingularFitWarning) for w in caught)
    text = mg.summary()
    assert "Survey-weighted fit (pseudo-likelihood), 2 levels" in text
    assert "Fixed effects (SE: sandwich (CR1)):" in text
    assert "boundary (singular) fit" in text


def test_contrasts_are_sandwich_wald():
    # A two-row contrast is the Wald chi-squared on the sandwich vcov, and
    # pairwise rows are z tests on it, whatever the stored fit carries.
    d = _data()
    d["f"] = np.array([f"f{v % 3}" for v in range(96)])
    fit = _fit(d, "y ~ x + f + (1 | g)")
    names = list(fit.names)
    e = np.eye(len(names))
    L = e[[names.index("x"), names.index("ff1")]]
    b = L @ np.asarray(fit.beta)
    v = L @ np.asarray(fit.vcov).reshape(len(names), len(names)) @ L.T
    t = fit.contrast_test(L)
    assert t.columns == ["Chisq", "Df", "Pr(>Chisq)"]
    assert t["Chisq"][0] == exact(b @ np.linalg.solve(v, b))
    assert t["Df"][0] == 2.0
    pw = glmm.pairwise(fit, "f", adjust="none")
    assert np.all(np.isinf(pw["df"]))
    assert "z.ratio" in pw.columns


def _data3():
    """A binomial frame of 6 schools of 3 classes of 6 rows, as
    glmm-rs/src/orchestrate/fit_tests.rs builds it, class labels c0 to c2
    repeating across schools. `c1`, `c2`, `c3` are the conditional weights
    and `w1`, `w2`, `w3` their products from the top, in the order
    `conditional_weights=True` multiplies them."""
    i = np.arange(108)
    s, c = i // 18, (i // 6) % 3
    u = np.array([-0.6, 0.3, 0.1, -0.2, 0.5, -0.4])
    x = np.sin(1.3 * i + 0.2)
    t = 0.618034 * i + 0.1
    eta = 0.4 * x + u[s] + 0.3 * (c - 1.0)
    y = (t - np.floor(t) < 1.0 / (1.0 + np.exp(-eta))).astype(float)
    c3 = 1.0 + 0.5 * (s % 3)
    c2 = 1.0 + 0.25 * ((s + c) % 2)
    c1 = 1.0 + 0.5 * (i % 3)
    w3 = c3
    w2 = c2 * w3
    return {
        "y": y,
        "x": x,
        "school": np.array([f"s{v:02d}" for v in s]),
        "class": np.array([f"c{v}" for v in c]),
        "c1": c1,
        "c2": c2,
        "c3": c3,
        "w1": c1 * w2,
        "w2": w2,
        "w3": w3,
    }


THREE = "y ~ x + (1 | school/class)"


@pytest.fixture(scope="module")
def m3():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = glmm.fit(_data3(), THREE, "binomial", nagq=13, survey_weights=("w1", "w2", "w3"))
    return fit, caught


def test_three_levels_fit_with_quadrature(m3):
    fit, caught = m3
    assert fit.nagq == 13
    assert not any(issubclass(w.category, glmm.AgqFallbackWarning) for w in caught)
    assert not any(w["kind"] == "agq_fallback" for w in fit.warnings)
    assert fit.survey["n_groups"] == {"school": 6, "school:class": 18}
    assert fit.survey["levels"] == ["school:class", "school"]
    assert fit.survey["weights"] == ["w1", "w2", "w3"]
    assert fit.survey["conditional"] is False
    text = fit.summary()
    assert "Survey-weighted fit (pseudo-likelihood), 3 levels\n" in text
    assert "Weights: w1 (rows), w2 (school:class), w3 (school)\n" in text


def test_conditional_weights_at_three_levels_give_the_same_fit(m3):
    fit, _ = m3
    mc = glmm.fit(
        _data3(),
        THREE,
        "binomial",
        nagq=13,
        survey_weights=("c1", "c2", "c3"),
        conditional_weights=True,
    )
    # The same products of the same rows reach the kernel.
    assert mc.loglik == exact(fit.loglik)
    assert mc.survey["conditional"] is True
    assert "Weights: c1 (rows), c2 (school:class), c3 (school), conditional" in mc.summary()


def test_crossed_groupings_are_refused_by_name():
    d = _data3()
    # The last three rows of each class unit u get label k{u+3}, so k3 has
    # rows in schools s00 and s01.
    i = np.arange(108)
    u = i // 6
    d["class"] = np.array([f"k{v}" for v in np.where(i % 6 < 3, u, (u + 3) % 18)])
    with pytest.raises(
        ValueError,
        match=re.escape(
            "survey_weights need nested grouping factors: class is not nested in school "
            "(class 'k3' is in school 's00' and 's01'). If class labels repeat across school, "
            "write (1 | school/class)"
        ),
    ):
        glmm.fit(
            d, "y ~ x + (1 | school) + (1 | class)", "binomial", survey_weights=("w1", "w2", "w3")
        )


def test_groupings_with_the_same_groups_are_refused_by_name():
    d = _data3()
    unit = np.arange(108) // 6
    d["room"] = np.array([f"r{v:02d}" for v in unit])
    d["desk"] = np.array([f"d{v:02d}" for v in unit])
    with pytest.raises(
        ValueError,
        match="survey_weights need grouping factors that group the rows differently; room and "
        "desk group them the same way",
    ):
        glmm.fit(
            d, "y ~ x + (1 | room) + (1 | desk)", "binomial", survey_weights=("w1", "w2", "w3")
        )


def test_level3_refusal_names_the_group_by_its_label():
    d = _data3()
    d["w3"] = d["w3"].copy()
    d["w3"][40] *= 2.0  # a row of school s02 (rows 36 to 53)
    with pytest.raises(
        ValueError,
        match=re.escape(
            "survey_weights level3 must be the same on every row of a group (group s02 of "
            "school: 2e0 on its first row, 4e0 on row 40)"
        ),
    ):
        glmm.fit(d, THREE, "binomial", survey_weights=("w1", "w2", "w3"))


def _data4():
    """A Gaussian frame of 4 districts of 3 schools of 3 classes of 4 rows, as
    glmm-rs/src/orchestrate/fit_tests.rs builds it, labels unique in the
    whole frame. `c1` to `c4` are the conditional weights and `w1` to `w4`
    their products from the top, in the order `conditional_weights=True`
    multiplies them."""
    i = np.arange(144)
    d, k, m = i // 36, i // 12, i // 4
    ud = np.array([-0.8, 0.3, 0.6, -0.1])
    x = np.sin(1.1 * i + 0.4)
    y = (
        0.5 * x
        + ud[d]
        + 0.4 * np.sin(2.3 * k + 1.0)
        + 0.3 * np.cos(1.7 * m)
        + 0.5 * np.sin(3.7 * i + 0.2)
    )
    c4 = 1.0 + 0.5 * (d % 2)
    c3 = 1.0 + 0.25 * (k % 3)
    c2 = 1.0 + 0.5 * (m % 2)
    c1 = 1.0 + 0.25 * (i % 4)
    w4 = c4
    w3 = c3 * w4
    w2 = c2 * w3
    return {
        "y": y,
        "yb": (y > 0).astype(float),
        "x": x,
        "district": np.array([f"d{v}" for v in d]),
        "school": np.array([f"s{v:02d}" for v in k]),
        "class": np.array([f"c{v:02d}" for v in m]),
        "c1": c1,
        "c2": c2,
        "c3": c3,
        "c4": c4,
        "w1": c1 * w2,
        "w2": w2,
        "w3": w3,
        "w4": w4,
    }


FOUR = "y ~ x + (1 | class) + (1 | school) + (1 | district)"


def test_four_levels_fit_on_gaussian():
    d = _data4()
    fit = glmm.fit(d, FOUR, survey_weights=("w1", "w2", "w3", "w4"))
    assert fit.survey["n_groups"] == {"class": 36, "school": 12, "district": 4}
    assert fit.survey["levels"] == ["class", "school", "district"]
    assert "Survey-weighted fit (pseudo-likelihood), 4 levels\n" in fit.summary()
    mc = glmm.fit(d, FOUR, survey_weights=("c1", "c2", "c3", "c4"), conditional_weights=True)
    # The same products of the same rows reach the kernel.
    assert mc.loglik == exact(fit.loglik)


def test_four_levels_are_refused_on_binomial():
    with pytest.raises(
        ValueError,
        match=re.escape(
            "survey_weights on a binomial or Poisson model take at most three levels (two "
            "grouping factors), as in WeMix; this model has 4"
        ),
    ):
        glmm.fit(
            _data4(),
            "yb ~ x + (1 | class) + (1 | school) + (1 | district)",
            "binomial",
            survey_weights=("w1", "w2", "w3", "w4"),
        )


def test_weights_takes_a_column_name():
    d = _data()
    by_name = glmm.fit(d, "z ~ x + (1 | g)", weights="w1")
    by_values = glmm.fit(d, "z ~ x + (1 | g)", weights=d["w1"])
    np.testing.assert_array_equal(by_name.beta, by_values.beta)
    with pytest.raises(ValueError, match="column\\(s\\) not found in data: nope"):
        glmm.fit(d, "z ~ x + (1 | g)", weights="nope")


def test_weights_with_two_names_points_to_survey_weights():
    with pytest.raises(
        ValueError,
        match=re.escape(
            "weights takes one column: precision weights or binomial trial counts, as in lme4. "
            "For sampling weights at each level (WeMix's `weights`), use "
            'survey_weights=("w1", "w2")'
        ),
    ):
        glmm.fit(_data(), "z ~ x + (1 | g)", weights=("w1", "w2"))


def test_weights_of_strings_one_per_row_is_not_read_as_names():
    d = _data()
    with pytest.raises(ValueError, match="weights must be a numeric array"):
        glmm.fit(d, "z ~ x + (1 | g)", weights=d["w1"].astype(str).tolist())
