"""Factor level order.

Level 0 is the treatment-contrast base, so a column's level order picks the
reference level. A declared order (pandas `Categorical`) must survive to the
fit; a plain string column has none and is sorted lexicographically.
"""

import math

import numpy as np
import pytest
from bands import SE_FRAC_OWN, assert_dev_close, exact, no_se

import glmm

# y is a clean function of the level: low->1, med->2, high->3 (+/- 0.05), so the
# intercept IS the base level's mean and naming the wrong base is visible.
_LABELS = ["low", "high", "med", "low", "high", "med"]
_Y = [1.0, 3.0, 2.0, 1.1, 3.1, 2.1]


class _FakeCategorical:
    """Duck-typed stand-in for pandas' Categorical: `glmm.fit` keys on
    `.categories`/`.codes`, not on the pandas type, so this exercises the real
    contract without needing an actual pandas Categorical (CI installs pandas
    and pyarrow too, but this stand-in checks the duck-typed path itself)."""

    def __init__(self, categories, codes):
        self.categories = categories
        self.codes = codes

    def __iter__(self):
        return iter([self.categories[c] for c in self.codes])

    def __len__(self):
        return len(self.codes)


class _FakeArrowList:
    """Minimal `.to_pylist()` stand-in for a pyarrow Array —
    `_levels_and_codes` calls nothing else on `.dictionary`/`.indices`."""

    def __init__(self, values):
        self._values = values

    def to_pylist(self):
        return list(self._values)


class _FakeDictionaryArray:
    """Duck-typed stand-in for a bare pyarrow `DictionaryArray` passed in a
    dict: `glmm.fit`'s `_levels_and_codes` keys on `.dictionary`/`.indices`,
    not on the pyarrow type. A pyarrow Table's column is a `ChunkedArray`
    instead; the real-pyarrow tests below cover that shape."""

    def __init__(self, dictionary, indices):
        self.dictionary = _FakeArrowList(dictionary)
        self.indices = _FakeArrowList(indices)


def test_dictionary_array_sets_the_reference_level():
    data = {"y": _Y, "f": _FakeDictionaryArray(["low", "med", "high"], [0, 2, 1, 0, 2, 1])}
    result = glmm.fit(data, "y ~ f")
    assert result.names == ["(Intercept)", "fmed", "fhigh"]
    assert result.beta[0] == exact(1.05)  # mean of "low"


def test_polars_enum_column_keeps_its_declared_level_order():
    pl = pytest.importorskip("polars")
    f = pl.Series(_LABELS, dtype=pl.Enum(["low", "med", "high"]))
    result = glmm.fit(pl.DataFrame({"y": _Y, "f": f}), "y ~ f")
    # Sorted, "high" would be the base; the Enum declares "low" first.
    assert result.names == ["(Intercept)", "fmed", "fhigh"]
    assert result.beta[0] == exact(1.05)  # mean of "low"


def test_pyarrow_multi_chunk_dictionary_column_with_different_dictionaries():
    # Each chunk of a ChunkedArray carries its own dictionary. Rows are
    # _LABELS: chunk 1 codes them against [low, med, high], chunk 2 against
    # [high, low, med]; the declared order is the first chunk's.
    pa = pytest.importorskip("pyarrow")
    c1 = pa.DictionaryArray.from_arrays(
        pa.array([0, 2, 1], pa.int8()), pa.array(["low", "med", "high"])
    )
    c2 = pa.DictionaryArray.from_arrays(
        pa.array([1, 0, 2], pa.int8()), pa.array(["high", "low", "med"])
    )
    t = pa.table({"y": pa.chunked_array([_Y[:3], _Y[3:]]), "f": pa.chunked_array([c1, c2])})
    assert t.column("f").num_chunks == 2
    result = glmm.fit(t, "y ~ f")
    assert result.names == ["(Intercept)", "fmed", "fhigh"]
    assert result.beta[0] == exact(1.05)  # mean of "low"
    assert result.beta[1] == exact(1.0)  # med - low
    assert result.beta[2] == exact(2.0)  # high - low


@pytest.mark.parametrize("null_encoding", ["mask", "encode"])
def test_pyarrow_dictionary_null_drops_the_row_like_r_na_omit(null_encoding):
    # "mask" leaves the null in the indices; "encode" makes it a dictionary
    # value of its own. Either way it is a missing row, not a "None" level.
    pa = pytest.importorskip("pyarrow")
    f = pa.array(["low", "med", None, "low", "med", "low"]).dictionary_encode(
        null_encoding=null_encoding
    )
    with pytest.warns(glmm.RowsDroppedWarning, match=r"Dropped 1 of 6 row"):
        result = glmm.fit(pa.table({"y": _Y, "f": f}), "y ~ f")
    assert result.names == ["(Intercept)", "fmed"]
    assert result.nobs == 5


def test_declared_level_order_sets_the_reference_level():
    data = {
        "y": _Y,
        "f": _FakeCategorical(["low", "med", "high"], [0, 2, 1, 0, 2, 1]),
    }
    result = glmm.fit(data, "y ~ f")
    # Base is "low", so the dummies are the other two IN THE DECLARED ORDER.
    assert result.names == ["(Intercept)", "fmed", "fhigh"]
    assert result.beta[0] == exact(1.05)  # mean of "low"


def test_relabelled_and_unused_levels_give_the_same_fit():
    # Declaring the used levels in reverse order and adding two unused ones
    # changes the base level and the coding, not the model.
    i = range(40)
    u_g = [-0.6, 0.4, 0.1, -0.3, 0.7, -0.2, 0.5, -0.4]
    x = [math.sin(1.7 * j + 0.3) for j in i]
    f = ["pqr"[j % 3] for j in i]
    g = [f"g{j // 5}" for j in i]
    y = [
        2
        + 0.5 * x[j]
        + 0.3 * (f[j] == "q")
        - 0.4 * (f[j] == "r")
        + u_g[j // 5]
        + 0.4 * math.sin(2.3 * j + 0.7)
        for j in i
    ]
    formula = "y ~ x + f + (1 | g)"
    ref = glmm.fit({"y": y, "x": x, "f": f, "g": g}, formula)

    def factor(values, used):
        levels = used[::-1]
        levels.insert(len(levels) // 2, "yy")
        levels.insert(0, "zz")
        return _FakeCategorical(levels, [levels.index(v) for v in values])

    g_used = [f"g{k}" for k in range(8)]
    rev = glmm.fit(
        {"y": y, "x": x, "f": factor(f, ["p", "q", "r"]), "g": factor(g, g_used)}, formula
    )
    # Fitted values are predictions, banded on the population SE: two glmm fits
    # of one model.
    se = ref.predict(re_form="NA", se_fit=True)["se_fit"]
    z = np.max(np.abs(np.asarray(rev.fitted) - np.asarray(ref.fitted)) / se)
    assert z <= SE_FRAC_OWN, f"fitted values {z:.3g} SE apart, band {SE_FRAC_OWN} SE"
    assert_dev_close(-2 * rev.loglik, -2 * ref.loglik)
    assert_dev_close(rev.deviance, ref.deviance)
    for a, b in zip(rev.varcorr, ref.varcorr, strict=True):
        assert a == no_se(b)
    assert rev.ranef_levels == ref.ranef_levels
    assert rev.names[:4] == ["(Intercept)", "x", "fq", "fp"]


def test_plain_string_column_still_sorts_lexicographically():
    # No declared order -> R's factor() default. "high" sorts first and becomes
    # the base; this is the pre-existing behavior, preserved as a DEFAULT.
    result = glmm.fit({"y": _Y, "f": _LABELS}, "y ~ f")
    assert result.names == ["(Intercept)", "flow", "fmed"]
    assert result.beta[0] == exact(3.05)  # mean of "high"


# Columns of 6 and 66 rows: `glmm.fit` reads a short list row by row and a long
# one in one pass (`_plain_column`), and both must give the same model.
_REPS = pytest.mark.parametrize("reps", [1, 11], ids=["short", "long"])
_MISSING = pytest.mark.parametrize(
    "missing", [float("nan"), np.float64("nan"), None], ids=["nan", "np.nan", "None"]
)


@_REPS
@_MISSING
def test_missing_value_in_a_plain_string_column_drops_the_row_not_a_level(missing, reps):
    # A missing value must drop that row, the way R's na.action = na.omit
    # does, not get stringified into a spurious "fnan" level
    # (`str(float("nan"))` would otherwise become a dummy).
    labels = _LABELS * reps
    labels[3] = missing  # was "low"
    with pytest.warns(glmm.RowsDroppedWarning, match=rf"Dropped 1 of {6 * reps} row"):
        result = glmm.fit({"y": _Y * reps, "f": labels}, "y ~ f")
    assert result.names == ["(Intercept)", "flow", "fmed"]  # still just the 3 real levels
    assert result.nobs == 6 * reps - 1


@_REPS
@_MISSING
def test_missing_value_in_the_first_row_does_not_misclassify_the_column(missing, reps):
    # Numeric-vs-factor classification cannot key off `values[0]` alone: a
    # missing first value (a float NaN) would make a string column look
    # numeric and crash float() on the rest of it.
    labels = _LABELS * reps
    labels[0] = missing  # was "low"
    with pytest.warns(glmm.RowsDroppedWarning):
        result = glmm.fit({"y": _Y * reps, "f": labels}, "y ~ f")
    assert result.names == ["(Intercept)", "flow", "fmed"]
    assert result.nobs == 6 * reps - 1


@_REPS
@pytest.mark.parametrize("sentinel", ["NA", "NaT"])
def test_pandas_missing_sentinel_in_a_plain_list_drops_the_row(sentinel, reps):
    pd = pytest.importorskip("pandas")
    labels = _LABELS * reps
    labels[3] = getattr(pd, sentinel)  # was "low"
    with pytest.warns(glmm.RowsDroppedWarning, match=rf"Dropped 1 of {6 * reps} row"):
        result = glmm.fit({"y": _Y * reps, "f": labels}, "y ~ f")
    assert result.names == ["(Intercept)", "flow", "fmed"]


def test_categorical_of_non_strings_is_not_fit_as_numeric():
    # Detection must not rely on `isinstance(values[0], str)`: a categorical of
    # ints would fall through to the numeric branch and fit as ONE continuous
    # slope instead of expanding to dummies.
    data = {"y": _Y, "f": _FakeCategorical([10, 20, 30], [0, 2, 1, 0, 2, 1])}
    result = glmm.fit(data, "y ~ f")
    assert result.names == ["(Intercept)", "f20", "f30"]


def test_missing_category_code_drops_the_row_like_r_na_omit():
    # pandas' code -1 (no matching category) drops that row instead of
    # raising, the same rule a plain string column's missing value follows.
    data = {"y": _Y, "f": _FakeCategorical(["low", "med"], [0, 1, -1, 0, 1, 0])}
    with pytest.warns(glmm.RowsDroppedWarning, match=r"Dropped 1 of 6 row"):
        result = glmm.fit(data, "y ~ f")
    assert result.names == ["(Intercept)", "fmed"]
    assert result.nobs == 5


def test_pandas_categorical_round_trips():
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame(
        {
            "y": _Y,
            "f": pd.Categorical(_LABELS, categories=["low", "med", "high"], ordered=True),
        }
    )
    result = glmm.fit(df, "y ~ f")
    assert result.names == ["(Intercept)", "fmed", "fhigh"]
    assert result.beta[0] == exact(1.05)

    # The same frame with a plain object dtype has no declared order -> sorted.
    df2 = pd.DataFrame({"y": _Y, "f": _LABELS})
    assert glmm.fit(df2, "y ~ f").names == ["(Intercept)", "flow", "fmed"]


@_REPS
@pytest.mark.parametrize("make", [list, np.array], ids=["list", "numpy"])
def test_integer_column_is_a_numeric_predictor_not_a_factor(make, reps):
    result = glmm.fit({"y": _Y * reps, "x": make([0, 1, 2, 0, 1, 2] * reps)}, "y ~ x")
    assert result.names == ["(Intercept)", "x"]


@_REPS
@pytest.mark.parametrize("dtype", [None, "string"], ids=["default", "string"])
def test_pandas_string_column_missing_value_drops_the_row(dtype, reps):
    pd = pytest.importorskip("pandas")
    labels = _LABELS * reps
    labels[3] = None  # was "low"
    df = pd.DataFrame({"y": _Y * reps, "f": pd.Series(labels, dtype=dtype)})
    with pytest.warns(glmm.RowsDroppedWarning, match=rf"Dropped 1 of {6 * reps} row"):
        result = glmm.fit(df, "y ~ f")
    assert result.names == ["(Intercept)", "flow", "fmed"]
    assert result.nobs == 6 * reps - 1


@_REPS
def test_polars_string_column_missing_value_drops_the_row(reps):
    pl = pytest.importorskip("polars")
    labels = _LABELS * reps
    labels[3] = None  # was "low"
    with pytest.warns(glmm.RowsDroppedWarning, match=rf"Dropped 1 of {6 * reps} row"):
        result = glmm.fit(pl.DataFrame({"y": _Y * reps, "f": labels}), "y ~ f")
    assert result.names == ["(Intercept)", "flow", "fmed"]
    assert result.nobs == 6 * reps - 1


@_REPS
def test_level_seen_only_on_a_dropped_row_is_not_a_level(reps):
    # Row 0 is dropped for its missing y, and with it the only "zz".
    y = [None] + (_Y * reps)[1:]
    f = ["zz"] + (_LABELS * reps)[1:]
    with pytest.warns(glmm.RowsDroppedWarning, match=rf"Dropped 1 of {6 * reps} row"):
        result = glmm.fit({"y": y, "f": f}, "y ~ f")
    assert result.names == ["(Intercept)", "flow", "fmed"]


@_REPS
def test_mixed_object_column_reads_each_value_through_str(reps):
    # 1 and True are equal as dict keys, but their labels "1" and "True" are
    # two levels.
    f = ["a", 1, True, "b"] * 2 * reps
    y = [1.0, 2.0, 3.0, 4.0, 1.1, 2.1, 3.1, 4.1] * reps
    result = glmm.fit({"y": y, "f": f}, "y ~ f")
    assert result.names == ["(Intercept)", "fTrue", "fa", "fb"]
    assert result.beta[0] == exact(2.05)  # mean of "1"


@_REPS
def test_str_and_numpy_str_with_equal_values_are_one_level(reps):
    labels = [np.str_(v) if i % 2 else v for i, v in enumerate(_LABELS * reps)]
    result = glmm.fit({"y": _Y * reps, "f": labels}, "y ~ f")
    assert result.names == ["(Intercept)", "flow", "fmed"]
    assert result.beta[0] == exact(3.05)  # mean of "high"


@_REPS
def test_non_ascii_and_empty_labels_sort_by_code_point(reps):
    labels = ["", "ä", "日", "", "ä", "日"] * reps
    result = glmm.fit({"y": _Y * reps, "f": labels}, "y ~ f")
    assert result.names == ["(Intercept)", "fä", "f日"]


@_REPS
def test_lone_surrogate_label_is_refused(reps):
    labels = _LABELS * reps
    labels[3] = "\ud800"
    with pytest.raises(UnicodeEncodeError):
        glmm.fit({"y": _Y * reps, "f": labels}, "y ~ f")


@_REPS
def test_ints_above_2_63_convert_as_numpy_converts_them(reps):
    # Mixed signs past both int64 and uint64, so a saturating cast shows.
    x = [(-1) ** i * (2**63 + 2**60 * i + 1) for i in range(6 * reps)]
    from_list = glmm.fit({"y": _Y * reps, "x": x}, "y ~ 0 + x")
    from_array = glmm.fit({"y": _Y * reps, "x": np.array(x, dtype=float)}, "y ~ 0 + x")
    assert np.isfinite(from_list.beta).all()
    assert np.array_equal(from_list.beta, from_array.beta)


@_REPS
def test_int_too_large_for_a_double_is_refused(reps):
    x = [0, 1, 2, 0, 1, 2] * reps
    x[3] = 2**1024
    with pytest.raises(OverflowError, match="int too large to convert to float"):
        glmm.fit({"y": _Y * reps, "x": x}, "y ~ x")


def test_vcov_matches_se_and_is_symmetric():
    # vcov is the full p×p, se is its diagonal.
    result = glmm.fit({"y": _Y, "f": _LABELS}, "y ~ f")
    p = len(result.beta)
    assert result.vcov.shape == (p, p)
    assert np.sqrt(np.diag(result.vcov)) == exact(result.se)
    assert result.vcov == exact(result.vcov.T)


# A bool column crosses as a factor with levels FALSE/TRUE, lme4's own coding
# (`factor()`'s lexicographic order), everywhere except the response and the
# offset() column, which stay 0/1 numbers.
_B = [True, False, True, False, True, False]


def test_plain_python_bool_list_crosses_as_a_false_true_factor():
    data = {"y": _Y, "b": list(_B)}
    result = glmm.fit(data, "y ~ b")
    assert result.names == ["(Intercept)", "bTRUE"]


def test_numpy_bool_column_crosses_as_a_false_true_factor():
    data = {"y": _Y, "b": np.array(_B, dtype=np.bool_)}
    result = glmm.fit(data, "y ~ b")
    assert result.names == ["(Intercept)", "bTRUE"]


def test_bool_column_with_no_intercept_gives_both_levels():
    data = {"y": _Y, "b": np.array(_B, dtype=np.bool_)}
    result = glmm.fit(data, "y ~ 0 + b")
    assert result.names == ["bFALSE", "bTRUE"]


def test_bool_column_in_an_interaction_keeps_both_levels():
    # `x:b` is the only term: b has no earlier term to fall back on for
    # marginality, so it keeps its full indicator set (R's model.matrix rule).
    data = {"y": _Y, "x": [0.0, 1.0, 2.0, 0.0, 1.0, 2.0], "b": list(_B)}
    result = glmm.fit(data, "y ~ x:b")
    assert result.names == ["(Intercept)", "x:bFALSE", "x:bTRUE"]


def test_bool_grouping_factor_gets_false_true_levels():
    g = [False, False, False, True, True, True]
    data = {"y": _Y, "g": g}
    result = glmm.fit(data, "y ~ 1 + (1 | g)")
    block = next(b for b in result.ranef_blocks if b["group"] == "g")
    assert block["levels"] == ["FALSE", "TRUE"]


def test_bool_response_stays_a_0_1_number_not_a_factor():
    # The response never becomes a FALSE/TRUE factor, bool-valued or not:
    # glmm.fit would otherwise reject it as a non-numeric response.
    y_bool = [True, False, True, False, True, False]
    result = glmm.fit({"y": y_bool, "x": [0.0, 1.0, 2.0, 0.0, 1.0, 2.0]}, "y ~ x", "binomial")
    assert result.y.tolist() == [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]


def test_bool_offset_stays_a_0_1_number_not_a_factor():
    data = {
        "y": [1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
        "x": [0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
        "o": list(_B),
    }
    result = glmm.fit(data, "y ~ x + offset(o)")
    assert result.names == ["(Intercept)", "x"]


def test_pandas_bool_dtype_crosses_as_a_false_true_factor():
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"y": _Y, "b": pd.array(_B, dtype="bool")})
    result = glmm.fit(df, "y ~ b")
    assert result.names == ["(Intercept)", "bTRUE"]


def test_pandas_nullable_boolean_dtype_crosses_as_a_false_true_factor():
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"y": _Y, "b": pd.array(_B, dtype="boolean")})
    result = glmm.fit(df, "y ~ b")
    assert result.names == ["(Intercept)", "bTRUE"]


def test_pandas_nullable_boolean_missing_value_drops_the_row():
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame(
        {"y": _Y, "b": pd.array([True, False, None, True, False, True], dtype="boolean")}
    )
    with pytest.warns(glmm.RowsDroppedWarning, match=r"Dropped 1 of 6 row"):
        result = glmm.fit(df, "y ~ b")
    assert result.nobs == 5


def test_pyarrow_bool_array_crosses_as_a_false_true_factor():
    pa = pytest.importorskip("pyarrow")
    data = {"y": _Y, "b": pa.array(_B, type=pa.bool_())}
    result = glmm.fit(data, "y ~ b")
    assert result.names == ["(Intercept)", "bTRUE"]


def test_polars_boolean_dtype_crosses_as_a_false_true_factor():
    pl = pytest.importorskip("polars")
    df = pl.DataFrame({"y": _Y, "b": pl.Series(_B, dtype=pl.Boolean)})
    result = glmm.fit(df, "y ~ b")
    assert result.names == ["(Intercept)", "bTRUE"]
