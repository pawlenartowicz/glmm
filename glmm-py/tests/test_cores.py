"""`max_cores=`, its limits and its report, and fits in threads and in a forked
child. The kernel owns the equality of results over core counts."""

import multiprocessing
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import glmm

AGQ = {"family": "binomial", "nagq": 7}


def _data(clusters, seed=1):
    """`clusters` groups of six rows with a Gaussian, a binary and a count
    response. An adaptive-quadrature fit of more than 256 rows runs in blocks."""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(clusters), 6)
    x = rng.normal(size=g.size)
    eta = 0.3 + 0.4 * x + 0.7 * rng.normal(size=clusters)[g]
    return {
        "y": eta + rng.normal(size=g.size),
        "yb": (rng.random(g.size) < 1 / (1 + np.exp(-eta))).astype(float),
        "yc": rng.poisson(np.exp(eta)).astype(float),
        "x": x,
        "g": g.astype(str),
    }


SMALL = _data(12)
BLOCKS = _data(400)  # 2,400 rows: 37 blocks


def _bits(m):
    return [np.asarray(v).tobytes() for v in (m.beta, m.se, m.varcorr, m.deviance, m.loglik)]


@pytest.fixture
def available(monkeypatch):
    """The cores this process may use, as an explicit number is cut to them."""
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    return glmm.fit(SMALL, "y ~ x", max_cores=10**6).cores_allowed


def test_max_cores_is_reported(available):
    assert available >= 1
    for given, allowed in [
        (-1, available),
        (1, 1),
        (np.int64(1), 1),
        (2.0, min(2, available)),
    ]:
        m = glmm.fit(BLOCKS, "yb ~ x + (1 | g)", **AGQ, max_cores=given)
        assert (m.cores_allowed, m.cores_used) == (allowed, min(allowed, 37)), given
    lmm = glmm.fit(BLOCKS, "y ~ x + (1 | g)")
    assert (lmm.cores_allowed, lmm.cores_used) == (available, 1)
    c = glmm.compare(BLOCKS, "yb ~ 1 + (1 | g)", "yb ~ x + (1 | g)", **AGQ, max_cores=1)
    assert [(m.cores_allowed, m.cores_used) for m in (c.fit0, c.fit1)] == [(1, 1)] * 2


@pytest.mark.parametrize(
    "bad", [0, -2, 1.5, float("nan"), float("inf"), "2", True, None, [1]], ids=repr
)
def test_a_bad_max_cores_is_refused(bad):
    with pytest.raises(ValueError, match="^max_cores must be -1 .* at least 1, got "):
        glmm.fit(SMALL, "y ~ x", max_cores=bad)
    with pytest.raises(ValueError, match="^max_cores must be -1 .* at least 1, got "):
        glmm.compare(SMALL, "y ~ 1", "y ~ x", max_cores=bad)


@pytest.mark.parametrize(
    "value, limit",
    [
        ("1", 1),
        ("1,4", 1),
        ("4,2", 4),
        (" 2 ", 2),
        ("", None),
        ("0", None),
        ("-1", None),
        ("1.5", None),
        ("abc", None),
        ("9" * 5000, None),
    ],
    ids=lambda v: repr(v)[:8],
)
def test_omp_num_threads_limits_only_the_default(monkeypatch, available, value, limit):
    monkeypatch.setenv("OMP_NUM_THREADS", value)
    want = available if limit is None else min(limit, available)
    assert glmm.fit(SMALL, "y ~ x").cores_allowed == want
    assert glmm.compare(SMALL, "y ~ 1", "y ~ x").fit1.cores_allowed == want
    assert glmm.fit(SMALL, "y ~ x", max_cores=2).cores_allowed == min(2, available)


def test_a_fit_stored_without_max_cores_still_refits():
    m = glmm.fit(SMALL, "yc ~ x + (1 | g)", "poisson")
    r2, table = m.r2(), glmm.anova(m)
    old = glmm.fit(SMALL, "yc ~ x + (1 | g)", "poisson")
    del old._kernel_parts["max_cores"]
    assert old.r2() == r2
    assert glmm.anova(old)["Chisq"] == table["Chisq"]


def test_threads_fit_side_by_side(monkeypatch):
    # The other thread has to wake 20 times (about 20 ms) while the native
    # call, a second or more long, runs. With the GIL held it could wake only
    # before and after the call.
    native = glmm._native.call
    started, ended = threading.Event(), threading.Event()

    def call(name, inputs):
        if name != "fit":
            return native(name, inputs)
        started.set()
        try:
            return native(name, inputs)
        finally:
            ended.set()

    data = _data(4000)
    with monkeypatch.context() as patch, ThreadPoolExecutor(1) as pool:
        patch.setattr(glmm._native, "call", call)
        fit = pool.submit(glmm.fit, data, "yb ~ x + (1 + x | g)", "binomial", nagq=9, max_cores=1)
        assert started.wait(120)
        for _ in range(20):
            time.sleep(0.001)
        assert not ended.is_set()
        assert fit.result().converged

    def one(seed):
        return _bits(glmm.fit(_data(400, seed), "yb ~ x + (1 | g)", **AGQ, max_cores=2))

    alone = [one(seed) for seed in range(4)]
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(one, range(4))) == alone


def _send_deviance(pipe):
    m = glmm.fit(BLOCKS, "yb ~ x + (1 | g)", **AGQ, max_cores=2)
    pipe.send((m.deviance, m.cores_used))


# Not a skip: CI fails on a skipped test, and only Linux forks by contract.
if sys.platform == "linux":

    def test_fork_child_fits():
        m = glmm.fit(BLOCKS, "yb ~ x + (1 | g)", **AGQ, max_cores=2)
        ctx = multiprocessing.get_context("fork")
        ours, theirs = ctx.Pipe()
        child = ctx.Process(target=_send_deviance, args=(theirs,))
        child.start()
        theirs.close()  # a dead child then ends the wait
        try:
            assert ours.poll(120), "the forked child did not finish its fit in 120 s"
            assert ours.recv() == (m.deviance, m.cores_used)
        finally:
            child.kill()
            child.join()
