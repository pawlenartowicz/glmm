"""Ctrl+C during a fit: the signal handler's exception comes out of the call
soon after the signal, and the next fit works."""

import _thread
import signal
import threading
import time

import numpy as np
import pytest

import glmm


def _long():
    """A crossed Poisson model with random slopes; 10 s unstopped."""
    rng = np.random.default_rng(5)
    n = 20_000
    g, h = rng.integers(0, 600, n), rng.integers(0, 60, n)
    x = rng.normal(size=n)
    b, c = rng.normal(size=(600, 2)) * 0.4, rng.normal(size=(60, 2)) * 0.3
    eta = 0.4 + 0.2 * x + b[g, 0] + b[g, 1] * x + c[h, 0] + c[h, 1] * x
    return {
        "y": rng.poisson(np.exp(eta)).astype(float),
        "x": x,
        "g": g.astype(str),
        "h": h.astype(str),
    }


FORMULA = "y ~ x + (1 + x | g) + (1 + x | h)"
SMALL = {"y": [1.0, 2.0, 2.5, 4.0], "x": [0.0, 1.0, 2.0, 3.0]}


def _interrupted(data, exc):
    threading.Timer(0.3, _thread.interrupt_main).start()
    start = time.monotonic()
    with pytest.raises(exc):
        glmm.fit(data, FORMULA, "poisson")
    assert time.monotonic() - start < 1.3
    assert glmm.fit(SMALL, "y ~ x").converged


def test_ctrl_c_raises_keyboard_interrupt():
    _interrupted(_long(), KeyboardInterrupt)


def test_the_exception_of_a_custom_handler_comes_out():
    class Stopped(Exception):
        pass

    def handler(signum, frame):
        raise Stopped

    old = signal.signal(signal.SIGINT, handler)
    try:
        _interrupted(_long(), Stopped)
    finally:
        signal.signal(signal.SIGINT, old)
