#!/usr/bin/env python3
"""sim_bern_runaway_{crossed,slope}: 0/1 data on which the Laplace deviance has
its minimum at random-effect SDs far above the true ones, for
tests/formula_fit.rs::laplace_runaways_carry_the_implausible_note and the port
tests of the `random_effects_implausible` warning.

sim_bern_runaway_crossed, columns y,s,i, 100 rows: 50 subjects x 20 items, two
rows per subject on two different items, logit P(y = 1) = -3 + u_s + v_i, both
SDs 1, numpy.random.default_rng([700, 50, 20, 2]). 11 ones.

sim_bern_runaway_slope, columns y,time,id, 120 rows: 40 ids x time 0, 1, 2,
logit P(y = 1) = u0 + u1 time, SDs 1 and 0.5, uncorrelated,
numpy.random.default_rng(752). 53% ones. The seed is the first of 1..3000 whose
Laplace fit of y ~ time + (1 + time | id) carries the note and whose 25-node
fit has a random-effect SD below 10; four others of the 3000 carry the note.

Needs numpy at the version of validation/grid/versions.json's `numpy`; any
other version stops the run. Run from the crate root:

    python3 validation/tools/prep/gen_runaway_sd_data.py [<output-dir>]

The output directory defaults to validation/data/simulated.
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SUITE_DIR = os.path.dirname(os.path.dirname(HERE))

with open(os.path.join(SUITE_DIR, "grid", "versions.json"), encoding="utf-8") as f:
    pinned = json.load(f)["numpy"]
if np.__version__ != pinned:
    sys.exit(f"numpy is {np.__version__}, grid/versions.json pins {pinned}")

out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(SUITE_DIR, "data", "simulated")
os.makedirs(out_dir, exist_ok=True)


def write(name, header, *cols):
    np.savetxt(
        os.path.join(out_dir, name + ".csv"),
        np.column_stack([c.astype(int) for c in cols]),
        delimiter=",",
        header=header,
        comments="",
        fmt="%d",
    )


def bernoulli(rng, eta):
    return rng.random(eta.size) < 1 / (1 + np.exp(-eta))


subjects, items, rows = 50, 20, 2
rng = np.random.default_rng([700, subjects, items, rows])
s = np.repeat(np.arange(subjects), rows)
i = np.concatenate([rng.permutation(items)[:rows] for _ in range(subjects)])
eta = -3 + rng.standard_normal(subjects)[s] + rng.standard_normal(items)[i]
write("sim_bern_runaway_crossed", "y,s,i", bernoulli(rng, eta), s, i)

ids, times = 40, 3
rng = np.random.default_rng(752)
g = np.repeat(np.arange(ids), times)
t = np.tile(np.arange(times), ids)
u = rng.standard_normal((ids, 2))
write("sim_bern_runaway_slope", "y,time,id", bernoulli(rng, u[g, 0] + 0.5 * u[g, 1] * t), t, g)
