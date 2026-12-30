# Running many fits

A bootstrap or a simulation fits one model to many data sets. glmm has no function for that: use the tools of Python or R, as below. Both examples are a bootstrap that draws whole groups with replacement; a group drawn twice counts as two groups. The number of the replicate is the seed, so the numbers do not depend on how many workers run.

## Python: threads

A fit releases Python's global lock (the GIL) while it runs, so fits in several threads run at the same time. Threads share memory, so `d` is not copied to the workers. Ctrl+C reaches only the main thread of Python: a fit in a worker thread runs to its end.

```python
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import glmm

rng = np.random.default_rng(1)
g = np.repeat(np.arange(40), 10)
x = rng.normal(size=400)
p = 1 / (1 + np.exp(-(0.3 + 0.8 * x + rng.normal(size=40)[g])))
d = {"y": (rng.random(400) < p).astype(float), "x": x, "g": g}


def resample(d, i):
    drawn = np.random.default_rng(i).integers(40, size=40)
    rows = np.concatenate([np.flatnonzero(d["g"] == k) for k in drawn])
    return {"y": d["y"][rows], "x": d["x"][rows], "g": g}


def one(i):
    return glmm.fit(resample(d, i), "y ~ x + (1 | g)", "binomial", max_cores=1).beta


with ThreadPoolExecutor(8) as ex:
    betas = list(ex.map(one, range(5000)))

print(np.std(betas, axis=0, ddof=1))  # bootstrap standard errors
```

## R: processes

```r
library(fastglmm)

set.seed(1)
d <- data.frame(g = rep(1:40, each = 10), x = rnorm(400))
d$y <- rbinom(400, 1, plogis(0.3 + 0.8 * d$x + rnorm(40)[d$g]))

resample <- function(d, i) {
  set.seed(i)
  drawn <- sample(40, replace = TRUE)
  b <- d[unlist(lapply(drawn, function(k) which(d$g == k))), ]
  b$g <- d$g
  b
}

one <- function(i) {
  fit <- fastglmm(y ~ x + (1 | g), resample(d, i), family = binomial(), max_cores = 1)
  fixef(fit)
}
```

On Linux and macOS, `mclapply` forks the R process, and the workers see `d` and the functions:

```r
betas <- parallel::mclapply(1:5000, one, mc.cores = 8)
apply(do.call(rbind, betas), 2, sd)  # bootstrap standard errors
```

On Windows, `parLapply` starts new R processes, which need the package, the data and the functions:

```r
cl <- parallel::makeCluster(8)
parallel::clusterEvalQ(cl, library(fastglmm))
parallel::clusterExport(cl, c("d", "resample"))
betas <- parallel::parLapply(cl, 1:5000, one)
parallel::stopCluster(cl)
apply(do.call(rbind, betas), 2, sd)
```

## Memory

A fit keeps its training data. Return only the numbers you need from each worker, as `one` does above, not the fit. Each worker needs the memory of one fit.

## Cores

`max_cores` acts only on fits by adaptive quadrature (`nagq` in Python, `nAGQ` in R, above 1); every other fit, and every survey-weighted fit, uses one core. With as many workers as cores, `max_cores = 1` is the plain choice. Leaving the default gives the same results.
