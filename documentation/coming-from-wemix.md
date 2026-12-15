# Coming from WeMix

`fastglmm` (R) and `glmm` (Python) fit the models that WeMix's `mix()` fits: Gaussian (identity link) at any number of levels, and binomial (logit link, 0/1 response) and Poisson (log link) at two or three levels, as in WeMix. Each level above the rows is one grouping factor, nested in the next. Every level can have a random intercept and random slopes, correlated within a level, and every level has a sampling weight. They maximize the same objective, the pseudo-likelihood of Rabe-Hesketh and Skrondal (2006), so a model fitted by both packages gives the same estimates, up to the precision of each search, except in the cases listed in [Where WeMix gives other estimates](#where-wemix-gives-other-estimates). The standard errors are the sandwich `I⁻¹ J I⁻¹` over all parameters. On binomial and Poisson fits WeMix computes the same sandwich. On Gaussian fits it does not, so its standard errors differ a little; see [Standard errors](#standard-errors).

Rabe-Hesketh, S. & Skrondal, A. (2006). Multilevel modelling of complex survey data. *Journal of the Royal Statistical Society A* 169(4), 805–827.

The examples on this page use this data: 40 schools with 15 students each, a student weight `w_student` and a school weight `w_school`.

```r
set.seed(1)
school <- rep(1:40, each = 15)
x <- rnorm(600)
y <- rbinom(600, 1, plogis(-0.3 + 0.6 * x + rnorm(40, sd = 0.7)[school]))
w_school <- runif(40, 1, 4)[school]
w_student <- w_school * runif(600, 1, 3)
d <- data.frame(y, x, school = factor(school), w_student, w_school)
```

## The call

```r
library(WeMix)
m_wemix <- mix(y ~ x + (1 | school), data = d, weights = c("w_student", "w_school"),
               cWeights = FALSE, family = binomial(), nQuad = 13)

library(fastglmm)
m <- fastglmm(y ~ x + (1 | school), data = d, survey_weights = c("w_student", "w_school"),
              cWeights = FALSE, family = binomial(), nAGQ = 13)
```

In Python, with `df` the same data as a pandas DataFrame:

```python
import glmm

m = glmm.fit(df, "y ~ x + (1 | school)", family="binomial", nagq=13,
             survey_weights=("w_student", "w_school"), conditional_weights=False)
```

The arguments:

| WeMix | fastglmm (R) | glmm (Python) |
|---|---|---|
| `weights = c("w1", "w2", "w3")` | `survey_weights = c("w1", "w2", "w3")` | `survey_weights=("w1", "w2", "w3")` |
| `cWeights` | `cWeights` | `conditional_weights` |
| none: WeMix uses the weights as given | `survey_scaling = "none"`, the default ([Rescaling the weights](#rescaling-the-weights)) | `survey_scaling="none"` |
| `nQuad = 13` (the default) | `nAGQ = 13`; the default on a binomial or Poisson survey fit is 25 nodes, so pass 13 to match WeMix | `nagq=13` |
| `family = NULL` (a linear model) | `family = gaussian()`, the default | `family="gaussian"`, the default |
| `center_group`, `center_grand` | none; center the columns before the call ([Centering](#centering)) | none |
| `max_iteration`, `acc0`, `keepAdapting`, `fast`, `run`, `verbose` | none | none |
| `start` | `start` exists, but a survey fit takes no start values: it is an error | the same |

- `survey_weights` is one column name of `data` per level, the level-1 (student) weight first and the top level last. It takes column names only, not numbers. It is not `weights`: in fastglmm, as in lme4, `weights` holds precision weights or binomial trial counts, as one column name or as numbers. The two cannot be combined in one fit. Two or more names given to `weights`, as WeMix's `weights` takes them, are an error that points to `survey_weights`.
- In R, a WeMix argument that fastglmm does not have is an error that says what to do instead: `nQuad` says to use `nAGQ`, `center_group` and `center_grand` say to center the column before the call, and `max_iteration`, `acc0`, `keepAdapting`, `fast` and `run` say to remove them. `verbose` is an error too: fastglmm has no progress output.
- The column of each level above the rows must hold the same value on every row of a unit of that level (a class, a school). A fit that finds two values names the unit by its label.
- `cWeights = FALSE` means every column holds unconditional weights: `w_ij` for student `i` in school `j`, and `w_j` for the school. `cWeights = TRUE` means each column below the top holds the weights conditional on the level above, `w_i|j = w_ij / w_j`; fastglmm then uses `w_i|j · w_j`. At three levels, with student `i` in class `j` in school `k`, it multiplies from the top: the class weight `w_j = w_j|k · w_k` first, then the student weight `w_i = w_i|j · w_j`. Both calls give the same fit.
- A weight of 0 or below is an error that names the row. WeMix drops such rows with a warning. To match WeMix, drop those rows before the call.
- `subset` and `na.action` drop a row from every weight column together with the rest of the row. In Python, a row with a missing weight is dropped as a row with a missing value in a formula column.
- A survey fit is always maximum likelihood. On a Gaussian model `REML = TRUE` is an error.

## Three levels and more

At three levels, give one weight column per level, lowest first. The examples use this data: 30 schools with 3 classes each and 20 students per class, with unconditional weights at each level.

```r
set.seed(2)
school <- rep(1:30, each = 60)
class <- rep(1:90, each = 20)  # class labels unique across schools
x <- rnorm(1800)
y <- rbinom(1800, 1, plogis(-0.3 + 0.6 * x + rnorm(30, sd = 0.6)[school] + rnorm(90, sd = 0.4)[class]))
w_school <- runif(30, 1, 4)[school]
w_class <- w_school * runif(90, 1, 2)[class]
w_student <- w_class * runif(1800, 1, 3)
d3 <- data.frame(y, x, school = factor(school), class = factor(class), w_student, w_class, w_school)

m3 <- fastglmm(y ~ x + (1 | school/class), data = d3, family = binomial(), nAGQ = 13,
               survey_weights = c("w_student", "w_class", "w_school"))
```

In Python, with `df3` the same data:

```python
m3 = glmm.fit(df3, "y ~ x + (1 | school/class)", family="binomial", nagq=13,
              survey_weights=("w_student", "w_class", "w_school"))
```

- WeMix writes each level as its own grouping, `(1 | class) + (1 | school)`. fastglmm takes that spelling too, when the class labels are unique across schools. When they repeat (class `1` in every school), write `(1 | school/class)`. The spellings are in [Three-level models](formula.md#three-level-models).
- Which grouping is which level comes from the data, not from the order of the terms: a grouping whose every unit lies inside one unit of another grouping is the lower level. Groupings that are not nested in each other (crossed), or that group the rows the same way, are an error.
- A random slope can be at any level: `(1 + x | class) + (1 | school)` has it at the class level, as in WeMix, and `(x | school/class)` at both levels.
- A Gaussian model takes any number of levels. Four levels, students in classes in schools in districts, with `d4` (`df4` in Python) holding one weight column per level:

```r
m4 <- fastglmm(y ~ x + (1 | district/school/class), data = d4,
               survey_weights = c("w_student", "w_class", "w_school", "w_district"))
```

```python
m4 = glmm.fit(df4, "y ~ x + (1 | district/school/class)",
              survey_weights=("w_student", "w_class", "w_school", "w_district"))
```

- A binomial or Poisson model takes at most three levels (two grouping factors), as in WeMix.
- On a binomial or Poisson model, `nAGQ` above 1 takes at most 3 random effects over all levels: `(1 + x | class) + (1 | school)` has 3. With more it is an error; use `nAGQ = 1`. The default `nAGQ = NULL` fits such a model with the Laplace approximation and a warning. A Gaussian survey fit has nothing to approximate and does not read `nAGQ`.
- The column order is the only guard against swapped columns. A swap usually breaks the rule that a column is the same on every row of its unit, and the error names the level. There is one exception. When whole classes are sampled, every student in a class has the same conditional weight. Then the student column is the same on every row of a class too, so swapped student and class columns pass the check and fit a different model. The summary's `Weights` line shows which column was read at which level.

## The results

| WeMix | fastglmm |
|---|---|
| `summary(m)` | `summary(m)` |
| `m$coef` | `fixef(m)` |
| `m$SE`, `m$cov_mat` | `sqrt(diag(vcov(m)))`, `vcov(m)` |
| `m$vars` | `VarCorr(m)` |
| `m$var_theta` | `m$survey$vcov` (all parameters) |
| `m$lnl` | `logLik(m)` |
| `m$ranefs`, `m$ranefMat` | `ranef(m)` |
| `m$ICC` (Gaussian only) | `icc(m)` |
| `waldTest(m, "beta")` | `anova(m)`, or `contrast_test(m, L)` with one row of `L` per coefficient |
| `waldTest(m, "Lambda")` | `contrast_test(m, L)` with one column of `L` per row of `m$survey$vcov` |

In WeMix 4.0.3, `waldTest(m, "Lambda")` fails on binomial and Poisson fits, and `waldTest(m, "beta")` there needs `coefs`.

```r
summary(m)
fixef(m)
sqrt(diag(vcov(m)))
VarCorr(m)
m$survey$vcov
logLik(m)
anova(m)
contrast_test(m, diag(2))
```

The summary prints the line `Survey-weighted fit (pseudo-likelihood), 2 levels` under the title, with the number of levels of the fit. The next line names the weight column of each level and the grouping it belongs to. For `m3`, fitted with `(1 | school/class)`, it is `Weights: w_student (rows), w_class (school:class), w_school (school)`. The line ends with `, conditional` when `cWeights = TRUE`. Under `survey_scaling` it ends with `, rows scaled to school size` (with the name of the lowest grouping) or `, rows scaled to effective size`.

The method line names the Laplace approximation or adaptive quadrature with the `nAGQ` that ran, so a binomial or Poisson fit that left `nAGQ` at its default shows `nAGQ = 25` (or `Laplace Approximation` with more than 3 random effects over all levels). The coefficient table is titled `Fixed effects (SE: sandwich (CR1)):` and gives z tests: a survey fit has no degrees of freedom. The random-effects table has a `Std.Error` column with the standard errors of the variances. `m$se_type` is `"robust"`.

`m$survey` is a list of `n_groups`, `levels`, `sum_weights` (the sum of the level-1 weights, after the scaling of `survey_scaling`), `scaling` (the `survey_scaling` value), `vcov`, `estimate` (the estimate of each parameter of `vcov`, variances and covariances on the variance scale) and `variance` (whether each parameter is a variance). `vcov` is the sandwich covariance of all parameters: the coefficients, the random-effect variances and covariances, and on a Gaussian model the residual variance.

The rows and columns of `vcov` are named as follows: a coefficient by its name, a variance `<grouping>.<term>` (for example `school.(Intercept)`, as WeMix names variances on a Gaussian fit), a covariance `<grouping>.<term>.<term>` with the earlier term first (`school.(Intercept).x`) and the residual variance `Residual`. WeMix names a Gaussian covariance with the later term first (`school.x.(Intercept)`), and on binomial and Poisson fits it writes colons (`school:(Intercept)`, `school:(Intercept):x`); fastglmm uses the dot and the earlier term first on every family. WeMix reports its covariances in two parts, `cov_mat` (the coefficients) and `var_theta` (the variances).

`n_groups` is a named integer vector with the number of units of each grouping factor, in the order of the formula: `c(school = 30, "school:class" = 90)` for `m3`, and `c(school = 40)` at two levels. `levels` names the grouping of each level above the rows, lowest first: `c("school:class", "school")` for `m3`. The sandwich is clustered at the top level, so its `n` is the top level's count. In Python, `m.survey` is a dict with the same entries, `n_groups` a dict (`{"school": 30, "school:class": 90}`), `levels` a list, `vcov` and `estimate` numpy arrays and `names` its parameter names.

On a survey fit `icc(m)` gives the adjusted ICC only for a Gaussian or binomial model with a random intercept and no random slope. The unadjusted ICC is `NaN` (`nan` in Python). Its divisor holds the fixed-effect variance, and that variance does not use the survey weights. With random slopes, or on a Poisson model, `icc(m)` is an error. There the ICC would need the same unweighted variance, or a refit of the null model without the survey weights. On a Gaussian model, at any number of levels, the `adjusted` value equals WeMix's `m$ICC`: both sum the random-effect variances of all levels. WeMix gives no ICC on binomial and Poisson fits (`m$ICC` is empty). The summary shows no R-squared: the line under the number of observations gives the adjusted ICC where `icc(m)` gives it, and the next line says `R2 is not shown on survey-weighted fits`.

`logLik(m)` is the pseudo-log-likelihood, with the full log-densities, and prints as `'pseudo log Lik.'`. `AIC(m)` and `BIC(m)` are `NA` (`m.aic` and `m.bic` are `nan` in Python): a pseudo-likelihood has no information criterion.

## Wald tests

WeMix's `waldTest(m, type = "beta", coefs, hypothesis)` tests the named coefficients against the values in `hypothesis`. fastglmm's `contrast_test(m, L, rhs)` tests `L beta = rhs`, with one row of `L` per tested combination. A row of `L` can be one coefficient (a 1 in its column, 0 elsewhere), as in WeMix, or any combination of coefficients, such as the difference of two. Both tests use the sandwich covariance and give a chi-squared statistic on the rank of `L`.

WeMix's `waldTest(m, type = "Lambda", coefs, hypothesis)` tests the variance parameters. In fastglmm, give `L` one column per row of `m$survey$vcov` instead: the coefficients, the random-effect variances and covariances, and the residual variance. Then `contrast_test(m, L, rhs)` tests those parameters, at the estimates in `m$survey$estimate`, with the same sandwich covariance. `L` can mix coefficients and variance parameters in one test. There are two limits. First, a hypothesis that puts a variance at 0 or below is an error. A variance of 0 is on the edge of its range, and the chi-squared test does not hold there. This covers a variance that the rows of `L` fix at 0 or below, and a sum of variances tested against 0 or below. Second, a parameter the fit held fixed (a variance at 0, whose row of `m$survey$vcov` is `NaN`) gives an `NA` row with a note (`nan` in Python).

fastglmm tests the variances and covariances on the variance scale, in the units of the data, which is the scale of `m$survey$vcov`. WeMix 4.0.3's `Lambda` test on a Gaussian fit takes its estimates from `theta`, each random-effect SD divided by the residual SD, but its covariance `var_theta` is on the variance scale. Its statistic mixes the two scales, so it does not match fastglmm's test.

```r
# waldTest(m, type = "beta", coefs = "x", hypothesis = 0.5)
b <- fixef(m)
L <- rbind(as.numeric(names(b) == "x"))
contrast_test(m, L, rhs = 0.5)
```

## Standard errors

fastglmm's standard errors come from one sandwich over all parameters together: the coefficients, the random-effect variances and covariances, and on a Gaussian model the residual variance. WeMix 4.0.3 does the same on binomial and Poisson fits. On Gaussian fits it treats the coefficients and the variances as uncorrelated: it computes the coefficients' standard errors with the variances held fixed, and the variances' standard errors with the coefficients held fixed. Its vignette ("Weighted_Linear_Mixed_Effects_Models") says so: "These variance terms have their variance estimated assuming that they are uncorrelated with the β terms". So on a Gaussian model the two packages give the same estimates but slightly different standard errors. At three levels and more WeMix also computes the variances' standard errors one level at a time, each level's variance parameters together with the residual variance, with no covariances between levels. fastglmm keeps those covariances. Both packages cluster the sandwich at the top level.

The difference is small on random-intercept models. It is largest on random-slope models, where the slope's standard error and the slope's variance are linked. On the sleepstudy data, WeMix's standard error for the `Days` slope is about 6% smaller than fastglmm's. These are the differences on the four Gaussian test data sets, WeMix 4.0.3 against fastglmm (a negative number means WeMix is smaller):

| Test data set | Model | Coefficient SEs | Variance SEs |
|---|---|---|---|
| sleepstudy, random intercept | `Reaction ~ Days + (1 \| Subject)` | within 0.05% | intercept variance +0.23%, residual +0.03% |
| sleepstudy, random slope | `Reaction ~ Days + (1 + Days \| Subject)` | intercept +2.0%, `Days` −6.4% | from −3.6% (the covariance) to +1.0% |
| simulated, random intercept | `y ~ x + (1 \| g)` | within 0.07% | within 0.17% |
| simulated, random slope | `y ~ x + (1 + x \| g)` | intercept −0.11%, `x` −0.95% | from −0.66% (the covariance) to +0.11% |

On binomial and Poisson fits WeMix 4.0.3 has a smaller difference of its own. When a random-effect variance is below 1, it computes the curvature of the pseudo-likelihood at a point slightly off the estimates, not at the estimates themselves. On the two binomial and Poisson random-intercept test data sets this makes its standard error of the intercept variance about 0.1% larger than fastglmm's; the coefficient SEs agree within 0.03%. WeMix's development version 4.0.4 computes it at the estimates, and on these two data sets its standard error of the intercept variance then agrees with fastglmm's within 0.001%.

## Where WeMix gives other estimates

On Gaussian models WeMix and fastglmm give the same estimates at two, three and four levels. On binomial and Poisson models four things can make WeMix's estimates differ from fastglmm's.

- **The number of nodes.** WeMix's default is `nQuad = 13`, adaptive quadrature with 13 nodes. fastglmm's default on a binomial or Poisson survey fit is 25 nodes, with at most 3 random effects over all levels, and the Laplace approximation above that. A WeMix call that left `nQuad` out needs `nAGQ = 13` in fastglmm to fit the same objective. See [Troubleshooting](troubleshooting.md#a-survey-binomial-or-poisson-fit-with-large-random-effect-sds) for when the number of nodes matters.
- **The row weight at three levels.** WeMix 4.0.3 uses a wrong row weight in its three-level binomial and Poisson fits when `nQuad` is above 1 and `cWeights = FALSE`, which are both its defaults. It turns the unconditional columns into conditional ones from the top down, so a row gets the weight `w1·w3/w2` instead of `w1/w2` (with `w1`, `w2` and `w3` the student, class and school weights). Its estimates then differ from fastglmm's, and they change when all weights are multiplied by the same number, which should change nothing. On one test data set the class variance was 1.08 in WeMix and 0.70 in fastglmm, and multiplying all weights by 10 moved WeMix's to 6.0. To get the right fit from WeMix, pass the conditional columns (`w1/w2`, `w2/w3` and `w3`) with `cWeights = TRUE`: WeMix then fits the same objective as fastglmm. At `nQuad = 1` the row weight is not used, and two-level fits are not affected.
- **Large random-effect SDs.** With SDs of several units on the link scale, the 13-node objective can have more than one minimum, and the two searches start from different points: WeMix from an unweighted lme4 fit with every SD at least 0.001, fastglmm from its own unweighted fit. They can then stop at different points of the same objective. On one simulated three-level binomial data set they ended 4.9 deviance units apart, WeMix lower but not converged. Neither is reliable there: see [Troubleshooting](troubleshooting.md#a-survey-binomial-or-poisson-fit-with-large-random-effect-sds) for how to check a fit with more nodes.
- **Rounded weights at `nQuad = 1`.** WeMix's binomial fits at `nQuad = 1`, at two and three levels, round the level-1 weights to whole numbers. Its log-likelihood there comes from R's `binomial()$aic`, which reads the weights as trial counts. Its Newton search maximizes that rounded objective, and `m$lnl` reports it; `m$lnlf` is the pseudo-likelihood. With whole-number level-1 weights the two agree, and so they do on Poisson and Gaussian fits.

## Centering

WeMix's `center_group` and `center_grand` have no argument in fastglmm. Center the columns before the call, as WeMix does. WeMix subtracts means weighted by the level-1 weight column as you pass it (so the conditional weights when `cWeights = TRUE`), and it overwrites the variable. When both are given, it centers within groups first and on the grand mean second. Use one of these two lines:

```r
d$x <- d$x - ave(d$x * d$w_student, d$school, FUN = sum) / ave(d$w_student, d$school, FUN = sum)  # center_group = list("school" = ~ x)
d$x <- d$x - weighted.mean(d$x, d$w_student)  # center_grand = ~ x
```

In Python:

```python
w = df["w_student"]
df["x"] = df["x"] - (df["x"] * w).groupby(df["school"]).transform("sum") / w.groupby(df["school"]).transform("sum")  # center_group
df["x"] = df["x"] - (df["x"] * w).sum() / w.sum()  # center_grand
```

At three levels, center within the grouping that `center_group` names. When it names more than one, WeMix centers in the order of the list, so run the lines in that order:

```r
# center_group = list("class" = ~ x, "school" = ~ z)
d3$x <- d3$x - ave(d3$x * d3$w_student, d3$class, FUN = sum) / ave(d3$w_student, d3$class, FUN = sum)
d3$z <- d3$z - ave(d3$z * d3$w_student, d3$school, FUN = sum) / ave(d3$w_student, d3$school, FUN = sum)
```

```python
w = df3["w_student"]
df3["x"] = df3["x"] - (df3["x"] * w).groupby(df3["class"]).transform("sum") / w.groupby(df3["class"]).transform("sum")
df3["z"] = df3["z"] - (df3["z"] * w).groupby(df3["school"]).transform("sum") / w.groupby(df3["school"]).transform("sum")
```

When the class labels repeat across schools, group by both columns: `interaction(d3$school, d3$class)` in R, `groupby([df3["school"], df3["class"]])` in Python.

## Rescaling the weights

WeMix uses the weights as given. So does fastglmm by default, `survey_scaling = "none"`: to match WeMix, keep it. WeMix's vignette ("Introduction to Mixed Effects Models With WeMix") shows two ways to rescale the level-1 weights `w_ij` within each group, and leaves that step to the user. `survey_scaling` does both inside the fit. Rescaling `w_ij` or the conditional weights `w_i|j = w_ij / w_j` gives the same result, because `w_j` is the same within a group:

- `survey_scaling = "size"` is method A: within each group the conditional row weights are multiplied by one factor so that they sum to the number of rows in the group.
- `survey_scaling = "effective"` is method B: they sum to the group's effective sample size, `(Σ w_i|j)² / Σ w_i|j²`.

```r
m_a <- fastglmm(y ~ x + (1 | school), data = d, survey_weights = c("w_student", "w_school"),
                survey_scaling = "size", family = binomial(), nAGQ = 13)
```

```python
m_a = glmm.fit(df, "y ~ x + (1 | school)", family="binomial", nagq=13,
               survey_weights=("w_student", "w_school"), survey_scaling="size")
```

The scaling acts within each unit of the lowest grouping: the class at three levels. Only the level-1 weights are scaled; the weights of level 2 and above are used as given. Scaling weights that are already scaled changes nothing. These are Stata's `mixed` options `pwscale(size)` and `pwscale(effective)`. Stata offers them at two levels only; fastglmm takes them at any number of levels. Stata's third option, `pwscale(gk)`, is not offered.

## What fastglmm does not do

- Crossed groupings: the grouping factors of a survey fit must be nested, one level in the next.
- Binomial and Poisson models above three levels, as in WeMix.
- Weights given as numbers: `survey_weights` takes column names of `data` only.
- Families and links other than Gaussian identity, binomial logit and Poisson log, and a binomial response other than 0/1 (a `cbind()` response is refused).
- Likelihood-ratio tests: `anova(m, test = "LRT")` and `anova(m0, m1)` refuse a survey fit, because a ratio of pseudo-likelihoods is not chi-squared. `compare()` takes no `survey_weights`, so it never fits a survey model. Use the Wald tests of `anova(m)`.
- Type II tables (`anova(m, type = "II")`) on binomial and Poisson survey fits. A Gaussian survey fit's Type II table is a Wald test and is given.
- R-squared: `r2(m)` refuses a survey fit, because its variances count every sampled row once and so do not describe the population.
- Profile-likelihood intervals (`confint(m, method = "profile")`); `confint(m)` gives Wald intervals on the normal quantile.
- `simulate(m)`: a draw from the fitted model ignores how the rows were sampled.
- `nAGQ` above 1 on a binomial or Poisson model with more than 3 random effects over all levels: such a fit is an error.
