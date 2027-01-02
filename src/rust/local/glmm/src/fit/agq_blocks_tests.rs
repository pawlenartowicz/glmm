//! AGQ fits evaluated by blocks of clusters (`glmm::agq_blocks`): the same
//! answer as the whole data evaluated at once, the same bits on every number
//! of cores, and no row order, reused workspace or odd cluster changes it.

use super::{build_workspace, fit_on, FitKind, FitWorkspace, NonZeroUsize};
use crate::fit::common_tests::{
    assert_abs, assert_dev_close, assert_no_se, assert_within_se_own, lcg, NO_SE_REL,
};
use crate::glmm::agq_blocks::ONE_BLOCK_ROWS;
use crate::glmm::GlmmWorkspace;
use crate::{
    BinomialLink, Data, Family, Fit, FitOptions, GammaLink, GroupIds, ModelSpec, NegBinomialLink,
    ReStructure, WaldSe,
};

const LOGIT: Family = Family::Binomial {
    link: BinomialLink::Logit,
};
const GAMMA_LOG: Family = Family::Gamma {
    link: GammaLink::Log,
};
const NB_LOG: Family = Family::NegativeBinomial {
    link: NegBinomialLink::Log,
};

#[derive(Clone)]
struct Case {
    what: &'static str,
    model: ModelSpec,
    nagq: u8,
    p: usize,
    x: Vec<f64>,
    y: Vec<f64>,
    ids: Vec<u32>,
    w: Option<Vec<f64>>,
    offset: Option<Vec<f64>>,
}

fn uniform(st: &mut u64) -> f64 {
    0.5 * (lcg(st) + 1.0)
}

/// Rows sorted by cluster: `sizes[c]` rows of cluster `c`, `q` correlated
/// random coefficients on the first `q` of `p` columns, the response drawn
/// from the family (Gamma with shape 3, NB with θ = 3).
fn case(
    what: &'static str,
    family: Family,
    q: usize,
    p: usize,
    nagq: u8,
    sizes: &[usize],
    seed: u64,
) -> Case {
    let mut st = seed;
    let (mut x, mut y, mut ids) = (vec![], vec![], vec![]);
    for (c, &m) in sizes.iter().enumerate() {
        let z: f64 = (0..4).map(|_| lcg(&mut st)).sum::<f64>() * 0.8;
        let u: Vec<f64> = (0..q)
            .map(|_| 0.3 * z + 0.5 * (0..3).map(|_| lcg(&mut st)).sum::<f64>())
            .collect();
        for _ in 0..m {
            let row: Vec<f64> = (0..p)
                .map(|j| if j == 0 { 1.0 } else { lcg(&mut st) })
                .collect();
            let eta = 0.3
                + row.iter().skip(1).map(|v| 0.6 * v).sum::<f64>()
                + (0..q).map(|j| u[j] * row[j]).sum::<f64>();
            let gamma3 = -(0..3).map(|_| uniform(&mut st).ln()).sum::<f64>() / 3.0;
            let poisson = |mean: f64, st: &mut u64| {
                let (mut k, mut prod) = (0.0, uniform(st));
                while prod > (-mean).exp() {
                    k += 1.0;
                    prod *= uniform(st);
                }
                k
            };
            y.push(match family {
                Family::Gamma { .. } => eta.exp() * gamma3,
                Family::NegativeBinomial { .. } => poisson(eta.exp() * gamma3, &mut st),
                _ => f64::from(uniform(&mut st) < 1.0 / (1.0 + (-eta).exp())),
            });
            x.extend(row);
            ids.push(c as u32);
        }
    }
    Case {
        what,
        model: ModelSpec::mixed(family, ReStructure::intercept().slopes(1..q as u32)),
        nagq,
        p,
        x,
        y,
        ids,
        w: None,
        offset: None,
    }
}

/// 40 clusters of 24, 30 and 36 rows: more blocks than any core count tested.
fn sizes() -> Vec<usize> {
    (0..40).map(|c| 24 + 6 * (c % 3)).collect()
}

/// The exact-gradient search, the free Gamma dispersion, NB's θ with a
/// random slope, and the widest block AGQ takes.
fn cases() -> Vec<Case> {
    vec![
        case("logit q1", LOGIT, 1, 2, 7, &sizes(), 11),
        case("gamma q1", GAMMA_LOG, 1, 2, 7, &sizes(), 12),
        case("nb q2", NB_LOG, 2, 2, 5, &sizes(), 13),
        case("logit q3", LOGIT, 3, 3, 3, &sizes(), 14),
    ]
}

impl Case {
    fn n(&self) -> usize {
        self.y.len()
    }

    /// Prior weights and an offset, neither constant within a cluster. On the
    /// binomial the weights are trial counts and the response a proportion.
    fn weighted(mut self) -> Case {
        let mut st = 99;
        let w: Vec<f64> = (0..self.n())
            .map(|_| 1.0 + (3.0 * uniform(&mut st)).floor())
            .collect();
        if matches!(self.model.family, Family::Binomial { .. }) {
            for (y, w) in self.y.iter_mut().zip(&w) {
                *y = (*y * (w - 1.0) + f64::from(uniform(&mut st) < 0.5)) / w;
            }
        }
        self.w = Some(w);
        self.offset = Some((0..self.n()).map(|_| 0.4 * lcg(&mut st)).collect());
        self
    }

    /// The same rows in the order `perm`.
    fn permuted(&self, perm: &[usize]) -> Case {
        let pick = |v: &[f64]| perm.iter().map(|&i| v[i]).collect::<Vec<f64>>();
        Case {
            x: perm
                .iter()
                .flat_map(|&i| self.x[i * self.p..(i + 1) * self.p].to_vec())
                .collect(),
            y: pick(&self.y),
            ids: perm.iter().map(|&i| self.ids[i]).collect(),
            w: self.w.as_deref().map(pick),
            offset: self.offset.as_deref().map(pick),
            ..self.clone()
        }
    }

    /// Every cluster spread over the whole data.
    fn interleave(&self) -> Vec<usize> {
        let n = self.n();
        let step = (n / 3..n)
            .find(|s| gcd(*s, n) == 1)
            .expect("n − 1 is coprime to n");
        (0..n).map(|t| t * step % n).collect()
    }

    fn data(&self) -> Data<'_> {
        let mut d = Data::new(&self.x, &self.y, self.n(), self.p);
        if let Some(w) = &self.w {
            d = d.weights(w);
        }
        if let Some(o) = &self.offset {
            d = d.offset(o);
        }
        d
    }

    fn opts(&self, max_cores: usize) -> FitOptions {
        FitOptions {
            nagq: self.nagq,
            max_cores: NonZeroUsize::new(max_cores),
            condvar: true,
            ..FitOptions::default()
        }
    }

    fn workspace(&self, opts: &FitOptions) -> FitWorkspace {
        let ids = GroupIds {
            primary: self.ids.clone(),
            extra: vec![],
        };
        build_workspace(&self.model, &ids, self.n(), self.p, opts)
    }

    /// The fit, converged or not.
    fn try_fit(&self, ws: &mut FitWorkspace, opts: &FitOptions) -> Fit {
        let data = self.data();
        fit_on(ws, &data, None, opts)
            .unwrap()
            .into_fit(&data, &self.model, opts)
    }

    fn fit(&self, ws: &mut FitWorkspace, opts: &FitOptions) -> Fit {
        let fit = self.try_fit(ws, opts);
        assert!(fit.converged(), "{}: not converged", self.what);
        fit
    }
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

fn glmm(ws: &mut FitWorkspace) -> &mut GlmmWorkspace {
    match &mut ws.kind {
        FitKind::Glmm { ws } => ws,
        FitKind::GlmmNb { ws } => ws,
        _ => panic!("a GLMM workspace"),
    }
}

/// The fit on the whole data at once: the workspace is told its rows are
/// already split, into no blocks.
fn whole_fit(c: &Case, opts: &FitOptions) -> Fit {
    let mut ws = c.workspace(opts);
    glmm(&mut ws).agq_blocks_n = c.n();
    let fit = c.fit(&mut ws, opts);
    assert!(glmm(&mut ws).agq_blocks.is_none());
    fit
}

fn block_fit(c: &Case, opts: &FitOptions) -> Fit {
    let mut ws = c.workspace(opts);
    let fit = c.fit(&mut ws, opts);
    assert!(glmm(&mut ws).agq_blocks.is_some(), "{}: one block", c.what);
    fit
}

/// Two fits of one model reached the same answer: DEVIANCE, and SEARCH for
/// glmm against glmm. `row[i]` is `b`'s row of `a`'s row `i`.
fn assert_same_answer(a: &Fit, b: &Fit, row: &[usize], what: &str) {
    assert_dev_close(a.deviance(), b.deviance(), what);
    assert_within_se_own(a.beta(), b.beta(), b.se(), what);
    assert_no_se(a.se(), b.se(), what);
    let ((a_sd, a_corr), (b_sd, b_corr)) = (a.stddev_corr(0), b.stddev_corr(0));
    assert_no_se(&a_sd, &b_sd, what);
    assert_abs(&a_corr.concat(), &b_corr.concat(), NO_SE_REL, what);
    // `WaldSe::Rx` has none.
    if b.stddev_se(0).iter().any(|v| !v.is_nan()) {
        assert_no_se(&a.stddev_se(0), &b.stddev_se(0), what);
    }
    let q = a.n_re(0);
    // The diagonal of a column-major vech.
    let diag: Vec<usize> = (0..q).map(|d| d * q - d * (d + 1) / 2 + d).collect();
    let sd: Vec<f64> = b
        .condvar(0)
        .chunks(q * (q + 1) / 2)
        .flat_map(|v| diag.iter().map(|&d| v[d].sqrt()))
        .collect();
    assert_within_se_own(a.ranef(0), b.ranef(0), &sd, what);
    let fitted: Vec<f64> = row.iter().map(|&i| b.fitted()[i]).collect();
    assert_no_se(a.fitted(), &fitted, what);
}

#[test]
fn agq_blocks_match_whole_data() {
    for c in cases() {
        for wald_se in [WaldSe::Hessian, WaldSe::Rx] {
            let opts = FitOptions {
                wald_se,
                ..c.opts(1)
            };
            let (blocks, whole) = (block_fit(&c, &opts), whole_fit(&c, &opts));
            let same: Vec<usize> = (0..c.n()).collect();
            assert_same_answer(&blocks, &whole, &same, &format!("{} {wald_se:?}", c.what));
        }
    }
}

/// Every number a fit reports, as bits.
fn bits(f: &Fit) -> Vec<u64> {
    let mut v = vec![f.deviance(), f.dispersion(), f.n_eval() as f64];
    for part in [
        f.beta(),
        f.se(),
        f.vcov(),
        &f.varcorr(0),
        &f.stddev_se(0),
        f.ranef(0),
        f.condvar(0),
        f.fitted(),
    ] {
        v.extend_from_slice(part);
    }
    v.into_iter().map(f64::to_bits).collect()
}

#[test]
fn agq_blocks_same_bits_at_every_core_count() {
    let available = if cfg!(all(feature = "parallel", not(target_arch = "wasm32"))) {
        std::thread::available_parallelism().map_or(1, NonZeroUsize::get)
    } else {
        1
    };
    for c in cases() {
        // Unsorted rows go through the blocks' own copy.
        let c = c.permuted(&c.interleave());
        for wald_se in [WaldSe::Hessian, WaldSe::Rx] {
            for condvar in [true, false] {
                let fit = |max_cores: usize| {
                    let opts = FitOptions {
                        wald_se,
                        condvar,
                        ..c.opts(max_cores)
                    };
                    let f = block_fit(&c, &opts);
                    assert_eq!(f.diagnostics().cores_used, max_cores.min(available));
                    bits(&f)
                };
                let serial = fit(1);
                for max_cores in [2, 3] {
                    assert!(
                        fit(max_cores) == serial,
                        "{} {wald_se:?} condvar {condvar}: {max_cores} cores moved the fit",
                        c.what
                    );
                }
            }
        }
    }
}

/// The same data sorted by cluster and interleaved, with weights and an
/// offset. The last design's two covariates are nearly collinear, so its SE
/// pass runs on a whitened X, on Gamma weights `wᵢ/φ̂`: each row input the
/// blocks copy is replaced at least once.
#[test]
fn agq_blocks_unsorted_rows_match_sorted() {
    let mut collinear = case("gamma collinear", GAMMA_LOG, 1, 3, 5, &sizes(), 15);
    let mut st = 7;
    for row in collinear.x.chunks_mut(3) {
        row[2] = row[1] + 0.02 * lcg(&mut st);
    }
    for c in cases().into_iter().chain([collinear]) {
        let sorted = c.weighted();
        let perm = sorted.interleave();
        let mixed = sorted.permuted(&perm);
        let opts = sorted.opts(2);
        let (a, b) = (block_fit(&mixed, &opts), block_fit(&sorted, &opts));
        assert_same_answer(&a, &b, &perm, sorted.what);
        if sorted.what == "gamma collinear" {
            let mut ws = mixed.workspace(&opts);
            mixed.fit(&mut ws, &opts);
            let pivot = glmm(&mut ws).inference.pivot;
            assert!(pivot < crate::lmm::GRAM_PIVOT_MIN, "X not whitened");
        }
    }
}

/// At most [`ONE_BLOCK_ROWS`] rows are never split, even past a cluster that
/// closes a block, and such a fit asks for no thread.
#[test]
fn agq_one_block_is_unchanged() {
    // 276 rows: the last cluster closes the only block.
    let mut late = [8; 8];
    late[7] = 220;
    for sizes in [[ONE_BLOCK_ROWS / 8; 8], late] {
        let c = case("logit q1", LOGIT, 1, 2, 7, &sizes, 21);
        let mut ws = c.workspace(&c.opts(3));
        let fit = c.fit(&mut ws, &c.opts(3));
        assert_eq!(fit.diagnostics().cores_used, 1);
        let ws = glmm(&mut ws);
        assert!(ws.agq_blocks.is_none(), "{} rows", c.n());
        #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
        assert!(ws.cores.pool.is_none());
    }
}

/// The first cluster has three quarters of the rows, so it is a block alone.
/// The block after it has a level without rows and a cluster of one row. The
/// rows are interleaved, so the blocks run on their own copy.
#[test]
fn agq_blocks_one_huge_cluster() {
    let mut sizes = vec![6; 60];
    sizes[0] = 1100;
    sizes[30] = 0;
    sizes[31] = 1;
    for family in [LOGIT, GAMMA_LOG] {
        let c = case("huge cluster", family, 1, 2, 7, &sizes, 31);
        let perm = c.interleave();
        let mixed = c.permuted(&perm);
        let (blocks, whole) = (block_fit(&mixed, &c.opts(2)), whole_fit(&c, &c.opts(1)));
        assert_same_answer(&blocks, &whole, &perm, c.what);
    }
}

/// A second fit on a reused workspace, with another response, other weights
/// and another offset, has the bits of the same fit on a fresh one.
#[test]
fn agq_blocks_refit_takes_the_new_rows() {
    for c in cases() {
        let c = c.permuted(&c.interleave());
        let opts = c.opts(2);
        let first = c.clone().weighted();
        let mut second = first.clone();
        second.y.reverse();
        second.x.reverse();
        for row in second.x.chunks_mut(c.p) {
            row.reverse();
        }
        second.w.as_mut().unwrap().reverse();
        second.offset.as_mut().unwrap().rotate_left(5);
        let mut ws = first.workspace(&opts);
        first.fit(&mut ws, &opts);
        let again = second.fit(&mut ws, &opts);
        assert!(
            bits(&again) == bits(&block_fit(&second, &opts)),
            "{}: the refit read the first fit's rows",
            c.what
        );
    }
}

/// A failed fit leaves nothing in the blocks: the next fit on its workspace
/// has the bits of the same fit on a fresh one.
#[test]
fn agq_blocks_fit_after_a_failed_fit() {
    for c in cases() {
        let c = c.permuted(&c.interleave()).weighted();
        let mut bad = c.clone();
        bad.offset.as_mut().unwrap()[7] = f64::NAN;
        for max_cores in [1, 3] {
            let opts = c.opts(max_cores);
            let mut ws = c.workspace(&opts);
            assert!(!bad.try_fit(&mut ws, &opts).converged(), "{}", c.what);
            assert!(
                bits(&c.fit(&mut ws, &opts)) == bits(&block_fit(&c, &opts)),
                "{} on {max_cores} cores: the failed fit moved the next one",
                c.what
            );
        }
    }
}

/// Every evaluation of a fit by blocks counts once in the PIRLS histogram.
#[cfg(feature = "counters")]
#[test]
fn agq_blocks_count_one_solve_per_evaluation() {
    for c in cases() {
        let fit = block_fit(&c, &c.opts(1));
        let k = fit.counters();
        assert!(k.agq_evals > 0, "{}", c.what);
        assert_eq!(
            k.pirls_hist[0], 0,
            "{}: an evaluation lost its count",
            c.what
        );
        assert_eq!(
            k.agq_node_evals,
            u64::from(k.agq_evals) * 40 * u64::from(c.nagq).pow(fit.n_re(0) as u32),
            "{}",
            c.what
        );
    }
}
