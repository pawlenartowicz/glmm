//! An AGQ fit evaluated by blocks of clusters, and the cores the blocks run on
//! (`FitOptions::max_cores`).
//!
//! The AGQ deviance is a sum of independent per-cluster integrals, so the
//! clusters split into blocks of consecutive clusters ([`BLOCK_ROWS`]). Each
//! block runs the whole evaluation on its own rows: the conditional modes
//! (`pirls::pirls_solve_blocked`, with its own stopping rule) and the node
//! sums. The split depends on the data alone and the block results are added
//! in block order, so a fit has the same bits on every number of cores, and
//! the serial and `wasm32` builds run the same blocks. A fit of one block has
//! no [`AgqBlocks`] and runs the kernels on the whole data.

use std::num::NonZeroUsize;
use std::ops::Range;

use faer::{Mat, MatRef};

use super::agq::{agq_deviance, agq_deviance_vec, agq_eligible, agq_len, ClusterRowIndex};
use super::agq_fast::row_buf_max;
use super::agq_gradient::{assemble, covers, solve_modes, AgqGradScratch};
use super::assembled::plan_row_blocks;
use super::derivative::{hyper_dual_hessian, DerivStatus, GlmmDualScratch, NLanes};
use super::workspace::{FitData, GlmmLayout, GlmmWorkspace, PirlsScratch};
use crate::counters::EvalCounters;
use crate::lmm::LmmGroupings;
use crate::Family;

/// A fit of at most this many rows is not split and runs on one core.
pub(crate) const ONE_BLOCK_ROWS: usize = 256;

/// A block closes at the first cluster that brings it to this many rows. A
/// cluster is never split. An evaluation ends with its last block, so with
/// larger blocks a fit of a few thousand rows waits for the slowest core.
const BLOCK_ROWS: usize = 64;

/// Where a workspace's AGQ evaluations get their threads from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    not(all(feature = "parallel", not(target_arch = "wasm32"))),
    allow(dead_code)
)]
enum Source {
    /// The calling thread, with no rayon call.
    #[default]
    Serial,
    /// The rayon pool the caller's thread is in, or the global one outside any.
    CallerPool,
    /// A pool of the workspace's own, of at most this many threads.
    Own(NonZeroUsize),
}

/// The cores of one workspace, with its own pool once a fit has needed it.
/// The default is serial, and so is every build without the `parallel`
/// feature and every `wasm32` one.
#[derive(Default)]
pub(crate) struct AgqCores {
    #[cfg_attr(
        not(all(feature = "parallel", not(target_arch = "wasm32"))),
        allow(dead_code)
    )]
    source: Source,
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    pub(crate) pool: Option<rayon::ThreadPool>,
}

impl AgqCores {
    fn from_source(source: Source) -> Self {
        AgqCores {
            source,
            #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
            pool: None,
        }
    }

    /// The loop tier's reading of `max_cores`: `None` is one core.
    pub(crate) fn new(max_cores: Option<NonZeroUsize>) -> Self {
        Self::from_source(match max_cores {
            Some(n) if n.get() > 1 => Source::Own(n),
            _ => Source::Serial,
        })
    }

    /// The stable door's reading of `max_cores: None`.
    pub(crate) fn caller_pool() -> Self {
        Self::from_source(Source::CallerPool)
    }

    /// How many threads [`Self::run`] may use, at least 1. The first call
    /// builds the workspace's own pool, of at most `blocks` threads. Where the
    /// threads cannot be made the fit runs on one core.
    #[cfg_attr(
        not(all(feature = "parallel", not(target_arch = "wasm32"))),
        allow(unused_variables)
    )]
    pub(crate) fn threads(&mut self, blocks: usize) -> usize {
        #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
        {
            if let Some(pool) = &self.pool {
                return pool.current_num_threads();
            }
            match self.source {
                Source::Serial => {}
                // Outside any pool this starts the global one, and rayon
                // panics when it cannot; it has no call that reports it.
                Source::CallerPool => {
                    return std::panic::catch_unwind(rayon::current_num_threads).unwrap_or(1)
                }
                Source::Own(max) => {
                    let n = std::thread::available_parallelism()
                        .map_or(1, |a| a.min(max).get())
                        .min(blocks);
                    if n > 1 {
                        self.pool = rayon::ThreadPoolBuilder::new().num_threads(n).build().ok();
                    }
                    if self.pool.is_some() {
                        return n;
                    }
                    self.source = Source::Serial;
                }
            }
        }
        1
    }

    /// Run `f` in the workspace's own pool when it has one, else on this
    /// thread, where rayon calls inside `f` go to the caller's pool.
    #[cfg_attr(
        not(all(feature = "parallel", not(target_arch = "wasm32"))),
        allow(dead_code)
    )]
    pub(crate) fn run<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
        if let Some(pool) = &self.pool {
            return pool.install(f);
        }
        f()
    }
}

/// One block's fixed part: its place in the fit and its cut of the model.
struct Cut {
    /// Its rows in cluster order, and its clusters.
    rows: Range<usize>,
    clusters: Range<usize>,
    /// The model's groupings with this block's cluster count.
    groupings: LmmGroupings,
    /// Cluster ids counted from the block's first cluster.
    ids: Vec<u32>,
    idx: ClusterRowIndex,
}

impl Cut {
    /// The block's design, off the fit's in cluster order.
    fn data<'a>(&'a self, all: &FitData<'a>) -> FitData<'a> {
        let (r, zw) = (self.rows.clone(), self.groupings.primary_q - 1);
        FitData {
            groupings: &self.groupings,
            x: all.x.subrows(r.start, r.len()),
            y: &all.y[r.clone()],
            prior_w: &all.prior_w[r.clone()],
            cluster_ids: &self.ids,
            z_buf: &all.z_buf[r.start * zw..r.end * zw],
            offset: all.offset.map(|o| &o[r.clone()]),
            n: r.len(),
            ..*all
        }
    }

    /// The block's slots in the fit's `k`-long mode vector.
    fn modes(&self) -> Range<usize> {
        let q = self.groupings.primary_q;
        self.clusters.start * q..self.clusters.end * q
    }
}

/// One block: its cut, and the state and results of its last evaluation.
struct Block {
    cut: Cut,
    /// Sized for the block, without the buffers a [`Worker`] lends.
    pirls: PirlsScratch<f64>,
    beta: Vec<f64>,
    dev: f64,
    /// Whether the last mode solve, gradient or Hessian succeeded.
    ok: bool,
    counters: EvalCounters,
    grad: Vec<f64>,
    /// `m×m` once a Hessian has run, empty before.
    hess: Mat<f64>,
}

/// The buffers no result outlives, one set per thread, each reserved for the
/// largest block, so a warm evaluation allocates nothing whichever block a
/// thread takes.
struct Worker {
    agq_scratch: Vec<f64>,
    agq_rows: Vec<f64>,
    agq_slow: Vec<u32>,
    /// `Some` on the shapes the exact AGQ gradient covers.
    grad: Option<AgqGradScratch>,
}

impl Worker {
    /// Swap the node-sum buffers with the block's: lends them, and takes them
    /// back.
    fn swap(&mut self, pirls: &mut PirlsScratch<f64>) {
        std::mem::swap(&mut self.agq_scratch, &mut pirls.agq_scratch);
        std::mem::swap(&mut self.agq_rows, &mut pirls.agq_rows);
        std::mem::swap(&mut self.agq_slow, &mut pirls.agq_slow);
    }
}

/// The fit's rows in cluster order, copied because the caller's ids do not
/// rise. [`AgqBlocks::load`] refills them.
struct SortedRows {
    /// The caller's row at each position.
    order: Vec<u32>,
    x: Mat<f64>,
    y: Vec<f64>,
    prior_w: Vec<f64>,
    /// Empty until a fit has an offset.
    offset: Vec<f64>,
    z: Vec<f64>,
}

impl SortedRows {
    fn load_weights(&mut self, prior_w: &[f64]) {
        for (w, &i) in self.prior_w.iter_mut().zip(&self.order) {
            *w = prior_w[i as usize];
        }
    }

    /// Whether the copy is `data`'s rows, bit for bit.
    fn holds(&self, data: &FitData) -> bool {
        let zw = data.groupings.primary_q - 1;
        let same = |a: f64, b: f64| a.to_bits() == b.to_bits();
        self.order.iter().enumerate().all(|(t, &i)| {
            let i = i as usize;
            same(self.y[t], data.y[i])
                && same(self.prior_w[t], data.prior_w[i])
                && data.offset.is_none_or(|o| same(self.offset[t], o[i]))
                && (0..zw).all(|d| same(self.z[t * zw + d], data.z_buf[i * zw + d]))
                && (0..data.p).all(|j| same(self.x[(t, j)], data.x[(i, j)]))
        })
    }
}

/// The fit's design in cluster order: the caller's own rows when their ids
/// rise, else the copy. Gamma's weights are `wᵢ/φ` and change with every
/// evaluation, so their copy is refilled here; everything else is what
/// [`AgqBlocks::load`] took.
fn in_cluster_order<'a>(sorted: &'a mut Option<SortedRows>, data: &FitData<'a>) -> FitData<'a> {
    let Some(s) = sorted else { return *data };
    if matches!(data.family, Family::Gamma { .. }) {
        s.load_weights(data.prior_w);
    }
    debug_assert!(s.holds(data), "the blocks hold another evaluation's rows");
    let s = &*s;
    FitData {
        x: s.x.as_ref(),
        y: &s.y,
        prior_w: &s.prior_w,
        z_buf: &s.z,
        offset: data.offset.map(|_| &s.offset[..]),
        ..*data
    }
}

/// Run `f` once on every block, one thread per entry of `workers`.
fn for_each<W: Send>(
    cores: &AgqCores,
    workers: &mut [W],
    blocks: &mut [Block],
    f: impl Fn(&mut W, &mut Block) + Sync,
) {
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    if workers.len() > 1 {
        use rayon::prelude::*;
        let left = std::sync::Mutex::new(blocks.iter_mut());
        cores.run(|| {
            workers.par_iter_mut().with_max_len(1).for_each(|w| loop {
                let next = left.lock().unwrap_or_else(|e| e.into_inner()).next();
                let Some(b) = next else { break };
                f(w, b);
            })
        });
        return;
    }
    #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
    let _ = cores;
    if let Some(w) = workers.first_mut() {
        for b in blocks {
            f(w, b);
        }
    }
}

/// An AGQ fit's blocks, kept from fit to fit (a workspace's ids never change).
pub(crate) struct AgqBlocks {
    blocks: Vec<Block>,
    /// One entry per thread of this fit's evaluations.
    workers: Vec<Worker>,
    /// `None` when the caller's ids rise.
    sorted: Option<SortedRows>,
    /// The hyper-dual Hessian's scratch, one per worker, built by the first
    /// Hessian that needs it.
    dual: Vec<GlmmDualScratch>,
    max_rows: usize,
    max_clusters: usize,
}

impl AgqBlocks {
    /// Set `ws.agq_blocks` for a fit of `cluster_ids`' rows: `None` when the
    /// fit takes no AGQ or has one block. Only a fit with blocks asks
    /// `ws.cores` for its threads.
    pub(crate) fn prepare(ws: &mut GlmmWorkspace, cluster_ids: &[u32]) {
        let n = cluster_ids.len();
        if ws.agq_blocks_n != n {
            ws.agq_blocks_n = n;
            let agq = ws.layout == GlmmLayout::Blocked
                && agq_eligible(ws.family, ws.nagq, ws.groupings.primary_q);
            ws.agq_blocks = if agq && n > ONE_BLOCK_ROWS {
                Self::split(ws, cluster_ids)
            } else {
                None
            };
        }
        let covered = covers(ws);
        if let Some(b) = ws.agq_blocks.as_deref_mut() {
            let threads = ws.cores.threads(b.blocks.len()).min(b.blocks.len());
            let len = agq_len(b.max_clusters, ws.groupings.primary_q, ws.nagq);
            let (p, nagq) = (ws.p, ws.nagq);
            let (rows, s) = (b.max_rows, b.max_clusters);
            b.workers.resize_with(threads, || Worker {
                agq_scratch: vec![0.0; len],
                agq_rows: Vec::with_capacity(row_buf_max(rows, s)),
                // At most every row is a slow one.
                agq_slow: Vec::with_capacity(rows),
                grad: covered.then(|| AgqGradScratch::new(p, nagq)),
            });
        }
    }

    fn split(ws: &GlmmWorkspace, cluster_ids: &[u32]) -> Option<Box<Self>> {
        let (n, p, q, s) = (
            cluster_ids.len(),
            ws.p,
            ws.groupings.primary_q,
            ws.groupings.n_primary,
        );
        let idx = ClusterRowIndex::build(cluster_ids, s);
        let mut plan = Vec::new();
        let (max_rows, max_clusters) = plan_row_blocks(&idx, s, BLOCK_ROWS, &mut plan);
        if plan.len() < 2 {
            return None;
        }
        let blocks = plan
            .into_iter()
            .map(|(c0, c1)| {
                let sb = c1 - c0;
                let rows = idx.cluster_range(c0).start..idx.cluster_range(c1 - 1).end;
                let ids: Vec<u32> = (c0..c1)
                    .flat_map(|c| idx.cluster_range(c).map(move |_| (c - c0) as u32))
                    .collect();
                let mut groupings = ws.groupings.clone();
                groupings.n_primary = sb;
                groupings.k_total = sb * q;
                Block {
                    pirls: PirlsScratch {
                        mu: Vec::new(),
                        agq_scratch: Vec::new(),
                        ..PirlsScratch::for_shape(rows.len(), sb * q, q, sb, 1)
                    },
                    cut: Cut {
                        idx: ClusterRowIndex::build(&ids, sb),
                        rows,
                        clusters: c0..c1,
                        groupings,
                        ids,
                    },
                    beta: vec![0.0; p],
                    dev: f64::NAN,
                    ok: false,
                    counters: EvalCounters::new(),
                    grad: vec![0.0; ws.n_theta + p],
                    hess: Mat::new(),
                }
            })
            .collect();
        let rising = cluster_ids.windows(2).all(|w| w[0] <= w[1]);
        Some(Box::new(AgqBlocks {
            blocks,
            workers: Vec::new(),
            sorted: (!rising).then(|| SortedRows {
                order: idx.rows().to_vec(),
                x: Mat::zeros(n, p),
                y: vec![0.0; n],
                prior_w: vec![0.0; n],
                offset: Vec::new(),
                z: vec![0.0; n * (q - 1)],
            }),
            dual: Vec::new(),
            max_rows,
            max_clusters,
        }))
    }

    /// Take the rows every evaluation from here on reads. Called wherever the
    /// workspace's `z_buf` is filled for the blocks: at a fit's start and
    /// where the SE pass sets its own design. No-op when the ids rise.
    pub(crate) fn load(
        &mut self,
        x: MatRef<f64>,
        y: &[f64],
        prior_w: &[f64],
        offset: Option<&[f64]>,
        z_buf: &[f64],
    ) {
        let Some(s) = &mut self.sorted else { return };
        s.load_weights(prior_w);
        let zw = s.z.len() / s.order.len();
        for j in 0..x.ncols() {
            let col = s.x.col_as_slice_mut(j);
            for (v, &i) in col.iter_mut().zip(&s.order) {
                *v = x[(i as usize, j)];
            }
        }
        if let Some(o) = offset {
            s.offset.clear();
            s.offset.extend(s.order.iter().map(|&i| o[i as usize]));
        }
        for (t, &i) in s.order.iter().enumerate() {
            let i = i as usize;
            s.y[t] = y[i];
            s.z[t * zw..(t + 1) * zw].copy_from_slice(&z_buf[i * zw..(i + 1) * zw]);
        }
    }

    /// The threads this fit's evaluations run on.
    pub(crate) fn threads(&self) -> usize {
        self.workers.len()
    }

    /// The AGQ deviance at `params = [θ | β]`, the modes seeded from `u` and
    /// written back to it. `data.prior_w` is the slice PIRLS runs on (`wᵢ/φ` on
    /// Gamma). `+∞` when a block's modes do not converge. Records the largest
    /// iteration count over the blocks.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn value(
        &mut self,
        cores: &AgqCores,
        data: &FitData,
        nb_theta: f64,
        nagq: u8,
        params: &[f64],
        tol: Option<f64>,
        u: &mut [f64],
        counters: &mut EvalCounters,
    ) -> f64 {
        let all = in_cluster_order(&mut self.sorted, data);
        let n_theta = data.groupings.n_theta();
        let seed: &[f64] = u;
        // The scalar kernel runs node by node, faster on small clusters.
        let node_outer = ClusterRowIndex::default();
        for_each(cores, &mut self.workers, &mut self.blocks, |w, b| {
            let d = b.cut.data(&all);
            b.beta.copy_from_slice(&params[n_theta..n_theta + d.p]);
            b.pirls.u.copy_from_slice(&seed[b.cut.modes()]);
            b.counters = EvalCounters::new();
            w.swap(&mut b.pirls);
            let scalar = d.groupings.primary_q == 1;
            let kernel = if scalar {
                agq_deviance
            } else {
                agq_deviance_vec
            };
            let idx = if scalar { &node_outer } else { &b.cut.idx };
            b.dev = kernel(
                d.family,
                nb_theta,
                d.groupings,
                params,
                &mut b.beta,
                &mut b.pirls,
                d.z_buf,
                d.x,
                d.y,
                d.prior_w,
                d.weighted,
                d.cluster_ids,
                None,
                &mut Mat::new(),
                nagq,
                tol,
                d.n,
                idx,
                d.offset,
                &mut b.counters,
            );
            w.swap(&mut b.pirls);
        });
        let mut dev = 0.0;
        let mut failed = false;
        for b in &self.blocks {
            u[b.cut.modes()].copy_from_slice(&b.pirls.u);
            counters.raise_pirls_iters(&b.counters);
            failed |= b.dev == f64::INFINITY;
            dev += b.dev;
        }
        if failed {
            f64::INFINITY
        } else {
            dev
        }
    }

    /// The exact AGQ gradient (`agq_gradient::assemble`) into `grad`, off the
    /// modes the last evaluation left in the blocks. `false` where `assemble`
    /// declines.
    pub(crate) fn gradient(
        &mut self,
        cores: &AgqCores,
        data: &FitData,
        nagq: u8,
        params: &[f64],
        grad: &mut [f64],
    ) -> bool {
        let all = in_cluster_order(&mut self.sorted, data);
        for_each(cores, &mut self.workers, &mut self.blocks, |w, b| {
            b.assemble(w, &all, nagq, params);
        });
        self.sum_gradients(grad)
    }

    /// [`Self::gradient`] at `params` with the modes solved there first, from
    /// `u` and at `tol`. No deviance is formed. `false` also when a mode solve
    /// does not converge.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mode_gradient(
        &mut self,
        cores: &AgqCores,
        data: &FitData,
        nb_theta: f64,
        nagq: u8,
        params: &[f64],
        tol: Option<f64>,
        u: &[f64],
        grad: &mut [f64],
    ) -> bool {
        let all = in_cluster_order(&mut self.sorted, data);
        for_each(cores, &mut self.workers, &mut self.blocks, |w, b| {
            b.solve_modes(&all, nb_theta, params, tol, u);
            if b.ok {
                b.assemble(w, &all, nagq, params);
            }
        });
        self.sum_gradients(grad)
    }

    fn sum_gradients(&self, grad: &mut [f64]) -> bool {
        grad.fill(0.0);
        for b in &self.blocks {
            for (g, v) in grad.iter_mut().zip(&b.grad) {
                *g += v;
            }
        }
        self.blocks.iter().all(|b| b.ok)
    }

    /// The gradient and Hessian of the AGQ deviance at `params` by hyper-dual
    /// numbers of `lanes`, each block at its own modes, solved from `u` at
    /// `tol`. `NotConverged` when a block fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hessian(
        &mut self,
        cores: &AgqCores,
        data: &FitData,
        nb_theta: f64,
        nagq: u8,
        lanes: NLanes,
        params: &[f64],
        tol: f64,
        u: &[f64],
        grad: &mut [f64],
        hess: &mut Mat<f64>,
    ) -> DerivStatus {
        let all = in_cluster_order(&mut self.sorted, data);
        let (m, q) = (params.len(), data.groupings.primary_q);
        let (rows, s) = (self.max_rows, self.max_clusters);
        let observed = !crate::family::is_canonical(data.family);
        self.dual.truncate(self.workers.len());
        self.dual.resize_with(self.workers.len(), || {
            GlmmDualScratch::for_shape(
                lanes,
                m,
                data.p,
                s * q,
                rows,
                s,
                q,
                q,
                0,
                false,
                nagq,
                observed,
                0,
                &[],
                None,
            )
        });
        for_each(cores, &mut self.dual, &mut self.blocks, |w, b| {
            b.solve_modes(&all, nb_theta, params, Some(tol), u);
            if !b.ok {
                return;
            }
            if b.hess.nrows() != m {
                b.hess = Mat::zeros(m, m);
            }
            let status = hyper_dual_hessian(
                &mut w.lanes,
                &b.cut.data(&all),
                nb_theta,
                &mut Default::default(),
                &mut Mat::new(),
                params,
                &b.pirls.u,
                tol,
                nagq,
                &b.cut.idx,
                &mut b.grad,
                &mut b.hess,
            );
            b.ok = matches!(status, DerivStatus::Ok(_));
            if let DerivStatus::Ok(dev) = status {
                b.dev = dev;
            }
        });
        if !self.sum_gradients(grad) {
            return DerivStatus::NotConverged;
        }
        hess.fill(0.0);
        let mut dev = 0.0;
        for b in &self.blocks {
            *hess += &b.hess;
            dev += b.dev;
        }
        DerivStatus::Ok(dev)
    }

    /// Write what the code after a search reads of the last evaluation, other
    /// than the modes, into the workspace's own scratch in the caller's row
    /// order: `eta`, `prob`, `w`, `lam` and the factors `a_blocks`.
    pub(crate) fn export(&self, pirls: &mut PirlsScratch<f64>) {
        let q2 = pirls.lam.len();
        for b in &self.blocks {
            let (r, c) = (b.cut.rows.clone(), &b.cut.clusters);
            pirls.lam.copy_from_slice(&b.pirls.lam);
            pirls.a_blocks[c.start * q2..c.end * q2].copy_from_slice(&b.pirls.a_blocks);
            let PirlsScratch { eta, prob, w, .. } = pirls;
            for (to, from) in [(eta, &b.pirls.eta), (prob, &b.pirls.prob), (w, &b.pirls.w)] {
                match &self.sorted {
                    None => to[r.clone()].copy_from_slice(from),
                    Some(s) => {
                        for (&i, &v) in s.order[r.clone()].iter().zip(from) {
                            to[i as usize] = v;
                        }
                    }
                }
            }
        }
    }
}

impl Block {
    fn solve_modes(
        &mut self,
        all: &FitData,
        nb_theta: f64,
        params: &[f64],
        tol: Option<f64>,
        u: &[f64],
    ) {
        self.pirls.u.copy_from_slice(&u[self.cut.modes()]);
        self.ok = solve_modes(
            &self.cut.data(all),
            nb_theta,
            params,
            &mut self.beta,
            &mut self.pirls,
            &mut Mat::new(),
            tol,
        );
    }

    fn assemble(&mut self, w: &mut Worker, all: &FitData, nagq: u8, params: &[f64]) {
        let d = self.cut.data(all);
        self.ok = w.grad.as_mut().is_some_and(|sc| {
            assemble(
                d.family,
                nagq,
                d.groupings.n_primary,
                &self.pirls,
                d.prior_w,
                d.x,
                d.y,
                &self.cut.idx,
                params,
                sc,
                &mut self.grad,
            )
        });
    }
}
