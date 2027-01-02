//! The levels of a survey fit, read from the group ids rather than from the
//! formula: which grouping is level 2, which level 3, and so on, and whether
//! each level's weight is the same on every row of a unit. The kernel's check
//! words a [`DesignError`] with ids ([`DesignError::refusal`]). The ports run
//! [`chain`] and [`constant_within`] first and word the same value with
//! grouping names and level labels
//! (`orchestrate::fit::survey_design_refusal`) - change together.

use crate::{ErrorMessage, FitError, GroupIds};
use std::collections::{BTreeMap, BTreeSet};

/// Why the groupings of a survey fit do not form its levels. Groupings are
/// indices in declaration order (0 is `GroupIds::primary`, `g ≥ 1` is
/// `GroupIds::extra[g − 1]`), rows are the caller's.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum DesignError {
    /// Level `level` of grouping `child` has rows in level `parents.0` (row
    /// `rows.0`) and in level `parents.1` (row `rows.1`) of grouping `parent`.
    NotNested {
        child: usize,
        parent: usize,
        level: u32,
        parents: (u32, u32),
        rows: (usize, usize),
    },
    /// Groupings `a < b` group the rows the same way.
    SameGrouping { a: usize, b: usize },
    /// The weight of level `level` (weight vector `level − 1`) differs on rows
    /// `rows.0` and `rows.1` of unit `unit` of grouping `unit_grouping`.
    NotConstant {
        level: usize,
        unit_grouping: usize,
        unit: u32,
        rows: (usize, usize),
    },
}

impl DesignError {
    /// The kernel's refusal, naming groupings and units by their ids;
    /// `weights` are the survey weight vectors, lowest level first.
    pub(crate) fn refusal(&self, weights: &[Vec<f64>]) -> FitError {
        match *self {
            DesignError::NotNested {
                child,
                parent,
                level,
                parents: (a, b),
                ..
            } => FitError::Unsupported(
                format!(
                    "survey_weights need nested grouping factors: grouping {child} is not nested \
                     in grouping {parent} (level {level} of grouping {child} is in levels {a} and \
                     {b} of grouping {parent}). If labels repeat across groups, write \
                     (1 | parent/child)"
                )
                .into(),
            ),
            DesignError::SameGrouping { a, b } => FitError::Unsupported(
                format!(
                    "survey_weights need grouping factors that group the rows differently; \
                     groupings {a} and {b} group them the same way"
                )
                .into(),
            ),
            DesignError::NotConstant {
                level,
                unit,
                rows: (r, i),
                ..
            } => {
                let w = &weights[level - 1];
                FitError::Weights(ErrorMessage::at_row(
                    format!(
                        "survey_weights level{level} must be the same on every row of a group \
                         (group {unit}: {:e} on row {r}, {:e} on row ",
                        w[r], w[i]
                    ),
                    i,
                    ")",
                ))
            }
        }
    }
}

/// The level ids of grouping `g` (declaration order), one per row.
pub(crate) fn grouping_ids(ids: &GroupIds, g: usize) -> &[u32] {
    if g == 0 {
        &ids.primary
    } else {
        &ids.extra[g - 1]
    }
}

/// The number of distinct ids, the units that have rows. Never `max + 1`:
/// the ids of a declared nest are padded slots (`parent·W + within`), some
/// of them empty.
pub(crate) fn n_units(ids: &[u32]) -> usize {
    ids.iter().collect::<BTreeSet<_>>().len()
}

/// The groupings of the first `n_groupings` of `ids` as levels, lowest
/// first: sorted by their number of units, most first (ties in declaration
/// order), each of which must nest in the next. A grouping A nests in B when
/// all rows of every unit of A lie in one unit of B; two nested groupings
/// with as many units group the rows the same way. `n` is the row count.
pub(crate) fn chain(
    ids: &GroupIds,
    n_groupings: usize,
    n: usize,
) -> Result<Vec<usize>, DesignError> {
    let counts: Vec<usize> = (0..n_groupings)
        .map(|g| n_units(&grouping_ids(ids, g)[..n]))
        .collect();
    let mut order: Vec<usize> = (0..n_groupings).collect();
    order.sort_by_key(|&g| std::cmp::Reverse(counts[g]));
    for pair in order.windows(2) {
        let (child, parent) = (pair[0], pair[1]);
        let (c, p) = (grouping_ids(ids, child), grouping_ids(ids, parent));
        let mut seen = BTreeMap::new();
        for i in 0..n {
            let (pa, r) = *seen.entry(c[i]).or_insert((p[i], i));
            if pa != p[i] {
                return Err(DesignError::NotNested {
                    child,
                    parent,
                    level: c[i],
                    parents: (pa, p[i]),
                    rows: (r, i),
                });
            }
        }
        if counts[child] == counts[parent] {
            return Err(DesignError::SameGrouping {
                a: child.min(parent),
                b: child.max(parent),
            });
        }
    }
    Ok(order)
}

/// Whether weight vector `ℓ − 1` of `weights` is the same on every row of
/// each unit of level `ℓ ≥ 2`, the grouping `chain[ℓ − 2]`. The first
/// difference found, levels from 2 up and rows in order, is the error.
pub(crate) fn constant_within(
    ids: &GroupIds,
    chain: &[usize],
    weights: &[Vec<f64>],
) -> Result<(), DesignError> {
    for (k, &g) in chain.iter().enumerate() {
        let w = &weights[k + 1];
        let mut first = BTreeMap::new();
        for (i, &unit) in grouping_ids(ids, g).iter().enumerate() {
            let r = *first.entry(unit).or_insert(i);
            if w[i] != w[r] {
                return Err(DesignError::NotConstant {
                    level: k + 2,
                    unit_grouping: g,
                    unit,
                    rows: (r, i),
                });
            }
        }
    }
    Ok(())
}
