//! Data-free formula parser. The AST shape and the [`ParseError`] Display
//! strings (`error.rs`) are a fixed contract: the parse test suite matches
//! error substrings against them, so both must stay stable across changes to
//! this file.
//!
//! `*` and `^` are desugared into main effects + interactions, a grouped fixed
//! part (`a*(b + c)`) into the terms it stands for, `(x || g)` into one term
//! per variable, and `a/b` into the groupings it stands for (`a` and `a:b`)
//! *while parsing* — there is no separate normalize pass.

use super::error::ParseError;
use regex::Regex;
use std::sync::LazyLock;

// A column name inside a regex, the same class `is_identifier` accepts. ASCII
// follows R's syntactic names (such as `age.years`): a letter, `_`, or a `.`
// not followed by a digit, then letters, digits, `_` or `.`. Any non-ASCII
// character that is not whitespace or a control character is a name character
// too (combining marks, emoji and their ZWJ sequences, CJK), and starts a name
// unless it is numeric: every operator and delimiter of the grammar is ASCII,
// so this cannot split a term differently. In Unicode mode `\s` is
// `char::is_whitespace`, `\p{Cc}` is `char::is_control` and `\p{N}` is
// `char::is_numeric`, so the first class of `ident_start!` is `is_name_start`
// and the trailing class of `ident!` is `is_name_char`, and a name that parses
// as a bare term also parses inside a grouping term, a transform, or
// `cbind()`. `is_name_char`, `is_name_start`, `ident_start!` (also used by
// `RE_ISLOPE`) and `ident!` change together.
macro_rules! ident_start {
    () => {
        r"(?:[_A-Za-z[^\x00-\x7F\s\p{Cc}\p{N}]]|\.[_.A-Za-z[^\x00-\x7F\s\p{Cc}\p{N}]])"
    };
}
macro_rules! ident {
    () => {
        concat!(ident_start!(), r"[_.A-Za-z0-9[^\x00-\x7F\s\p{Cc}]]*")
    };
}

// A grouping spelling inside a regex: column names joined by `:` or `/`
// (`g`, `a:b`, `a/b/c`). [`expand_grouping`] reads the groupings it stands for.
macro_rules! grouping {
    () => {
        concat!(ident!(), r"(?:[:/]", ident!(), r")*")
    };
}

// Random-effect regex tower — applied in this order so `zerocorr(...)` is
// taken before the `( … | g)` inside it, `||` before the one-bar forms, the
// declared nest `(1|A/B)` before the plain intercept, intercept-free `(0|g)` /
// `(-1|g)` before `(1|g)`, and slopes before plain intercepts. The `||` and
// `zerocorr` grouping class takes anything, so a malformed grouping there gets
// an error that names it ([`groupings`]).
static RE_ZEROCORR: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:^|\+)zerocorr\(((?:[^|()]|\([^|()]*\))+?)\|([^()|]*)\)").unwrap()
});
static RE_DOUBLE_BAR: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\(((?:[^|()]|\([^|()]*\))+?)\|\|([^()|]*)\)").unwrap());
static RE_NO_INTERCEPT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"\(((?:0|-1)(?:\+(?:[^|()]|\([^|()]*\))*?)?)\|(",
        grouping!(),
        r")\)"
    ))
    .unwrap()
});
static RE_NESTED: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(concat!(r"\(1\|(", ident!(), ")/(", ident!(), r")\)")).unwrap());
// The slope-list class admits one paren level so `(1 + log(x) | g)` matches,
// and refuses to cross a `)` so a fixed transform term followed by an RE term
// (`log(x)+(1|g)`) cannot be swallowed as `(x)+(1|g)`.
static RE_SLOPE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"\(1\+((?:[^|()]|\([^|()]*\))+?)\|(",
        grouping!(),
        r")\)"
    ))
    .unwrap()
});
static RE_ISLOPE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"\((",
        ident_start!(),
        r"(?:[^|()]|\([^|()]*\))*?)\|(",
        grouping!(),
        r")\)"
    ))
    .unwrap()
});
static RE_INT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(concat!(r"\(1\|(", grouping!(), r")\)")).unwrap());
// A whole grouping spelling, for the `||` and `zerocorr` captures.
static RE_GROUPING: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(concat!("^", grouping!(), "$")).unwrap());

// `cbind(successes, failures)` LHS — a data-free syntax check only; the
// two names are resolved against `data` in `materialize`.
static CBIND_LHS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(r"^cbind\((", ident!(), "),(", ident!(), r")\)$")).unwrap()
});

// `offset(...)` term, anchored to a term boundary (start of the RHS or right
// after a `+`) so `foffset(e)` (a different identifier that merely ends in
// "offset") and `x*offset(e)` / `a:offset(e)` (offset used inside a `*`/`:`
// combination, which the grammar does not support) are rejected as syntax
// errors instead of silently matching mid-token. One paren level admitted
// inside the capture (mirrors `RE_SLOPE`'s class) so a whitelisted transform
// spelling like `log(exposure)` matches; the extracted text is then
// re-checked by `is_identifier` / `parse_transform` rather than trusted, so
// `offset(a+b)` or `offset(poly(a,2))` still fail as syntax errors.
static OFFSET_TERM: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(^|\+)offset\(((?:[^()]|\([^()]*\))*)\)").unwrap());

// Fixed-intercept removal. Whitespace is already stripped, so `x - 1`
// arrives as `x-1`: the `-1` is matched at a term boundary (end of string
// or before `+`) so `x-10` is untouched and still reaches
// `find_term_removal`. `0` is a whole term (`0+x`, `x+0`). The `regex` crate
// has no look-around, so the boundary is a normal capture group that gets
// put back in the replacement rather than merely asserted.
static NO_INTERCEPT_MINUS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"-1(\+|$)").unwrap());
static NO_INTERCEPT_ZERO: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?:^|\+)0(\+|$)").unwrap());
// The intercept written out, R-style (`y ~ 1 + x`): a whole term `1`, same
// boundary handling as `NO_INTERCEPT_ZERO`. It names the intercept the fixed
// part carries anyway, so it is dropped rather than parsed as a term.
static EXPLICIT_INTERCEPT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?:^|\+)1(\+|$)").unwrap());

/// The response name a formula with no left-hand side parses to.
pub(crate) const DEFAULT_RESPONSE: &str = "explained_variable";

/// The parsed formula AST. A frozen contract: its shape must stay stable
/// since the parse test suite depends on it. Fields like `has_intercept` widen
/// the grammar past the 28-case canonical suite.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedFormula {
    /// Dependent-variable name (`"y"`; `"explained_variable"` when the LHS is empty).
    pub dependent: String,
    /// Predictor names in formula order. Duplicates are dropped. Grouping vars are
    /// NOT predictors.
    pub predictors: Vec<String>,
    /// Effect terms in formula order. Main effects appear as `Term::Main`;
    /// interactions (from `:` or the `*` expansion) as `Term::Interaction`.
    /// `materialize` emits their columns in R's order instead (by degree, see
    /// its module header).
    pub terms: Vec<Term>,
    /// Random effects in formula order, with one exception: a nested `(1|A/B)`
    /// pair always sorts first (parent immediately before child), because the
    /// kernel interprets `NestedWithin` relative to the primary grouping.
    /// Empty when the formula declares none. The first entry's grouping is the
    /// primary grouping; several entries may name one grouping.
    pub random_effects: Vec<RandomEffect>,
    /// `false` when the fixed design carries no intercept (`- 1` / `0 +`).
    /// Random-effect intercepts are unaffected — they are always present.
    pub has_intercept: bool,
    /// The expression inside an `offset(...)` term — a bare column name or a
    /// whitelisted transform spelling. Never a predictor and never a term:
    /// an offset adds no design column.
    pub offset: Option<String>,
    /// `cbind(successes, failures)` on the LHS: the two column names. `dependent`
    /// keeps the full spelling. Lowered by `materialize` onto the proportion +
    /// trial-count form the kernel already fits.
    pub cbind: Option<(String, String)>,
}

/// A fixed-effect term. `Interaction` holds its component variable names in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Term {
    /// A single main effect, e.g. `Main { name: "x1" }`.
    Main {
        /// The predictor's name.
        name: String,
    },
    /// An interaction, e.g. `Interaction { vars: ["x1", "x2"] }` (`x1:x2`).
    Interaction {
        /// Component variable names in interaction order.
        vars: Vec<String>,
    },
}

/// A random-effect term. `Intercept.parent` is set only for the declared nest
/// of the exact term `(1|A/B)`: it yields `Intercept{group:"A",parent:None}`
/// then `Intercept{group:"A:B",parent:Some("A")}`. Every other grouping of
/// several factors is crossed, keyed by the observed combination of its
/// columns, and named by them joined with `:` in written order: `(1|A:B)`
/// yields `Intercept{group:"A:B",parent:None}`, the same name as the nested
/// inner with `parent: None`. A `/` stands for lme4's chain:
/// `(x|A/B/C)` yields one `Slope` on each of `A`, `A:B` and `A:B:C`.
///
/// Several terms may name one grouping factor; they are independent of each
/// other. `(1 + x + f || g)` yields `Intercept{g}`, `NoIntercept{g,[x]}` and
/// `NoIntercept{g,[f]}`, as lme4 expands it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RandomEffect {
    /// Random intercept for `group`.
    Intercept {
        /// Grouping factor name (`"A:B"` for a nested inner factor or a
        /// crossed combination).
        group: String,
        /// Parent grouping name when nested, else `None`.
        parent: Option<String>,
    },
    /// Random slope(s) `vars` for grouping factor `group` (intercept implicit).
    Slope {
        /// Grouping factor name.
        group: String,
        /// Slope variable names (the implicit `1` intercept is dropped from this list).
        vars: Vec<String>,
    },
    /// Random slope(s) `vars` without the random intercept: `(0 + x | g)`,
    /// `(-1 + x | g)` or `(x - 1 | g)`.
    NoIntercept {
        /// Grouping factor name.
        group: String,
        /// Slope variable names.
        vars: Vec<String>,
    },
    /// `zerocorr(1 + x + z | g)`: the intercept (when kept) and each design
    /// column of `vars` with its own variance and no covariances, the columns
    /// of a factor included. One node, because only the lowering knows a
    /// factor's columns.
    ZeroCorr {
        /// Grouping factor name.
        group: String,
        /// Slope variable names.
        vars: Vec<String>,
        /// Whether the term keeps the random intercept (`zerocorr(0 + x | g)`
        /// does not).
        intercept: bool,
    },
}

/// Parse a formula string into its data-free AST.
///
/// # Errors
/// Returns a [`ParseError`] for malformed formulas:
/// - [`ParseError::EmptyFormula`] if the formula is empty or has no RHS.
/// - [`ParseError::Syntax`] if a token is not a valid identifier (e.g. contains
///   invalid characters), the formula ends with `+`, a `^` power is not an
///   integer of 2 or more, a group's parentheses are unbalanced or empty, a
///   group holds the intercept (`a*(b + 1)`), a random-effect term both writes
///   and removes its intercept, `||` or `zerocorr` names anything but column
///   names joined by `:` or `/` (`(x || a//b)`), or a random-effect term
///   follows a name (`foo(1 | g)`), or the response is also a fixed-effect
///   term, part of an interaction or a random slope (`y ~ y + (1 | g)`).
/// - [`ParseError::TermRemovalUnsupported`] if the formula contains a `-` term
///   removal (e.g. `y ~ x - z`).
/// - [`ParseError::EmptySlopeTerm`] if a random-slope term has nothing but
///   `+` signs after its `1+` (e.g. `(1++|g)`), or removes the intercept with
///   nothing left (`(0|g)`, `(-1|g)`). `(1+|g)` is a [`ParseError::Syntax`]
///   error instead: whitespace is stripped first, and the slope pattern needs
///   at least one character before the `|`.
///
/// A column in two terms on one grouping (`(1|g) + (1+x|g)`) parses; the
/// lowering refuses it ([`super::Error::RandomColumnRepeated`]), since only it
/// knows a factor's columns.
pub fn parse(input: &str) -> Result<ParsedFormula, ParseError> {
    let cleaned: String = input.chars().filter(|c| !c.is_whitespace()).collect();
    if cleaned.is_empty() {
        return Err(ParseError::EmptyFormula);
    }

    let (mut dep, rhs) = split_at_separator(&cleaned);
    // `cbind(s,f)` LHS check first: an empty LHS never matches it, so the
    // `explained_variable` fallback below still applies. The canonical parse
    // suite's LHS forms are `y ~`, `y =`, and none — never a non-identifier
    // that already parses — so the third branch below is safe.
    let cbind = if let Some(m) = CBIND_LHS.captures(&dep) {
        Some((
            m.get(1).unwrap().as_str().to_string(),
            m.get(2).unwrap().as_str().to_string(),
        ))
    } else if dep.starts_with("cbind(") {
        return Err(ParseError::Syntax {
            pos: 0,
            msg: format!("cbind() takes exactly two column names, got '{dep}'"),
        });
    } else if !dep.is_empty() && !is_identifier(&dep) {
        return Err(ParseError::Syntax {
            pos: 0,
            msg: format!("expected a response column name, got '{dep}'"),
        });
    } else {
        None
    };
    if dep.is_empty() {
        // Empty LHS (e.g. `~X` or `=X`) — fall back to the same default name we
        // use when there is no separator at all.
        dep = DEFAULT_RESPONSE.to_string();
    }
    if rhs.is_empty() {
        return Err(ParseError::EmptyFormula);
    }

    // Read on the formula as written: the `+` cleaning below would drop a
    // dangling `+`. `pos` counts characters, as identifiers may be non-ASCII.
    let written = input.trim_end();
    if written.ends_with('+') {
        return Err(ParseError::Syntax {
            pos: written.chars().count() - 1,
            msg: "the formula ends with '+': a term is missing after it".into(),
        });
    }

    // Extract random-effect terms first so the remaining RHS is a plain
    // fixed-effects string.
    let (random_effects, rhs_stripped) = extract_random_effects(&rhs)?;

    // `offset()` extraction runs before the `- 1` stripping below so those
    // regexes never see `offset(...)`'s contents, and after RE extraction so
    // an RE term cannot contain `offset(` (the paren-aware slope classes
    // stop short at a `)`, so `offset(x)+(1|g)` is never swallowed as an RE
    // term either).
    let mut offset = None;
    let mut rhs_stripped = rhs_stripped;
    let offsets: Vec<String> = OFFSET_TERM
        .captures_iter(&rhs_stripped)
        .map(|m| m.get(2).unwrap().as_str().to_string())
        .collect();
    if offsets.len() > 1 {
        return Err(ParseError::Syntax {
            pos: 0,
            msg: "at most one offset() term is allowed".into(),
        });
    }
    if let Some(expr) = offsets.into_iter().next() {
        if !(is_identifier(&expr) || parse_transform(&expr).is_some()) {
            return Err(ParseError::Syntax {
                pos: 0,
                msg: format!(
                    "offset() takes a column name or a whitelisted transform of one, got '{expr}'"
                ),
            });
        }
        offset = Some(expr);
        rhs_stripped = clean_residual_plusses(&OFFSET_TERM.replace(&rhs_stripped, "+"));
    }

    // Before the intercept regexes below, which would read a `1`, `0` or `-1`
    // inside a group as the whole formula's intercept.
    check_no_intercept_in_groups(&rhs_stripped)?;

    let mut has_intercept = true;
    let explicit_intercept = EXPLICIT_INTERCEPT.is_match(&rhs_stripped);
    if NO_INTERCEPT_MINUS.is_match(&rhs_stripped) || NO_INTERCEPT_ZERO.is_match(&rhs_stripped) {
        // R resolves `1 + x - 1` and `0 + 1 + x` by term order; a formula that
        // both writes the intercept and removes it is refused instead of
        // guessed at.
        if explicit_intercept {
            return Err(ParseError::Syntax {
                pos: 0,
                msg: "the fixed part both writes the intercept (`1`) and removes it (`- 1` / `0`)"
                    .into(),
            });
        }
        has_intercept = false;
        // `$1` restores the trailing `+`/end-of-string the match consumed (no
        // look-around available); `clean_residual_plusses` mops up the
        // doubled `+` the zero-branch's literal `"+"` replacement can leave.
        rhs_stripped = NO_INTERCEPT_MINUS
            .replace_all(&rhs_stripped, "$1")
            .into_owned();
        rhs_stripped = NO_INTERCEPT_ZERO
            .replace_all(&rhs_stripped, "+$1")
            .into_owned();
        rhs_stripped = clean_residual_plusses(&rhs_stripped);
    } else if explicit_intercept {
        rhs_stripped =
            clean_residual_plusses(&EXPLICIT_INTERCEPT.replace_all(&rhs_stripped, "+$1"));
    }

    // Reject term removal: a '-' that isn't inside parens and isn't a digit sign.
    if find_term_removal(&rhs_stripped).is_some() {
        return Err(ParseError::TermRemovalUnsupported);
    }

    let (predictors, terms) = if rhs_stripped.is_empty() {
        // RE-only RHS is valid (e.g. `y ~ (1|g)`).
        (Vec::new(), Vec::new())
    } else {
        parse_rhs(&rhs_stripped)?
    };

    // R's `model.matrix` drops such a term with a warning; a fit on it would
    // explain the response by itself, so the parse refuses it instead.
    let slopes = random_effects.iter().flat_map(|re| match re {
        RandomEffect::Intercept { .. } => &[][..],
        RandomEffect::Slope { vars, .. }
        | RandomEffect::NoIntercept { vars, .. }
        | RandomEffect::ZeroCorr { vars, .. } => &vars[..],
    });
    if cbind.is_none() && predictors.iter().chain(slopes).any(|v| *v == dep) {
        return Err(ParseError::Syntax {
            pos: 0,
            msg: format!("the response '{dep}' is also a term on the right-hand side"),
        });
    }

    Ok(ParsedFormula {
        dependent: dep,
        predictors,
        terms,
        random_effects,
        has_intercept,
        offset,
        cbind,
    })
}

/// Repeatedly matches `regex` against `work`, hands each match's captures to
/// `make` to produce zero or more effects, pushes the effects keyed `(rank,
/// source position)`, and strips the first match out of `work` — until
/// `regex` no longer matches. This is the skeleton shared by all the
/// RE-extraction stages in [`extract_random_effects`]; everything
/// stage-specific (how many effects one match yields,
/// `EmptySlopeTerm`/fallback logic) lives in `make`.
///
/// The position is the match text's byte offset in the original `rhs`, so a
/// final stable sort can restore formula order after the stages run. For
/// well-formed input the match text is a verbatim substring of `rhs`, and its
/// first occurrence that overlaps no earlier match (`taken`) is the right
/// one: two terms may be spelled alike (`(1|g) + (1|g)`, which the lowering
/// refuses). The `unwrap_or` is not decoration: degenerate input can embed
/// one RE term inside another (e.g. `(1+x+(1|a/b)|g)`), and an earlier
/// stage's removal then leaves a seam a later stage matches across — the seam
/// match's text is absent from `rhs` and the search finds nothing. Such input
/// parses without error and must not start panicking; `usize::MAX` parks any
/// seam match at the end, in stage order via the stable sort.
fn extract_stage(
    rhs: &str,
    rank: u8,
    work: &mut String,
    taken: &mut Vec<std::ops::Range<usize>>,
    effects: &mut Vec<((u8, usize), RandomEffect)>,
    regex: &Regex,
    mut make: impl FnMut(&regex::Captures) -> Result<Vec<RandomEffect>, ParseError>,
) -> Result<(), ParseError> {
    loop {
        let snapshot = work.clone();
        let Some(m) = regex.captures(&snapshot) else {
            break;
        };
        let text = m.get(0).unwrap().as_str();
        // The `regex` crate has no look-behind, so the regexes themselves
        // match a `( … | g)` glued to a name (`foo(1|g)`, which would parse
        // as a term `foo` plus the RE term). Only matches that start with
        // `(` are checked: `RE_ZEROCORR`'s starts at `+` or at `zerocorr`.
        if text.starts_with('(') {
            let before = &snapshot[..m.get(0).unwrap().start()];
            let name_start = before
                .char_indices()
                .rev()
                .take_while(|&(_, c)| is_name_char(c))
                .last()
                .map_or(before.len(), |(i, _)| i);
            let name = &before[name_start..];
            if !name.is_empty() {
                return Err(ParseError::Syntax {
                    pos: 0,
                    msg: format!(
                        "'{name}{text}': a random-effect term `( … | g)` must stand alone, not \
                         after a name"
                    ),
                });
            }
        }
        // Nor glued to what follows: `(1|g)x` would parse as `x + (1|g)`, and
        // `(1|g)(1|h)` as two terms, where R refuses both.
        let after = snapshot[m.get(0).unwrap().end()..].trim_start();
        if !matches!(after.chars().next(), None | Some('+' | '-' | ')')) {
            return Err(ParseError::Syntax {
                pos: 0,
                msg: format!(
                    "'{text}{after}': a random-effect term `( … | g)` must stand alone, not \
                     before another term without a `+`"
                ),
            });
        }
        let free =
            |&(i, _): &(usize, &str)| !taken.iter().any(|r| i < r.end && r.start < i + text.len());
        let pos = rhs
            .match_indices(text)
            .find(free)
            .map_or(usize::MAX, |(i, _)| i);
        if pos != usize::MAX {
            taken.push(pos..pos + text.len());
        }
        for effect in make(&m)? {
            effects.push(((rank, pos), effect));
        }
        *work = regex.replacen(&snapshot, 1, "").into_owned();
    }
    Ok(())
}

/// The left of a random-effect term's `|` (whitespace stripped), read as R
/// reads it: `0` or `- 1` removes the term's intercept, `1` writes it, and it
/// is there unless removed. Returns the intercept flag and the slope
/// variables in written order, repeats dropped.
///
/// # Errors
/// [`ParseError::Syntax`] when a slope is an interaction (`x:z`, `x*z`), or
/// when the term both writes the intercept and removes it, which R would
/// resolve by term order.
fn re_lhs(lhs: &str) -> Result<(bool, Vec<String>), ParseError> {
    let removed = NO_INTERCEPT_MINUS.is_match(lhs) || NO_INTERCEPT_ZERO.is_match(lhs);
    let rest = NO_INTERCEPT_MINUS.replace_all(lhs, "$1");
    let tokens: Vec<&str> = rest.split('+').filter(|t| !t.is_empty()).collect();
    if let Some(token) = tokens.iter().find(|t| t.contains([':', '*'])) {
        return Err(ParseError::Syntax {
            pos: 0,
            msg: format!(
                "'{token}': a random slope on an interaction is not supported; compute it as a \
                 column and use that column as the slope"
            ),
        });
    }
    if removed && tokens.contains(&"1") {
        return Err(ParseError::Syntax {
            pos: 0,
            msg: format!(
                "the random-effect term '{lhs}' both writes the intercept (`1`) and removes it \
                 (`- 1` / `0`)"
            ),
        });
    }
    let vars = tokens
        .into_iter()
        .filter(|t| *t != "0" && *t != "1")
        .map(String::from)
        .collect();
    Ok((!removed, distinct(vars)))
}

/// The groupings a spelling stands for, by lme4's rule: `:` binds before
/// `/`, and `a/b` is `a` plus `a:b`. Split on `/`, the first piece is the
/// first grouping and each next grouping is the one before it plus `:` and the
/// next piece. So `a/b/c` gives `a`, `a:b`, `a:b:c`; `a:b/c` gives `a:b`,
/// `a:b:c`; and `a/b:c` gives `a`, `a:b:c`.
fn expand_grouping(spelling: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for piece in spelling.split('/') {
        let next = match out.last() {
            Some(prev) => format!("{prev}:{piece}"),
            None => piece.to_string(),
        };
        out.push(next);
    }
    out
}

/// The groupings of a `what` term (`||`, `zerocorr`), whose regex takes any
/// text as the grouping: column names joined by `:` or `/`, expanded by
/// [`expand_grouping`].
fn groupings(group: &str, what: &str) -> Result<Vec<String>, ParseError> {
    if RE_GROUPING.is_match(group) {
        Ok(expand_grouping(group))
    } else {
        Err(ParseError::Syntax {
            pos: 0,
            msg: format!("{what} takes column names joined by ':' or '/', got '{group}'"),
        })
    }
}

/// One random-effect term on the grouping `spelling`, one node per grouping
/// it stands for, in chain order: a random intercept, slopes with or
/// without it.
///
/// # Errors
/// [`ParseError::EmptySlopeTerm`], naming the spelling as written, when the
/// term removes the intercept and has no slope.
fn re_terms(
    spelling: &str,
    intercept: bool,
    vars: Vec<String>,
) -> Result<Vec<RandomEffect>, ParseError> {
    if !intercept && vars.is_empty() {
        return Err(ParseError::EmptySlopeTerm {
            group: spelling.to_string(),
        });
    }
    Ok(expand_grouping(spelling)
        .into_iter()
        .map(|group| match (intercept, vars.is_empty()) {
            (true, true) => RandomEffect::Intercept {
                group,
                parent: None,
            },
            (true, false) => RandomEffect::Slope {
                group,
                vars: vars.clone(),
            },
            (false, _) => RandomEffect::NoIntercept {
                group,
                vars: vars.clone(),
            },
        })
        .collect())
}

fn extract_random_effects(rhs: &str) -> Result<(Vec<RandomEffect>, String), ParseError> {
    let mut taken = Vec::new();
    let mut effects: Vec<((u8, usize), RandomEffect)> = Vec::new();
    let mut work = rhs.to_string();

    // Stage order below is load-bearing for MATCHING only (zerocorr and `||`
    // before the one-bar forms, the declared nest before plain intercept,
    // intercept-free before intercept, …); the final sort keyed `(rank, source
    // position)` restores formula order. Rank 0 is only for the declared nest
    // of the exact `(1|A/B)`, which keeps it first regardless of where it was
    // written: `NestedWithin` is interpreted relative to the PRIMARY grouping
    // (`materialize.rs`), so a nested term must supply the primary — pure
    // formula order would lower `y ~ (1|c1) + (1|g1/g2)` with `c1` primary and
    // hand the kernel a nested extra whose parent is not the primary. Every
    // other stage gets rank 1, its groupings crossed, so formula order holds.

    // 1. zerocorr(1+x|g): one node per grouping; the lowering splits it by column.
    extract_stage(
        rhs,
        1,
        &mut work,
        &mut taken,
        &mut effects,
        &RE_ZEROCORR,
        |m| {
            let spelling = m.get(2).unwrap().as_str();
            let groups = groupings(spelling, "zerocorr()")?;
            let (intercept, vars) = re_lhs(m.get(1).unwrap().as_str())?;
            if vars.is_empty() {
                return re_terms(spelling, intercept, vars);
            }
            Ok(groups
                .into_iter()
                .map(|group| RandomEffect::ZeroCorr {
                    group,
                    vars: vars.clone(),
                    intercept,
                })
                .collect())
        },
    )?;

    // 2. Double bar: (1+x+z||g) → (1|g) + (0+x|g) + (0+z|g), lme4's
    // `expandDoubleVerts`, per grouping; a factor's term stays one term.
    extract_stage(
        rhs,
        1,
        &mut work,
        &mut taken,
        &mut effects,
        &RE_DOUBLE_BAR,
        |m| {
            let spelling = m.get(2).unwrap().as_str();
            let groups = groupings(spelling, "'||'")?;
            let (intercept, vars) = re_lhs(m.get(1).unwrap().as_str())?;
            if vars.is_empty() {
                return re_terms(spelling, intercept, vars);
            }
            let mut out: Vec<RandomEffect> = Vec::new();
            for group in groups {
                if intercept {
                    out.push(RandomEffect::Intercept {
                        group: group.clone(),
                        parent: None,
                    });
                }
                out.extend(vars.iter().map(|v| RandomEffect::NoIntercept {
                    group: group.clone(),
                    vars: vec![v.clone()],
                }));
            }
            Ok(out)
        },
    )?;

    // 3. The declared nest (1|A/B) → two entries, parent then joined-with-parent.
    extract_stage(
        rhs,
        0,
        &mut work,
        &mut taken,
        &mut effects,
        &RE_NESTED,
        |m| {
            let parent_name = m.get(1).unwrap().as_str().to_string();
            let child_name = m.get(2).unwrap().as_str().to_string();
            Ok(vec![
                RandomEffect::Intercept {
                    group: parent_name.clone(),
                    parent: None,
                },
                RandomEffect::Intercept {
                    group: format!("{parent_name}:{child_name}"),
                    parent: Some(parent_name),
                },
            ])
        },
    )?;

    // 4. Intercept-free: (0+x|g), (-1+x|g); (0|g) and (-1|g) are empty.
    extract_stage(
        rhs,
        1,
        &mut work,
        &mut taken,
        &mut effects,
        &RE_NO_INTERCEPT,
        |m| {
            let (intercept, vars) = re_lhs(m.get(1).unwrap().as_str())?;
            re_terms(m.get(2).unwrap().as_str(), intercept, vars)
        },
    )?;

    // 5. Random slope: (1+x+y|g) — falls back to a plain Intercept if every
    // token was "1" (no non-"1" slope vars survive the filter).
    extract_stage(
        rhs,
        1,
        &mut work,
        &mut taken,
        &mut effects,
        &RE_SLOPE,
        |m| {
            let var_list_raw = m.get(1).unwrap().as_str();
            let spelling = m.get(2).unwrap().as_str();
            if var_list_raw.split('+').all(|s| s.trim().is_empty()) {
                return Err(ParseError::EmptySlopeTerm {
                    group: spelling.to_string(),
                });
            }
            let (intercept, vars) = re_lhs(&format!("1+{var_list_raw}"))?;
            re_terms(spelling, intercept, vars)
        },
    )?;

    // 5.5. Implicit-intercept slope: (x|g), (x+z|g) — equivalent to (1+x|g);
    // (x-1|g) drops the intercept. Never an intercept-only term: RE_ISLOPE's
    // body, which starts with a letter, `_`, or a `.` followed by one of those
    // (or a `.`), excludes `(1|g)` from matching in the first place.
    extract_stage(
        rhs,
        1,
        &mut work,
        &mut taken,
        &mut effects,
        &RE_ISLOPE,
        |m| {
            let (intercept, vars) = re_lhs(m.get(1).unwrap().as_str())?;
            re_terms(m.get(2).unwrap().as_str(), intercept, vars)
        },
    )?;

    // 6. Random intercept: (1|g), and crossed (1|A:B), (1|A/B/C) and deeper.
    extract_stage(rhs, 1, &mut work, &mut taken, &mut effects, &RE_INT, |m| {
        re_terms(m.get(1).unwrap().as_str(), true, Vec::new())
    })?;

    // Restore formula order (stable: a nested pair's parent stays immediately
    // before its child, and the nodes of one match — a chain's groupings, a
    // `||` term's parts — stay in emitted order, as they share one position).
    effects.sort_by_key(|(key, _)| *key);
    let effects = effects.into_iter().map(|(_, e)| e).collect();

    // Clean stray "+" — collapse "++", trim leading/trailing "+".
    let cleaned = clean_residual_plusses(&work);
    Ok((effects, cleaned))
}

fn clean_residual_plusses(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_plus = false;
    for ch in s.chars() {
        if ch == '+' {
            if !prev_plus && !out.is_empty() {
                out.push('+');
                prev_plus = true;
            }
        } else if !ch.is_whitespace() {
            out.push(ch);
            prev_plus = false;
        }
    }
    while out.starts_with('+') {
        out.remove(0);
    }
    while out.ends_with('+') {
        out.pop();
    }
    out
}

fn split_at_separator(s: &str) -> (String, String) {
    if let Some((l, r)) = s.split_once('~') {
        (l.to_string(), r.to_string())
    } else if let Some((l, r)) = s.split_once('=') {
        (l.to_string(), r.to_string())
    } else {
        (DEFAULT_RESPONSE.to_string(), s.to_string())
    }
}

// The only legitimate `-` is the fixed-intercept removal (`- 1`), which the
// caller strips via `NO_INTERCEPT_MINUS`/`NO_INTERCEPT_ZERO` before this runs
// — so by the time `find_term_removal` sees a `-`, it is always unsupported,
// including a leftover `-1` that wasn't at a term boundary (`x-10`, `x-1-z`).
fn find_term_removal(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut depth = 0i32;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'(' => depth += 1,
            b')' => depth -= 1,
            b'-' if depth == 0 => return Some(i),
            _ => {}
        }
    }
    None
}

fn parse_rhs(rhs: &str) -> Result<(Vec<String>, Vec<Term>), ParseError> {
    use std::collections::BTreeSet;

    let mut predictors: Vec<String> = Vec::new();
    let mut seen_pred: BTreeSet<String> = BTreeSet::new();
    let mut terms: Vec<Term> = Vec::new();
    let mut seen_term: BTreeSet<String> = BTreeSet::new();

    for piece in split_outside_parens(rhs) {
        let (vars, expanded) = expand_group(piece)?;
        register_vars(&vars, &mut predictors, &mut seen_pred);
        for t in expanded {
            if seen_term.insert(interaction_key(&t)) {
                terms.push(match <[String; 1]>::try_from(t) {
                    Ok([name]) => Term::Main { name },
                    Err(vars) => Term::Interaction { vars },
                });
            }
        }
    }

    Ok((predictors, terms))
}

/// `s` split on the `+` signs outside any parentheses. A stray `)` does not
/// take the depth below zero, so the piece it ends stays apart from the next.
fn split_outside_parens(s: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let (mut depth, mut start) = (0usize, 0);
    for (i, c) in s.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            '+' if depth == 0 => {
                pieces.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    pieces.push(&s[start..]);
    pieces
}

// Change together with `ident!`.
fn is_name_char(c: char) -> bool {
    c.is_ascii_alphanumeric()
        || c == '_'
        || c == '.'
        || (!c.is_ascii() && !c.is_whitespace() && !c.is_control())
}

// Change together with `ident_start!`.
fn is_name_start(c: char) -> bool {
    c == '_' || c.is_ascii_alphabetic() || (!c.is_ascii() && is_name_char(c) && !c.is_numeric())
}

/// Refuses a `1`, `0` or `-1` term directly inside a group. R's term algebra
/// carries such an intercept through `*` and `:`; this parser has no
/// intercept term to carry, and the intercept regexes in [`parse`] would read
/// it as the whole formula's. A group holding a `|` is a random-effect term
/// no regex took, left to fail as a plain syntax error.
fn check_no_intercept_in_groups(s: &str) -> Result<(), ParseError> {
    // Per open `(`: the byte its contents start at, `None` for a call.
    let mut open: Vec<Option<usize>> = Vec::new();
    let mut prev = None;
    for (i, c) in s.char_indices() {
        match c {
            '(' => open.push((!prev.is_some_and(is_name_char)).then_some(i + 1)),
            ')' => {
                if let Some(Some(start)) = open.pop() {
                    let inner = &s[start..i];
                    if !inner.contains('|')
                        && (NO_INTERCEPT_MINUS.is_match(inner)
                            || NO_INTERCEPT_ZERO.is_match(inner)
                            || EXPLICIT_INTERCEPT.is_match(inner))
                    {
                        return Err(ParseError::Syntax {
                            pos: 0,
                            msg: "the intercept (`1`, `0` or `- 1`) cannot be written inside \
                                  parentheses"
                                .into(),
                        });
                    }
                }
            }
            _ => {}
        }
        prev = Some(c);
    }
    Ok(())
}

/// One fixed term as its variable names.
type TermVars = Vec<String>;

/// The most terms one piece may expand to. `*` and `^` double the term list
/// per variable, so a short formula can ask for millions of terms before any
/// data is read; no fit has this many.
const MAX_TERMS: usize = 10_000;

/// The error of a piece past [`MAX_TERMS`].
fn too_many_terms(piece: &str) -> ParseError {
    ParseError::Syntax {
        pos: 0,
        msg: format!("'{piece}' expands to more than {MAX_TERMS} terms"),
    }
}

/// The deepest nesting of parentheses in one piece. The reader recurses once
/// per level, and a stack overflow would end the process past any error.
const MAX_DEPTH: usize = 200;

/// One piece of the fixed part (see [`split_outside_parens`]), desugared by
/// R's term algebra (`EncodeVars` in R's `model.c`): `+` joins two term
/// lists, `l:r` is every term of `l` with every term of `r`, `l*r` is
/// `l + r + l:r`, and `l^k` is every interaction of `l`'s terms up to order
/// `k`, each step dropping a term already listed. `^` binds tighter than `:`,
/// `:` tighter than `*`, and `*` tighter than `+`, as in R. Returns the
/// variables in written order, which is how R numbers them, and the terms
/// stably sorted by degree, R's order: `a*b*c*d` gives `a b c d`, then
/// `a:b a:c b:c a:d b:d c:d`, and so on (`CrossTerms` appends each new
/// variable's products after everything before it).
fn expand_group(piece: &str) -> Result<(Vec<String>, Vec<TermVars>), ParseError> {
    let mut p = GroupParser {
        s: piece,
        pos: 0,
        depth: 0,
        vars: Vec::new(),
    };
    let mut terms = p.sum()?;
    if p.pos < piece.len() {
        // `sum` stops early only at a `)`, here one with no `(`.
        return Err(p.unbalanced());
    }
    terms.sort_by_key(Vec::len);
    Ok((distinct(p.vars), terms))
}

/// A recursive-descent reader of one piece, one method per precedence level.
struct GroupParser<'a> {
    s: &'a str,
    /// Byte offset of the next unread character.
    pos: usize,
    /// Open parentheses around `pos`, at most [`MAX_DEPTH`].
    depth: usize,
    /// Every variable name read, in written order, repeats included.
    vars: Vec<String>,
}

impl GroupParser<'_> {
    fn peek(&self) -> Option<char> {
        self.s[self.pos..].chars().next()
    }

    fn syntax(&self, what: &str) -> ParseError {
        ParseError::Syntax {
            pos: 0,
            msg: format!("{what} in term '{}'", self.s),
        }
    }

    fn unbalanced(&self) -> ParseError {
        self.syntax("unbalanced parentheses")
    }

    fn sum(&mut self) -> Result<Vec<TermVars>, ParseError> {
        let mut out = self.product()?;
        while self.peek() == Some('+') {
            self.pos += 1;
            out.extend(self.product()?);
            out = drop_repeats(out);
            if out.len() > MAX_TERMS {
                return Err(too_many_terms(self.s));
            }
        }
        if self.peek() == Some('-') {
            return Err(ParseError::TermRemovalUnsupported);
        }
        Ok(out)
    }

    fn product(&mut self) -> Result<Vec<TermVars>, ParseError> {
        let mut out = self.interaction()?;
        while self.peek() == Some('*') {
            self.pos += 1;
            let right = self.interaction()?;
            let both = interact(&out, &right, self.s)?;
            out.extend(right);
            out.extend(both);
            out = drop_repeats(out);
            if out.len() > MAX_TERMS {
                return Err(too_many_terms(self.s));
            }
        }
        Ok(out)
    }

    fn interaction(&mut self) -> Result<Vec<TermVars>, ParseError> {
        let mut out = self.power()?;
        while self.peek() == Some(':') {
            self.pos += 1;
            out = interact(&out, &self.power()?, self.s)?;
        }
        Ok(out)
    }

    /// `base^k` as R's `PowerTerms` builds it: `k − 1` times, every term of
    /// the base with every term of the list so far, base in the outer loop.
    /// R refuses a power below 2.
    fn power(&mut self) -> Result<Vec<TermVars>, ParseError> {
        let base = self.atom()?;
        if self.peek() != Some('^') {
            return Ok(base);
        }
        self.pos += 1;
        let start = self.pos;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.pos += 1;
        }
        let k = match self.s[start..self.pos].parse::<u64>() {
            Ok(k) if k >= 2 => k,
            _ => return Err(self.syntax("invalid power (an integer of 2 or more after '^')")),
        };
        let mut out = base.clone();
        for _ in 1..k {
            let next = interact(&base, &out, self.s)?;
            // A list the step leaves unchanged stays so: stop there rather
            // than run out a large power.
            if next == out {
                break;
            }
            out = next;
        }
        Ok(out)
    }

    fn atom(&mut self) -> Result<Vec<TermVars>, ParseError> {
        match self.peek() {
            Some('-') => Err(ParseError::TermRemovalUnsupported),
            Some('(') => {
                self.pos += 1;
                if self.peek() == Some(')') {
                    return Err(self.syntax("empty parentheses"));
                }
                if self.depth == MAX_DEPTH {
                    return Err(self.syntax(&format!("more than {MAX_DEPTH} nested parentheses")));
                }
                self.depth += 1;
                let inner = self.sum()?;
                self.depth -= 1;
                if self.peek() != Some(')') {
                    return Err(self.unbalanced());
                }
                self.pos += 1;
                Ok(inner)
            }
            _ => {
                let name = self.name()?;
                self.vars.push(name.clone());
                Ok(vec![vec![name]])
            }
        }
    }

    /// A variable name or a call (`log(x)`), checked as a plain term is.
    fn name(&mut self) -> Result<String, ParseError> {
        let start = self.pos;
        // Only a call's `(` gets here: `atom` takes a group's.
        let mut depth = 0usize;
        while let Some(c) = self.peek() {
            match c {
                '(' => depth += 1,
                ')' if depth == 0 => break,
                ')' => depth -= 1,
                '+' | '*' | ':' | '-' | '^' if depth == 0 => break,
                _ => {}
            }
            self.pos += c.len_utf8();
        }
        if depth > 0 {
            return Err(self.unbalanced());
        }
        match &self.s[start..self.pos] {
            "" => Err(self.syntax("missing variable name")),
            name => parse_single_identifier(name),
        }
    }
}

/// Every term of `left` with every term of `right`, `left` in the outer loop
/// (R's `InteractTerms`). A variable in both is listed once. `piece` names
/// the error past [`MAX_TERMS`], checked before the product is built.
fn interact(
    left: &[TermVars],
    right: &[TermVars],
    piece: &str,
) -> Result<Vec<TermVars>, ParseError> {
    if left.len().saturating_mul(right.len()) > MAX_TERMS {
        return Err(too_many_terms(piece));
    }
    let both = left
        .iter()
        .flat_map(|l| {
            right
                .iter()
                .map(move |r| distinct(l.iter().chain(r).cloned().collect()))
        })
        .collect();
    Ok(drop_repeats(both))
}

/// `terms` without the repeat listings of a term, the first kept (R's
/// `TrimRepeats`).
fn drop_repeats(mut terms: Vec<TermVars>) -> Vec<TermVars> {
    let mut seen = std::collections::BTreeSet::new();
    terms.retain(|t| seen.insert(interaction_key(t)));
    terms
}

/// An interaction's identity for deduplication. R's `terms.formula` codes a
/// term as the set of variables it contains, so `g:f` is the term `f:g`
/// already written and is dropped, keeping the first spelling and its
/// position. Sorting the names makes the key independent of written order;
/// no identifier contains `:`, so the joined key cannot collide with a main
/// effect's.
fn interaction_key(vars: &[String]) -> String {
    let mut sorted: Vec<&str> = vars.iter().map(String::as_str).collect();
    sorted.sort_unstable();
    sorted.join(":")
}

/// A term's variables with repeats dropped, first occurrence kept. R codes a
/// term as a set of variables, so `x:x` is the main effect `x`, `f:g:f` is
/// `f:g`, and `x*z*x` is `x*z`.
fn distinct(mut vars: Vec<String>) -> Vec<String> {
    let mut seen = std::collections::BTreeSet::new();
    vars.retain(|v| seen.insert(v.clone()));
    vars
}

fn parse_single_identifier(s: &str) -> Result<String, ParseError> {
    if is_identifier(s) || parse_transform(s).is_some() {
        Ok(s.to_string())
    } else {
        Err(ParseError::Syntax {
            pos: 0,
            msg: format!("expected identifier, got '{s}'"),
        })
    }
}

/// A whitelisted single-column transform. The whitelist is deliberately
/// closed: R's `poly()` defaults to orthogonal polynomials, so emitting raw
/// powers under its name would claim R's column name for a different column.
/// `I(x^k)` covers the same
/// models with an honest name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Transform {
    Log,
    Sqrt,
    Exp,
    /// `I(x^k)`, `k ≥ 2`.
    Pow(u32),
}

static TRANSFORM_CALL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(concat!(r"^(log|sqrt|exp)\((", ident!(), r")\)$")).unwrap());
static TRANSFORM_POW: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(concat!(r"^I\((", ident!(), r")\^([2-9]|[1-9][0-9])\)$")).unwrap());

/// `log(x)` / `sqrt(x)` / `exp(x)` / `I(x^k)` with a single bare column name
/// inside → the transform and that name. The spelling is used verbatim as the
/// design column name, which equals what R's `model.matrix` deparses
/// (whitespace was stripped by `parse`).
pub(super) fn parse_transform(s: &str) -> Option<(Transform, &str)> {
    if let Some(m) = TRANSFORM_CALL.captures(s) {
        let t = match m.get(1).unwrap().as_str() {
            "log" => Transform::Log,
            "sqrt" => Transform::Sqrt,
            _ => Transform::Exp,
        };
        return Some((t, m.get(2).unwrap().as_str()));
    }
    let m = TRANSFORM_POW.captures(s)?;
    let k: u32 = m.get(2).unwrap().as_str().parse().ok()?;
    Some((Transform::Pow(k), m.get(1).unwrap().as_str()))
}

// The same class as `ident!`; change together.
fn is_identifier(s: &str) -> bool {
    let mut chars = s.chars().peekable();
    match chars.next() {
        Some(c) if is_name_start(c) => {}
        // `.x` and `..x` are names; `.` alone (R's "all other columns") and `.5` are not.
        Some('.') if chars.peek().is_some_and(|&c| c == '.' || is_name_start(c)) => {}
        _ => return false,
    }
    chars.all(is_name_char)
}

fn register_vars(
    vars: &[String],
    predictors: &mut Vec<String>,
    seen: &mut std::collections::BTreeSet<String>,
) {
    for v in vars {
        if seen.insert(v.clone()) {
            predictors.push(v.clone());
        }
    }
}
