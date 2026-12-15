//! Tier 2 — the cross-engine tier.
//!
//! Asserts the crate against the frozen lme4 / MASS / GLMMadaptive / glmmTMB references
//! at the class bands (`oracle_support::class`, `validation/grid/tol.R`): 83 goldens in `validation/goldens/` plus
//! the weights tier (rungs 29-43) in `validation/goldens/weights/`, and the
//! survey tier's 17 WeMix fits in `validation/goldens/survey/` (`survey_corpus`).
//! Reads frozen JSON, so it needs neither R nor Julia at runtime — but it refits
//! all 115, so it is off by default:
//!
//! ```sh
//! cargo test --features oracle-tests
//! ```
//!
//! A failure here means glmm and the reference no longer agree within the
//! band of the comparison's class. There are exactly three honest endings: a bug in glmm
//! (fix it), a documented expected divergence (add the entry), or
//! a reference-vs-reference gap. Widening a band
//! to make red go green is none of them.
//!
//! This is NOT `validation/grid/run.sh`, which refits the external oracles to check
//! what they say today. Different claims, both kept.
#![cfg(feature = "oracle-tests")]

mod oracle_support;

use glmm::WaldSe;
use oracle_support::class::{assert_loglik_not_worse, NO_SE_REL, SE_FRAC};
use oracle_support::{
    align_coefs, assert_abs, assert_coefs, assert_rel, load_golden, refit, refit_with, tol, Golden,
};
use serde_json::Value;

/// The goldens whose reference maximises a different objective from glmm's
/// (`objective_differs`), pinned by name, and each with a twin in the corpus —
/// glmmTMB (`_tmb`) for the lme4 GLMMs, the ML-dispersion GLM (`_ml`) for the
/// `stats::glm` Gamma GLMs — since the twin is what gates glmm's deviance on
/// that data and model.
#[test]
fn objective_differs_matches_the_pinned_goldens() {
    let expect = [
        ("cbpp_probit_glmm", "_tmb"),
        ("sim_cloglog_glmm", "_tmb"),
        ("sim_gamma_glmm", "_tmb"),
        ("sim_gamma_inv_glmm", "_tmb"),
        ("sim_sparse_gamma", "_tmb"),
        ("sim_nb_glmm", "_tmb"),
        ("sim_nb_nested_glmm", "_tmb"),
        ("sim_sparse_nb", "_tmb"),
        ("sim_gamma_glm", "_ml"),
        ("sim_gamma_inv_glm", "_ml"),
        ("sim_scale_gamma_inv_glm", "_ml"),
        // Weights tier: no twin. Its precision loglik is gated against R
        // directly by `fit::glm_tests::fit_glm_gamma_weighted_matches_r`.
        ("glm_gamma", ""),
    ];
    let names: std::collections::BTreeSet<String> =
        corpus().into_iter().map(|(g, _)| g.name).collect();
    for (g, _) in corpus() {
        assert_eq!(
            objective_differs(&g).is_some(),
            expect.iter().any(|(n, _)| *n == g.name),
            "{}: objective_differs disagrees with the pinned set",
            g.name
        );
    }
    for (n, suffix) in expect.into_iter().filter(|(_, s)| !s.is_empty()) {
        let twin = format!("{n}{suffix}");
        assert!(names.contains(&twin), "{n}: no twin `{twin}` in the corpus");
        let t = load_golden(&twin);
        let engine = match suffix {
            "_tmb" => "glmmTMB::glmmTMB",
            _ => "stats::glm+ML-dispersion",
        };
        assert_eq!(t.engine, engine, "{twin}: twin is not a {engine} golden");
        assert!(
            objective_differs(&t).is_none(),
            "{twin}: the twin must stay in the deviance gate"
        );
    }
}

/// Why a golden's deviance cannot be compared with glmm's, when it cannot.
///
/// lme4's `glmer` builds the Laplace log-determinant from the expected (Fisher)
/// weight, and on a non-canonical link that is not the curvature of the
/// integrand at the mode, so its logLik is a different function of the
/// parameters; on Gamma it also plugs in its `pwrss/n` scale instead of
/// maximising over φ. glmm maximises the Laplace approximation itself, and gates
/// its deviance and its parameters against the glmmTMB twin of each such golden
/// (`params_on_twin`): parameters at another objective's optimum say nothing
/// about glmm's fit.
///
/// `stats::glm`'s Gamma logLik plugs in `D/Σw` for φ; glmm's is maximised at
/// the ML φ̂, and is gated against the `_ml` twin (same β, ML φ̂ as `dispersion`;
/// its `se` is a different quantity from glmm's Pearson-scaled SE and stays
/// unasserted).
fn objective_differs(g: &Golden) -> Option<&'static str> {
    if g.kind == "glm" && g.family == "gamma" && g.weights_suite {
        return Some(
            "R's logLik.glm multiplies each row's log-density by its weight and \
             plugs in D/Σw for φ; glmm maximises the precision-weighted \
             likelihood (row i's shape wᵢ/φ), a different function of the \
             parameters — gated against R directly by \
             fit_glm_gamma_weighted_matches_r",
        );
    }
    if g.kind == "glm" && g.family == "gamma" && g.engine == "stats::glm" {
        return Some(
            "stats::glm: Gamma logLik at the D/Σw plug-in, not the ML φ̂ — deviance \
             gated on the `_ml` twin",
        );
    }
    if g.kind != "glmm" || !g.engine.starts_with("lme4::") {
        return None;
    }
    let link = g.link.as_str().unwrap_or("");
    match (g.family.as_str(), link) {
        ("gamma", _) => Some(
            "lme4: Fisher-weight Laplace with the pwrss/n plug-in Gamma scale — deviance \
             gated on the `_tmb` twin",
        ),
        ("negbin", _) | ("binomial", "probit" | "cloglog") => Some(
            "lme4: Fisher-weight Laplace on a non-canonical link — deviance gated on the \
             `_tmb` twin",
        ),
        _ => None,
    }
}

/// The whole cross-engine corpus: the `m3_goldens` tree plus the prior-weights
/// suite. Two frozen reference trees, one set of assertions.
fn corpus() -> Vec<(Golden, Vec<String>)> {
    let mut all = m3_corpus();
    let weights = weights_corpus();
    assert_eq!(weights.len(), 15, "weights tier lost a rung");
    all.extend(weights);
    all
}

fn factors_of(spec: &Value) -> Vec<String> {
    spec["factors"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|f| f.as_str().expect("factor name").to_string())
                .collect()
        })
        .unwrap_or_default()
}

/// A manifest `m3_goldens` entry whose reference JSON has not been generated yet:
/// `pending_reference` carries the reason as a non-empty string.
///
/// Registering a spec and freezing its reference are two separate acts, and the
/// spec has to land FIRST — `validation/tools/goldens_agq.R` reads the manifest to know
/// what to fit, so there is no ordering in which the JSON can exist before the
/// entry does. Without this flag that gap makes [`m3_corpus`] panic on a missing
/// file and takes the whole 56-golden tier down with it, which is the opposite of
/// what a not-yet-frozen addition should cost. Flagged entries are skipped here
/// and reported by `all_goldens_are_registered` (through [`pending_specs`]), which also stops
/// the flag outliving the JSON's arrival: once the reference exists, the field
/// must go, and removing it is what puts the golden under Tier 2.
fn is_pending(spec: &Value) -> bool {
    spec["pending_reference"]
        .as_str()
        .is_some_and(|r| !r.is_empty())
}

/// The `validation/goldens/` tree, with the manifest's factor list. The manifest is
/// the registry: a golden that no script can regenerate is not an
/// oracle, so anything in `validation/goldens/` must appear in `m3_goldens`, and
/// `all_goldens_are_registered` holds that line. Entries still awaiting their
/// reference are excluded ([`is_pending`]).
fn m3_corpus() -> Vec<(Golden, Vec<String>)> {
    let manifest: Value = serde_json::from_str(include_str!("../../validation/manifest.json"))
        .expect("manifest parses");
    let specs = manifest["m3_goldens"]
        .as_array()
        .expect("manifest has m3_goldens");
    specs
        .iter()
        .filter(|s| !is_pending(s))
        .map(|s| {
            let name = s["name"].as_str().expect("spec has a name");
            let path = format!(
                "{}/../validation/goldens/{name}.json",
                env!("CARGO_MANIFEST_DIR")
            );
            let raw = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
            let mut golden: Golden =
                serde_json::from_str(&raw).unwrap_or_else(|e| panic!("{name}: {e}"));
            golden.source = path;
            golden.reml = s["reml"].as_bool();
            golden.glmm_formula = s["glmm_formula"].as_str().map(str::to_string);
            (golden, factors_of(s))
        })
        .collect()
}

/// The weights tier (rungs 29-43 of `validation/manifest.json`), read from
/// `validation/goldens/weights/`, where `validation/tools/goldens_weights.R` writes
/// them. A subdirectory keeps them out of the top-level scan of
/// `all_goldens_are_registered`: they are registered as `datasets` rows, not as
/// `m3_goldens` entries.
///
/// Its result JSONs use the harness's own field names (`dataset`, no `kind`, no
/// `r_formula` — the model lives in the manifest, not the result). The three
/// keys are injected here, in one visible place, so `Golden` stays strict for
/// both trees.
fn weights_corpus() -> Vec<(Golden, Vec<String>)> {
    let dir = format!("{}/../validation", env!("CARGO_MANIFEST_DIR"));
    let manifest: Value = serde_json::from_str(include_str!("../../validation/manifest.json"))
        .expect("manifest parses");
    manifest["datasets"]
        .as_array()
        .expect("manifest has datasets")
        .iter()
        .filter(|s| s["tier"].as_str() == Some("weights"))
        .map(|s| {
            let name = s["name"].as_str().expect("spec has a name");
            let path = format!("{dir}/goldens/weights/{name}.json");
            let raw = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
            let mut v: Value = serde_json::from_str(&raw).unwrap_or_else(|e| panic!("{name}: {e}"));
            let r_formula = s["r_formula"].clone();
            let obj = v.as_object_mut().expect("result is an object");
            obj.insert("name".into(), s["name"].clone());
            obj.insert("data".into(), s["name"].clone());
            obj.insert("kind".into(), kind_of(s).into());
            obj.insert("r_formula".into(), r_formula);
            let mut golden: Golden =
                serde_json::from_value(v).unwrap_or_else(|e| panic!("{name}: {e}"));
            golden.source = path;
            golden.csv = Some(format!("{dir}/data/simulated/{name}.csv"));
            golden.weights_col = s["weights_col"].as_str().map(str::to_string);
            golden.weights_suite = true;
            (golden, factors_of(s))
        })
        .collect()
}

/// One row of the survey tier: the WeMix reference with the manifest row's
/// model, the row's factors, and the two reference fields outside `estimates`.
struct SurveyCell {
    golden: Golden,
    factors: Vec<String>,
    /// WeMix's pseudo-log-likelihood at its optimum, every constant kept:
    /// the golden's `lnlf` where it has one, else its `lnl`.
    lnl: f64,
    /// WeMix's SE of each variance parameter by WeMix's name; null on a cell
    /// where WeMix gives no SEs.
    se_vars: std::collections::BTreeMap<String, Option<f64>>,
}

/// The survey tier: the `datasets` rows of `validation/manifest.json` with
/// `tier: "survey"`, each read from `validation/goldens/survey/`, where
/// `validation/tools/goldens_survey.R` writes them from WeMix 4.0.3. As in
/// [`weights_corpus`], the keys the result does not carry are injected here.
fn survey_cells() -> Vec<SurveyCell> {
    let dir = format!("{}/../validation", env!("CARGO_MANIFEST_DIR"));
    let manifest: Value = serde_json::from_str(include_str!("../../validation/manifest.json"))
        .expect("manifest parses");
    manifest["datasets"]
        .as_array()
        .expect("manifest has datasets")
        .iter()
        .filter(|s| s["tier"].as_str() == Some("survey"))
        .map(|s| {
            let name = s["name"].as_str().expect("spec has a name");
            let path = format!("{dir}/goldens/survey/{name}.json");
            let raw = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
            let mut v: Value = serde_json::from_str(&raw).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(
                v["lnl_constants"], "full",
                "{name}: the deviance gate compares glmm's loglik, which keeps every \
                 constant, with WeMix's lnl as is"
            );
            assert_eq!(
                v["nquad"], s["nagq"],
                "{name}: WeMix's nQuad is not the row's nagq"
            );
            for key in v["estimates"].as_object().expect("estimates object").keys() {
                assert!(
                    ["beta", "se", "varcomp", "sigma"].contains(&key.as_str()),
                    "{name}: estimates.{key} is read by no assertion"
                );
            }
            let lnl = v
                .get("lnlf")
                .unwrap_or(&v["lnl"])
                .as_f64()
                .unwrap_or_else(|| panic!("{name}: no lnl"));
            let se_vars = serde_json::from_value(v["se_vars"].clone())
                .unwrap_or_else(|e| panic!("{name}: se_vars: {e}"));
            let obj = v.as_object_mut().expect("result is an object");
            obj.insert("name".into(), s["name"].clone());
            obj.insert("data".into(), s["name"].clone());
            obj.insert("kind".into(), kind_of(s).into());
            obj.insert("r_formula".into(), s["r_formula"].clone());
            // WeMix reports no singularity flag; nothing reads this one.
            obj.insert("singular".into(), false.into());
            let mut golden: Golden =
                serde_json::from_value(v).unwrap_or_else(|e| panic!("{name}: {e}"));
            golden.source = path;
            golden.csv = Some(format!("{dir}/data/simulated/{name}.csv"));
            golden.reml = s["reml"].as_bool();
            golden.nagq = s["nagq"].as_u64().map_or(1, |k| k as u8);
            let cols = s["survey_weights"]
                .as_array()
                .unwrap_or_else(|| panic!("{name}: survey_weights"));
            let col = |c: &serde_json::Value| {
                let c = c.as_str();
                c.unwrap_or_else(|| panic!("{name}: survey_weights"))
                    .to_string()
            };
            golden.survey_cols = Some(cols.iter().map(col).collect());
            SurveyCell {
                golden,
                factors: factors_of(s),
                lnl,
                se_vars,
            }
        })
        .collect()
}

/// WeMix's name for the survey parameter `name` ([`glmm::SurveyInfo::names`])
/// (`cov[g][r,c]` for grouping `g`) of a fit whose groupings, in declaration
/// order, are `blocks`, each its name and random-effect terms; `None` for a
/// fixed effect, whose SE is WeMix's `se`. WeMix names a
/// Gaussian fit's variances from `$varDF` (`g.x`, the covariance `g.x.(Intercept)`,
/// `Residual`) and every other fit's from `$var_theta` (`g:x`, the covariance
/// `g:(Intercept):x`), as `validation/tools/goldens_survey.R` records them.
fn wemix_name(name: &str, blocks: &[(&str, &[String])], gaussian: bool) -> Option<String> {
    if name.starts_with("beta[") {
        return None;
    }
    if name == "sigma2" {
        return Some("Residual".into());
    }
    let (g, rc) = name
        .strip_prefix("cov[")
        .and_then(|s| s.strip_suffix(']'))
        .and_then(|s| s.split_once("]["))
        .unwrap_or_else(|| panic!("unknown survey parameter {name}"));
    let (r, c) = rc
        .split_once(',')
        .unwrap_or_else(|| panic!("unknown survey parameter {name}"));
    let (group, terms) = blocks[g.parse::<usize>().expect("a grouping index")];
    let t = |i: &str| terms[i.parse::<usize>().expect("an index")].as_str();
    Some(match (r == c, gaussian) {
        (true, true) => format!("{group}.{}", t(r)),
        (true, false) => format!("{group}:{}", t(r)),
        (false, true) => format!("{group}.{}.{}", t(r), t(c)),
        (false, false) => format!("{group}:{}:{}", t(c), t(r)),
    })
}

/// The two cells on which WeMix gives no SEs. On a two-effect binomial or
/// Poisson fit with non-integer group weights WeMix raises each entry of the
/// group's Cholesky block to the power `w2`, a negative entry gives NaN, and
/// so does every score and the sandwich (`validation/tools/goldens_survey.R`).
/// Their deviance, β and variance components are compared; their SEs are not.
const SURVEY_NO_REFERENCE_SE: [&str; 2] = ["svy_bin_slope", "svy_poi_slope"];

/// glmm's survey-weighted fit against WeMix 4.0.3 on the 17 cells of the
/// survey tier, at two, three and four levels. The pseudo-deviance gates hard (equal or better within the
/// DEVIANCE band; many units either way is a convention mismatch); β, the
/// SEs, σ̂ and the variance components are sanity checks at their class
/// bands, registry-backed as in [`goldens_agree_with_the_references`]. The
/// variance SEs pair with WeMix's by name ([`wemix_name`]), never by position.
#[test]
fn survey_corpus() {
    use oracle_support::divergence;
    let cells = survey_cells();
    assert_eq!(cells.len(), 17, "survey tier lost a cell");
    let mut no_se = Vec::new();
    for c in &cells {
        let g = &c.golden;
        let name = &g.name;
        let factor_refs: Vec<&str> = c.factors.iter().map(String::as_str).collect();
        let (f, cols, groups) = refit(g, &factor_refs);
        assert!(f.converged(), "{name}: glmm did not converge");
        if !g.converged {
            eprintln!("WEMIX-NOT-CONVERGED {name}: WeMix stopped short of its optimum");
        }
        assert_loglik_not_worse(f.loglik(), c.lnl, &format!("{name}: deviance"));

        let align = align_coefs(&cols, &g.coef_names, f.aliased(), name);
        assert_coefs(
            f.beta(),
            Some(f.se()),
            f.aliased(),
            &align,
            &g.estimates.beta,
            SE_FRAC,
            &format!("{name}: beta"),
        );
        if let Some(sigma) = g.estimates.sigma {
            assert_rel(
                f.dispersion().sqrt(),
                sigma,
                NO_SE_REL,
                &format!("{name}: sigma"),
            );
        }
        assert_eq!(
            groups.len(),
            c.factors.len(),
            "{name}: one grouping per level above the rows"
        );
        for (gi, group) in groups.iter().enumerate() {
            let block = g.estimates.block(group);
            let (sds, corr) = f.stddev_corr(gi);
            assert_eq!(block.stddev.len(), sds.len(), "{name}: {group} block width");
            assert_eq!(
                block.terms.len(),
                sds.len(),
                "{name}: {group} RE term count"
            );
            for (t, (&got, &want)) in sds.iter().zip(&block.stddev).enumerate() {
                assert_rel(
                    got,
                    want,
                    NO_SE_REL,
                    &format!("{name}: stddev[{group}.{t}]"),
                );
            }
            let want_corr = block.corr.as_ref().expect("WeMix writes corr");
            for a in 0..sds.len() {
                for b in (a + 1)..sds.len() {
                    // A correlation with a member whose stddev is exactly 0
                    // is undefined (glmm reports 0/0 = NaN), as in
                    // `goldens_agree_with_the_references`.
                    if sds[a] == 0.0 || sds[b] == 0.0 {
                        continue;
                    }
                    assert_abs(
                        corr[a][b],
                        want_corr[a][b],
                        NO_SE_REL,
                        &format!("{name}: corr[{group}.{a}][{b}]"),
                    );
                }
            }
        }

        // Each variance SE of glmm with WeMix's of the same name, before the
        // no-SE skip, so every cell's names are paired.
        let info = f
            .survey()
            .unwrap_or_else(|| panic!("{name}: no survey info"));
        let k = info.names().len();
        let gaussian = g.family == "gaussian";
        let blocks: Vec<(&str, &[String])> = groups
            .iter()
            .map(|gr| (gr.as_str(), g.estimates.block(gr).terms.as_slice()))
            .collect();
        let pairs: Vec<(String, f64, Option<f64>)> = info
            .names()
            .iter()
            .enumerate()
            .filter_map(|(i, pname)| {
                let wname = wemix_name(pname, &blocks, gaussian)?;
                let want = *c.se_vars.get(&wname).unwrap_or_else(|| {
                    panic!("{name}: glmm's {pname} is WeMix's {wname}, which the reference lacks")
                });
                Some((wname, info.vcov()[i * k + i].sqrt(), want))
            })
            .collect();
        // WeMix's names of the parameters of a block with a stddev at 0.
        let held: std::collections::BTreeSet<String> = info
            .names()
            .iter()
            .filter(|pname| {
                let g = pname
                    .strip_prefix("cov[")
                    .and_then(|s| s.split(']').next())
                    .and_then(|g| g.parse::<usize>().ok());
                g.is_some_and(|g| f.stddev_corr(g).0.contains(&0.0))
            })
            .filter_map(|pname| wemix_name(pname, &blocks, gaussian))
            .collect();
        let paired: std::collections::BTreeSet<&String> = pairs.iter().map(|p| &p.0).collect();
        assert_eq!(
            paired.len(),
            c.se_vars.len(),
            "{name}: reference variance SEs no glmm parameter pairs with: {:?}",
            c.se_vars
                .keys()
                .filter(|n| !paired.contains(n))
                .collect::<Vec<_>>()
        );

        // A cell has every reference SE or none.
        let se = g.estimates.se.as_ref().expect("WeMix writes se");
        let n_null = se.iter().filter(|s| s.is_none()).count()
            + c.se_vars.values().filter(|s| s.is_none()).count();
        if n_null > 0 {
            assert_eq!(
                n_null,
                se.len() + c.se_vars.len(),
                "{name}: some reference SEs are null, not all"
            );
            no_se.push(name.as_str());
            eprintln!("SE-NA {name}: WeMix gives no SEs; deviance, beta, varcomp only");
            continue;
        }
        assert_coefs(
            f.se(),
            None,
            f.aliased(),
            &align,
            se,
            NO_SE_REL,
            &format!("{name}: se"),
        );
        for (wname, got, want) in &pairs {
            // glmm holds a variance at 0 with its covariances and gives them
            // no SE (NaN); WeMix stops on a small positive value.
            if got.is_nan() && held.contains(wname) {
                eprintln!(
                    "SE-HELD {name}: {wname} is held at 0 by glmm (SE NaN); WeMix's SE {want:?}"
                );
                continue;
            }
            assert_rel(
                *got,
                want.expect("non-null"),
                NO_SE_REL,
                &format!("{name}: se_vars[{wname}]"),
            );
        }
    }
    assert_eq!(
        no_se, SURVEY_NO_REFERENCE_SE,
        "the cells without reference SEs changed"
    );
    // A registry entry for a survey cell that no longer fires is stale.
    let reg = divergence::registry();
    let fired = reg.fired();
    for e in reg.scoped() {
        if cells.iter().any(|c| c.golden.name == e.cell) {
            assert!(fired.contains(&e.id), "{}: stale divergence entry", e.id);
        }
    }
}

/// The `unit_identity` gate of the weights tier: on a row whose manifest `gate`
/// is `unit_identity` (`all_ones`), every prior weight is exactly 1, and the fit
/// with those weights is the fit without weights, bit for bit. Bitwise, not a
/// band, because nothing on the weighted path can round at unit weights: the
/// weight scale (`family::weight_scale`, the power of two nearest the
/// geometric mean of w) is exactly 1, the dense LMM accumulator's weighted
/// instance (`LmmSuffStats::add_rows_multi`) multiplies by `√wᵢ = 1` and adds
/// `wᵢ = 1`, both exact, and the weighted log-density's `−Σ log wᵢ` added to
/// the deviance is exactly 0. The unweighted fit runs another instance of
/// `add_rows_multi` (unit weights, a fixed row width), which performs the same
/// operations in the same order without the multiplications by 1. The other
/// `gate` value, `dropped_rows`, is checked by `tools/goldens_weights.R` when it
/// writes the reference; any other value fails here, so no gate goes unread.
#[test]
fn unit_weights_reproduce_the_unweighted_fit() {
    let manifest: Value = serde_json::from_str(include_str!("../../validation/manifest.json"))
        .expect("manifest parses");
    let mut gated = Vec::new();
    for s in manifest["datasets"]
        .as_array()
        .expect("manifest has datasets")
        .iter()
        .filter(|s| s["tier"].as_str() == Some("weights"))
    {
        let name = s["name"].as_str().expect("row has a name");
        match s["gate"].as_str() {
            None | Some("dropped_rows") => {}
            Some("unit_identity") => gated.push(name.to_string()),
            Some(other) => panic!("{name}: unknown weights-tier gate {other}"),
        }
    }
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let mut checked = 0;
    for (mut g, factors) in weights_corpus() {
        if !gated.contains(&g.name) {
            continue;
        }
        let name = g.name.clone();
        let col = g
            .weights_col
            .clone()
            .unwrap_or_else(|| panic!("{name}: a unit_identity row names its weights_col"));
        let csv = g.csv.clone().expect("a weights-tier golden has its CSV");
        let raw = std::fs::read_to_string(&csv).unwrap_or_else(|e| panic!("{csv}: {e}"));
        let mut lines = raw.lines().filter(|l| !l.trim().is_empty());
        let header: Vec<&str> = lines
            .next()
            .expect("CSV has a header")
            .split(',')
            .map(|h| h.trim().trim_matches('"'))
            .collect();
        let wi = header
            .iter()
            .position(|h| *h == col)
            .unwrap_or_else(|| panic!("{name}: no column {col}"));
        let n_rows = lines
            .map(|l| {
                let w: f64 = l
                    .split(',')
                    .nth(wi)
                    .expect("weight cell")
                    .trim()
                    .parse()
                    .unwrap();
                assert_eq!(w, 1.0, "{name}: a weight of {w}, not 1");
            })
            .count();
        assert!(n_rows > 0, "{name}: no rows");

        let factor_refs: Vec<&str> = factors.iter().map(String::as_str).collect();
        let (weighted, ..) = refit(&g, &factor_refs);
        g.weights_col = None;
        let (plain, ..) = refit(&g, &factor_refs);
        let varcorr = |f: &glmm::Fit| {
            let blocks: Vec<f64> = (0..f.n_groupings()).flat_map(|g| f.varcorr(g)).collect();
            bits(&blocks)
        };
        assert_eq!(bits(weighted.beta()), bits(plain.beta()), "{name}: beta");
        assert_eq!(bits(weighted.se()), bits(plain.se()), "{name}: se");
        assert_eq!(bits(weighted.vcov()), bits(plain.vcov()), "{name}: vcov");
        assert_eq!(varcorr(&weighted), varcorr(&plain), "{name}: varcorr");
        assert_eq!(
            weighted.dispersion().to_bits(),
            plain.dispersion().to_bits(),
            "{name}: dispersion"
        );
        assert_eq!(
            weighted.deviance().to_bits(),
            plain.deviance().to_bits(),
            "{name}: deviance"
        );
        assert_eq!(weighted.n_eval(), plain.n_eval(), "{name}: n_eval");
        assert_eq!(
            (weighted.converged(), weighted.singular()),
            (plain.converged(), plain.singular()),
            "{name}: flags"
        );
        checked += 1;
    }
    assert_eq!(
        (checked, gated.len()),
        (1, 1),
        "unit_identity rows: {checked} checked of {gated:?}"
    );
}

/// The `kind` the weights manifest does not record, on the weights-tier references' own
/// branch structure: Gaussian goes to `lm`/`lmer` (which report `sigma` and a
/// plain `se`), anything else to `glm`/`glmer`, split by whether the formula has
/// a random-effect term.
fn kind_of(spec: &Value) -> &'static str {
    let has_re = spec["r_formula"]
        .as_str()
        .expect("spec has r_formula")
        .contains('|');
    match (spec["family"].as_str().expect("spec has a family"), has_re) {
        ("gaussian", _) => "lmm",
        (_, true) => "glmm",
        (_, false) => "glm",
    }
}

/// The shape a golden's `estimates` block takes, which fixes both the field set
/// the reader must cover and the tolerance family the asserts use.
#[derive(PartialEq)]
enum Shape {
    Lmm,
    Glm,
    Glmm,
    /// GLMMadaptive vector-RE AGQ: no `loglik` (deliberately — the two engines
    /// drop different constants), wider bands.
    VectorAgq,
    /// Fixed-only non-Gaussian from the weights tier (rungs 29-43). Same fit as
    /// [`Shape::Glm`], different frozen field set: the weights-tier references branch on
    /// family alone and files every non-Gaussian SE under `se_rx`, so these rungs
    /// carry `se_rx` where the `m3_goldens` GLMs carry `se`, plus an empty
    /// `varcomp`.
    WeightedGlm,
}

fn shape_of(g: &Golden) -> Shape {
    match (g.kind.as_str(), g.engine.as_str()) {
        (_, "GLMMadaptive") => Shape::VectorAgq,
        ("lmm", _) => Shape::Lmm,
        ("glm", _) if g.weights_suite => Shape::WeightedGlm,
        ("glm", _) => Shape::Glm,
        ("glmm", _) => Shape::Glmm,
        (k, _) => panic!("{}: unknown kind {k}", g.name),
    }
}

/// Fields the Tier 2 asserts below actually read and check, per shape. Adding a
/// field to a golden without adding it here — or here without asserting it —
/// fails `golden_fields_are_all_asserted`.
fn asserted_fields(shape: &Shape, g: &Golden) -> Vec<&'static str> {
    let mut f = match shape {
        Shape::Lmm => vec!["beta", "se", "sigma", "loglik", "varcomp"],
        Shape::Glm => vec!["beta", "se", "loglik"],
        Shape::WeightedGlm => vec!["beta", "se_rx", "loglik", "varcomp"],
        // glmmTMB reports no Rx (Schur-complement) standard error.
        Shape::Glmm if g.engine.starts_with("glmmTMB::") => {
            vec!["beta", "se_hessian", "loglik", "varcomp"]
        }
        Shape::Glmm => vec!["beta", "se_hessian", "se_rx", "loglik", "varcomp"],
        Shape::VectorAgq => vec!["beta", "se_hessian", "varcomp"],
    };
    // Conditional on presence, not on family: the two reference trees freeze
    // different amounts for the same family — `goldens_agq.R` writes `theta`
    // and `dispersion`, the weights-tier references carry neither.
    // Listing them unconditionally would fail the "asserted but absent" check on
    // the weights negbin and gamma rungs. The direction that catches the defect
    // this tier exists for — a field the golden carries that nothing reads — is
    // unaffected.
    if g.estimates.theta.is_some() {
        f.push("theta");
    }
    if g.estimates.dispersion.is_some() {
        f.push("dispersion");
    }
    // lme4 fits (1 + Machine || Worker) as (1 | Worker) + (0 + Machine | Worker):
    // one grouping of width 4, whose intercept variance is not identified because
    // the intercept lies in the span of the full Machine dummies. glmm fits a
    // factor `||` as one unstructured (1 + f | g) block, of width 3 here. The
    // widths differ, so goldens_agq.R writes no varcomp for this row (manifest
    // `"varcomp": false`) and only the deviance and β are compared. Keyed on the
    // name, not on absence, so any other golden that loses its varcomp still fails.
    if g.name == "machines_factor_uncorr_lmm" {
        f.retain(|k| *k != "varcomp");
    }
    f.retain(|k| !excused(g, k));
    f
}

/// `unasserted_fields` names `field` for `g`.
fn excused(g: &Golden, field: &str) -> bool {
    unasserted_fields(g).iter().any(|(f, _)| *f == field)
}

/// Golden fields Tier 2 deliberately does not assert, each with the reason.
///
/// This list exists so that "not asserted" is a written decision rather than a
/// struct silently dropping a field — the defect this tier was built to fix. An
/// entry here is a claim under review, not a way to quiet a failure.
fn unasserted_fields(g: &Golden) -> Vec<(&'static str, &'static str)> {
    let mut out = unasserted_by_convention(g);
    if objective_differs(g).is_some() {
        out.push((
            "loglik",
            "the reference's logLik is a different function of the parameters \
             (objective_differs), so it is not compared; the deviance is gated on \
             the twin instead, and the exclusion prints as DEV-OBJ.",
        ));
    }
    if params_on_twin(g) {
        let e = &g.estimates;
        for (field, present) in [
            ("beta", true),
            ("se_hessian", e.se_hessian.is_some()),
            ("se_rx", e.se_rx.is_some()),
            ("theta", e.theta.is_some()),
            ("varcomp", e.varcomp.is_some()),
        ] {
            if present && !out.iter().any(|(f, _)| *f == field) {
                out.push((
                    field,
                    "lme4's estimates sit at the optimum of a different objective \
                     (objective_differs); glmm's parameters are gated on the glmmTMB \
                     `_tmb` twin, which maximises glmm's.",
                ));
            }
        }
    }
    out
}

/// An lme4 GLMM golden on a different objective (`objective_differs`): its
/// convergence and singularity flags are still compared, its deviance and its
/// parameters only on the glmmTMB `_tmb` twin, pinned by
/// `objective_differs_matches_the_pinned_goldens`.
fn params_on_twin(g: &Golden) -> bool {
    g.kind == "glmm" && g.engine.starts_with("lme4::") && objective_differs(g).is_some()
}

/// The per-convention half of [`unasserted_fields`].
fn unasserted_by_convention(g: &Golden) -> Vec<(&'static str, &'static str)> {
    if g.family == "gamma" && g.kind == "glmm" && g.engine.starts_with("lme4::") {
        return vec![
            (
                "sigma",
                "lme4's sigma() on a Gamma glmer is its internal pwrss/n scale \
                 (0.57258 as a variance on sim_gamma_glmm), the plug-in value lme4 \
                 fits at rather than an estimate of φ. glmm estimates φ by maximum \
                 likelihood and has no pwrss/n counterpart; its φ̂ is asserted as \
                 `dispersion` against the glmmTMB twin (`<name>_tmb`), whose \
                 sigma()² is the same ML quantity.",
            ),
            (
                "dispersion",
                "goldens_agq.R's Pearson moment estimator at lme4's fit. glmm's \
                 Fit::dispersion on a Gamma GLMM is the ML φ̂ of the objective it \
                 maximises, a different estimator, so the two are not comparable \
                 at any band; the ML value is asserted against the glmmTMB twin.",
            ),
        ];
    }
    if g.family == "gamma" && g.kind == "glm" && g.engine == "stats::glm+ML-dispersion" {
        return vec![
            (
                "dispersion",
                "the ML φ̂ (MASS::gamma.shape's equation). glmm's Gamma GLM reports \
                 the Pearson moment, asserted against the base `stats::glm` twin.",
            ),
            (
                "se",
                "SEs scaled by the ML φ̂. glmm's are scaled by the Pearson moment, \
                 and asserted against the base `stats::glm` twin.",
            ),
        ];
    }
    Vec::new()
}

// ── Structural gates ─────────────────────────────────────────────────────────

/// Every golden has a manifest entry, and therefore a generator.
#[test]
fn all_goldens_are_registered() {
    let registered: std::collections::BTreeSet<String> =
        m3_corpus().into_iter().map(|(g, _)| g.name).collect();
    let dir = format!("{}/../validation/goldens", env!("CARGO_MANIFEST_DIR"));
    let mut on_disk = Vec::new();
    for entry in std::fs::read_dir(&dir).expect("goldens dir") {
        let path = entry.expect("dir entry").path();
        if path.extension().is_some_and(|e| e == "json") {
            on_disk.push(
                path.file_stem()
                    .expect("stem")
                    .to_string_lossy()
                    .into_owned(),
            );
        }
    }
    on_disk.sort();
    // Flagged specs (`pending_reference`) are excluded from Tier 2 by
    // `m3_corpus`; `pending_specs` checks each flag's reason and absence and
    // names them, so a run says which goldens the tier is not covering. It runs
    // before the orphan check: a stale flag's golden is also an orphan, and
    // this gives it the specific message.
    let manifest: Value = serde_json::from_str(include_str!("../../validation/manifest.json"))
        .expect("manifest parses");
    let pending = pending_specs(
        manifest["m3_goldens"]
            .as_array()
            .expect("manifest has m3_goldens"),
    );
    if !pending.is_empty() {
        println!("m3_goldens awaiting a reference, excluded from Tier 2: {pending:?}");
    }
    let orphans: Vec<&String> = on_disk
        .iter()
        .filter(|n| !registered.contains(*n))
        .collect();
    assert!(
        orphans.is_empty(),
        "goldens with no manifest entry (unregenerable, so not oracles): {orphans:?}"
    );
}

/// Names of the flagged specs, asserting both halves of the flag's contract on
/// the way past: the reason is non-empty, and the golden really is still absent.
///
/// Called from `all_goldens_are_registered`, before its orphan check. A stale
/// flag would also fail that check, and an unflagged missing JSON panics in
/// [`m3_corpus`]; these asserts give the specific message.
fn pending_specs(specs: &[Value]) -> Vec<String> {
    let mut pending = Vec::new();
    for s in specs {
        let name = s["name"].as_str().expect("spec has a name");
        let Some(reason) = s["pending_reference"].as_str() else {
            continue;
        };
        assert!(
            !reason.is_empty(),
            "{name}: pending_reference is present but empty — an exclusion with no reason"
        );
        let path = format!(
            "{}/../validation/goldens/{name}.json",
            env!("CARGO_MANIFEST_DIR")
        );
        assert!(
            !std::path::Path::new(&path).exists(),
            "{name}: pending_reference is set but {path} exists — drop the field, \
             or the golden is frozen and gated by nothing"
        );
        pending.push(name.to_string());
    }
    pending
}

/// The defect this test guards against: a reader struct silently dropping a
/// golden field, so the value is frozen, costs an R run, and is never checked.
/// It walks every key under `estimates` in the golden JSON and requires each
/// one to be either asserted (`asserted_fields`) or explicitly excused
/// (`unasserted_fields`).
///
/// Deliberately not `deny_unknown_fields`: every golden carries top-level
/// metadata no assertion reads, and refusing unknown fields is a different
/// claim from "the reader covers what the golden carries".
#[test]
fn golden_fields_are_all_asserted() {
    let mut missing = Vec::new();
    for (g, _) in corpus() {
        let raw = std::fs::read_to_string(&g.source).expect("golden");
        let v: Value = serde_json::from_str(&raw).expect("golden parses");
        let shape = shape_of(&g);
        let covered = asserted_fields(&shape, &g);
        let excused = unasserted_fields(&g);
        for key in v["estimates"].as_object().expect("estimates object").keys() {
            let k = key.as_str();
            if !covered.contains(&k) && !excused.iter().any(|(f, _)| *f == k) {
                missing.push(format!("{}.{key}", g.name));
            }
        }
        for (field, reason) in &excused {
            assert!(
                v["estimates"].get(field).is_some(),
                "{}: `{field}` is excused but the golden has no such field",
                g.name
            );
            assert!(
                !reason.is_empty(),
                "{}: `{field}` is excused with no reason",
                g.name
            );
        }
        // The other direction: a field this table claims is asserted must
        // actually be present, or the claim is decoration.
        for key in &covered {
            assert!(
                v["estimates"].get(key).is_some(),
                "{}: asserted_fields lists `{key}`, but the golden has no such field",
                g.name
            );
        }
    }
    assert!(
        missing.is_empty(),
        "golden fields that no Tier 2 assertion reads: {missing:#?}"
    );
}

// ── The cross-engine assertions ──────────────────────────────────────────────

/// Refit every golden from its own recorded `r_formula` and compare every field
/// it carries, at `grid/tol.R`'s bands.
///
/// One test over the corpus rather than 56 hand-written ones: the goldens differ
/// in data and model, not in what agreement means, and a per-golden test would
/// be 61 copies of the same twelve asserts. A failure names the golden and the
/// field, so it localises the same way.
#[test]
fn goldens_agree_with_the_references() {
    // 83 `m3_goldens` + 15 prior-weights rungs. Pinned because a loader that
    // silently returns fewer — a renamed results directory, a manifest key that
    // moved — would leave this test green while asserting nothing, which is the
    // failure mode the whole tier is built against.
    //
    // The 83 is what `all_goldens_are_registered` proves against the goldens
    // directory; the 15 is asserted inside `corpus()` itself.
    assert_eq!(corpus().len(), 98, "the cross-engine corpus changed size");
    for (g, factors) in corpus() {
        let shape = shape_of(&g);
        let factor_refs: Vec<&str> = factors.iter().map(String::as_str).collect();
        let (f, cols, groups) = refit(&g, &factor_refs);
        let name = &g.name;
        let align = align_coefs(&cols, &g.coef_names, f.aliased(), name);

        assert_eq!(
            f.converged(),
            g.converged,
            "{name}: convergence flag disagrees with the oracle"
        );
        assert_eq!(
            f.singular(),
            g.singular,
            "{name}: singularity flag disagrees with the oracle"
        );
        if !g.converged {
            continue;
        }
        if params_on_twin(&g) {
            eprintln!("PARAMS-ON-TWIN {name}: parameters and deviance gated on `{name}_tmb`");
            continue;
        }

        // β in units of glmm's own SE, except on the vector-AGQ rungs, whose
        // named bands are relative.
        let (beta_se, beta_band, se_band, sd_band, corr_band) = match shape {
            Shape::VectorAgq => {
                let [b, se, sd, corr] = tol::agq_bands(g.nagq);
                (None, b, se, sd, corr)
            }
            _ => (
                Some(f.se()),
                SE_FRAC,
                tol::SE_REL,
                tol::STDDEV_REL,
                NO_SE_REL,
            ),
        };

        assert_coefs(
            f.beta(),
            beta_se,
            f.aliased(),
            &align,
            &g.estimates.beta,
            beta_band,
            &format!("{name}: beta"),
        );

        // SE — `se` on LMM/GLM, `se_hessian` on GLMM (glmm's default WaldSe
        // matches lme4's `use.hessian=TRUE`), and `se_rx` where the golden
        // froze the Schur-complement method too.
        if let Some(se) = g.estimates.se.as_ref().filter(|_| !excused(&g, "se")) {
            assert_coefs(
                f.se(),
                None,
                f.aliased(),
                &align,
                se,
                se_band,
                &format!("{name}: se"),
            );
        }
        if let Some(se) = &g.estimates.se_hessian {
            let band = if shape == Shape::VectorAgq {
                se_band
            } else {
                tol::SE_HESSIAN_REL
            };
            assert_coefs(
                f.se(),
                None,
                f.aliased(),
                &align,
                se,
                band,
                &format!("{name}: se_hessian"),
            );
        }

        // `se_rx` is lme4's other SE method (Schur complement conditional on
        // θ̂). It needs its own fit under the matching glmm setting — comparing
        // it against the Hessian SE would be comparing two estimators.
        if let Some(se_rx) = g.estimates.se_rx.as_ref().filter(|_| !excused(&g, "se_rx")) {
            let (fx, _, _) = refit_with(&g, &factor_refs, WaldSe::Rx);
            assert_coefs(
                fx.se(),
                None,
                fx.aliased(),
                &align,
                se_rx,
                tol::SE_REL,
                &format!("{name}: se_rx"),
            );
        }

        // σ̂ — the LMM residual scale, where `Fit::dispersion` is σ̂². On a Gamma
        // GLMM the golden's `sigma` is a different quantity entirely; see
        // `unasserted_fields`.
        if let (Some(sigma), Shape::Lmm) = (g.estimates.sigma, &shape) {
            assert_rel(
                f.dispersion().sqrt(),
                sigma,
                tol::STDDEV_REL,
                &format!("{name}: sigma"),
            );
        }
        if let Some(theta) = g.estimates.theta {
            assert_rel(f.dispersion(), theta, NO_SE_REL, &format!("{name}: theta"));
        }
        if let Some(phi) = g
            .estimates
            .dispersion
            .filter(|_| !excused(&g, "dispersion"))
        {
            assert_rel(
                f.dispersion(),
                phi,
                NO_SE_REL,
                &format!("{name}: dispersion"),
            );
        }
        // Deviance gate: dev = -2*loglik on each side. lme4's nAGQ>1
        // logLik is on a different scale than nAGQ=1 — it drops the
        // saturated-model logLik that nAGQ=1 restores (measured on cbpp: raw
        // Δdev 84.04) — and `aligned_dev` adds that deficit back before the
        // comparison, so what survives on both sides of the nAGQ break is a
        // fraction of a unit rather than tens of units (cbpp_agq_k7: corrected
        // dev 183.9667 vs the nAGQ=1 reference 184.0526, Δdev 0.086). That
        // residual clears the gate because the gate is one-sided — glmm landing
        // BELOW the reference is free up to DEV_BIG, and the DEVIANCE band only
        // bounds how much WORSE than the reference glmm may be. A golden with no `loglik` at
        // all (the six GLMMadaptive vector-RE-AGQ rungs, `Shape::VectorAgq`,
        // which never report one) has no deviance to gate — printed loudly
        // rather than silently skipped, and refused on any other shape, so the
        // gate cannot empty out through a golden or an `aligned_dev` that loses
        // its loglik. A golden whose engine maximises a
        // different objective (`objective_differs`) is the other loud exclusion,
        // pinned by name in `objective_differs_matches_the_pinned_goldens`.
        match (
            objective_differs(&g),
            oracle_support::dev_align::aligned_dev(&g),
        ) {
            (Some(why), _) => {
                eprintln!("DEV-OBJ {name}: {why}")
            }
            (None, None) => {
                assert!(
                    shape == Shape::VectorAgq,
                    "{name}: no aligned deviance outside the vector-RE AGQ goldens"
                );
                eprintln!("DEV-NA {name}: golden carries no loglik — parameter sanity only")
            }
            (None, Some(dev_ref)) => {
                assert_loglik_not_worse(f.loglik(), -dev_ref / 2.0, &format!("{name}: deviance"));
            }
        }

        // Variance components, paired by group NAME — glmm emits declaration
        // order, lme4 descending level count.
        if let Some(varcomp) = &g.estimates.varcomp {
            assert_eq!(groups.len(), varcomp.len(), "{name}: grouping count");
            for (k, gname) in groups.iter().enumerate() {
                let block = g.estimates.block(&oracle_name(gname));
                let (sds, corr) = f.stddev_corr(k);
                assert_eq!(sds.len(), block.stddev.len(), "{name}/{gname}: block width");
                assert_eq!(
                    block.terms.len(),
                    sds.len(),
                    "{name}/{gname}: the oracle names {} RE terms for a {}-wide block",
                    block.terms.len(),
                    sds.len()
                );
                for (t, (&got, &want)) in sds.iter().zip(&block.stddev).enumerate() {
                    assert_rel(got, want, sd_band, &format!("{name}: {gname} stddev[{t}]"));
                }
                if let Some(want_corr) = &block.corr {
                    for a in 0..sds.len() {
                        for b in (a + 1)..sds.len() {
                            // A correlation with a member whose stddev is
                            // exactly 0 is undefined (glmm reports 0/0 = NaN),
                            // whatever the reference wrote for it.
                            if sds[a] == 0.0 || sds[b] == 0.0 {
                                continue;
                            }
                            assert_abs(
                                corr[a][b],
                                want_corr[a][b],
                                corr_band,
                                &format!("{name}: {gname} corr[{a}][{b}]"),
                            );
                        }
                    }
                }
            }
        }
    }
    assert_documented_divergences_all_fired();
}

/// The registry's teeth. This tier reports a documented divergence instead of
/// failing on it (`validation/grid/divergences.json`), which only stays honest if an
/// entry cannot outlive the divergence it describes: an entry whose fixture the
/// corpus above actually refit and which never matched is a standing exemption
/// for whatever drifts there next, so it fails here.
///
/// Printed, never silent. The print reaches the
/// operator on any failure in this test and under `--nocapture`; the assertion
/// below is what makes the match a checked fact rather than a quiet pass.
fn assert_documented_divergences_all_fired() {
    use oracle_support::divergence;
    let reg = divergence::registry();
    // Keyed on the golden's `name`, not its `data`: `Registry::covers` parses the
    // fixture out of the `"{name}: {quantity}"` assertion context, so an oracle-tier
    // entry's `cell` field holds a golden name. (`validation/grid/compare.R` reads that
    // same field as a grid cell id — an entry scoped to both consumers only works
    // where the two names coincide.)
    let in_corpus: std::collections::BTreeSet<String> =
        corpus().into_iter().map(|(g, _)| g.name).collect();
    // The registry is shared by every test in this binary: only the entries
    // of this corpus's goldens are this test's to account for.
    let fired: std::collections::BTreeSet<String> = reg
        .fired()
        .into_iter()
        .filter(|id| {
            reg.scoped()
                .any(|e| &e.id == id && in_corpus.contains(&e.cell))
        })
        .collect();

    let mut expected = std::collections::BTreeSet::new();
    for e in reg.scoped() {
        if !in_corpus.contains(&e.cell) {
            // This tier has no golden for it; an inference driver or
            // grid/compare.R owns that entry.
            continue;
        }
        expected.insert(e.id.clone());
        if fired.contains(&e.id) {
            eprintln!(
                "documented divergence: {} [{}] <= {:?}\n  {}\n  direction: {}",
                e.cell,
                e.quantities.join(","),
                e.max_rel,
                e.summary,
                e.direction
            );
        }
    }
    assert_eq!(
        fired, expected,
        "documented-divergence registry is out of date: entries scoped to this \
         tier that no longer fire must be deleted, and a divergence that starts \
         firing must be written up first"
    );
}

/// glmm names a nested grouping outer:inner (`batch:cask`); lme4 names it
/// inner:outer (`cask:batch`). Cosmetic, but it decides which golden block a
/// name-keyed read finds, so it is translated in exactly one place.
fn oracle_name(glmm_name: &str) -> String {
    match glmm_name.split_once(':') {
        Some((outer, inner)) => format!("{inner}:{outer}"),
        None => glmm_name.to_string(),
    }
}
