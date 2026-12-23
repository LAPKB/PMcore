//! Continuous upper bounds from the common scalar-rate response basis.
//!
//! Only the model and its fixed domain enter here. No trial population
//! or assumption of convergence of a numerical search enters a proof.
use super::{verify, RegionalModel, I};
use crate::model::{BoundedParameter, ParameterSpace};
use anyhow::{ensure, Context, Result};
use pharmsol::regions::{rounding_supported, ResponseRow as Row, Responses};
use rayon::prelude::*;

mod joint;
mod loss;
mod propose;
mod region;
mod table;

fn p(x: f64) -> I {
    I::point(x)
}
fn valid(x: I) -> Option<I> {
    x.is_valid().then_some(x)
}

/// Independent work controls for a response mixture bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResponseOptions {
    /// Number of closed bands spanning the common scalar rate range.
    pub segments: usize,
    /// Maximum patient pairs to constrain. Zero keeps individual bounds.
    pub max_pairs: usize,
    /// Number of numerical multiplier updates. Zero tests uniform prices.
    pub dual_steps: usize,
    /// Optional splits per patient, retaining one rate band per component.
    /// Zero disables both the corner-guided projection and its refinement.
    pub splits: usize,
    /// Optional splits per pair. A verified excess loss of 12 or more
    /// suffices for early stopping. The actual verified floor is retained.
    pub pair_splits: usize,
}
impl Default for ResponseOptions {
    fn default() -> Self {
        Self {
            segments: 96,
            max_pairs: 4096,
            dual_steps: 128,
            splits: 0,
            pair_splits: 0,
        }
    }
}

/// Upper bounds on total LL. No patients, rates or candidate atoms are
/// omitted from these bounds. Missing optional constraints only weaken them.
#[derive(Clone, Debug, PartialEq)]
pub struct ResponseBound {
    pub assay_upper: f64,
    pub individual_upper: f64,
    pub global_upper: f64,
    pub patients: usize,
    pub records: usize,
    pub designs: usize,
    pub components: usize,
    pub segments: usize,
    pub pairs: usize,
    /// Projection or contrast failures that contributed only zero loss.
    pub unresolved: usize,
    /// Total number of patient subdivisions, excluding the initial regions.
    pub splits: usize,
    /// Total number of subdivisions for all joint constraints.
    pub pair_splits: usize,
}

fn solve(
    table: &table::Table,
    rows: &[&Row],
    log: bool,
    lim: usize,
    goal: f64,
) -> Result<(f64, usize, usize)> {
    ensure!(
        rounding_supported(),
        "invalid response arithmetic on worker"
    );
    match loss::loss(table, rows, log, lim, goal) {
        Some((z, u)) if z.is_finite() && z >= 0. => Ok((z, 0, u)),
        _ => Ok((0., 1, 0)),
    }
}

/// Bound all possible populations for a recognized positive response
/// mixture with fixed Gaussian observations, optionally on the log scale.
///
/// Returns `None` when the representation or its nonnegative joint
/// vertex enclosure is unavailable. Invalid inputs and failed arithmetic
/// while constructing a bound return an error.
/// The result is independent of any fitted support or trial weights.
/// Use the same input model and parameter space for any scoring comparison.
/// A large upper bound makes no claim that an improvement is achievable.
pub fn bound_response_mixture(
    model: &RegionalModel,
    space: &ParameterSpace<BoundedParameter>,
    controls: ResponseOptions,
) -> Result<Option<ResponseBound>> {
    ensure!(rounding_supported(), "invalid arithmetic environment");
    ensure!(
        model.parameters() == space.names() && model.subject_count() > 0,
        "response model dimensions"
    );
    let domain = space.finite_ranges();
    ensure!(
        !domain.is_empty() && domain.iter().all(|&(a, b)| a < b && (b - a).is_finite()),
        "invalid response domain"
    );
    ensure!(
        (1..=4096).contains(&controls.segments),
        "invalid response segment budget"
    );
    let Some(r) = model.responses().or_else(|| model.linear_responses()) else {
        return Ok(None);
    };
    let people = r.patients();
    ensure!(
        people.len() == model.subject_count()
            && people.iter().flatten().all(|x| x.design < r.designs()
                && x.observed.is_finite()
                && x.inv_sd.is_valid()
                && x.inv_sd.lower() > 0.
                && x.log_peak.is_valid()),
        "invalid response observations"
    );
    let Some(vertices) = r.component_vertices(&domain) else {
        return Ok(None);
    };
    // Each live cell contains a band range per component. Bound frontier
    // storage and protect child sequence numbers on 32-bit platforms.
    let requested = controls.splits.max(controls.pair_splits);
    ensure!(
        requested
            .checked_add(1)
            .and_then(|n| n.checked_mul(r.component_count()))
            .is_some_and(|n| n <= 1_048_576),
        "response split budget too large"
    );
    let table = table::Table::new(&r, &vertices, controls.segments)?;
    let assay = valid(verify::sum(
        people.iter().flatten().map(|x| x.log_peak).collect(),
    ))
    .context("invalid assay peak")?;
    let answers = people
        .par_iter()
        .map(|row| {
            let records = row.iter().collect::<Vec<_>>();
            solve(
                &table,
                &records,
                r.log_scale(),
                controls.splits,
                f64::INFINITY,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let splits = answers
        .iter()
        .try_fold(0usize, |sum, x| sum.checked_add(x.2))
        .context("patient split count overflow")?;
    let mut unresolved = answers.iter().map(|x| x.1).sum::<usize>();
    let single = answers.iter().map(|x| x.0).collect::<Vec<_>>();
    let independent = valid(assay - verify::sum(single.iter().copied().map(p).collect()))
        .context("invalid individual upper")?;
    let mut upper = independent;
    let mut pairs = 0;
    let mut pair_splits = 0usize;
    // Separate blocks relax the common law. Processing in input order
    // limits storage, and every subject still contributes its full score.
    for (people, paid) in people.chunks(256).zip(single.chunks(256)) {
        let n = people.len();
        if pairs >= controls.max_pairs || n < 2 {
            continue;
        }
        let indices = (1..n)
            .flat_map(|offset| (0..n - offset).map(move |j| (j, j + offset)))
            .take(controls.max_pairs - pairs)
            .collect::<Vec<_>>();
        let costs = indices
            .par_iter()
            .map(|&(i, j)| {
                let rows = people[i].iter().chain(&people[j]).collect::<Vec<_>>();
                solve(
                    &table,
                    &rows,
                    r.log_scale(),
                    controls.pair_splits,
                    // A work heuristic only. No rounded target enters the proof.
                    paid[i] + paid[j] + 12.,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let mut matrix = vec![vec![0.; n]; n];
        pairs += indices.len();
        for ((i, j), (c, f, u)) in indices.into_iter().zip(costs) {
            pair_splits = pair_splits
                .checked_add(u)
                .context("pair split count overflow")?;
            matrix[i][j] = c;
            matrix[j][i] = c;
            unresolved += f;
        }
        let adjustment =
            joint::correction(&matrix, paid, controls.dual_steps).context("invalid joint price")?;
        upper = valid(upper + p(adjustment)).context("invalid joint upper")?;
    }
    Ok(Some(ResponseBound {
        assay_upper: assay.upper(),
        individual_upper: independent.upper().min(assay.upper()),
        global_upper: upper.upper().min(independent.upper()).min(assay.upper()),
        patients: people.len(),
        records: people.iter().map(Vec::len).sum(),
        components: r.component_count(),
        designs: r.designs(),
        segments: table.segments(),
        pairs,
        unresolved,
        splits,
        pair_splits,
    }))
}
