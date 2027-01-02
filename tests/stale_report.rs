//! Public regression for an estimator attaching a stale but independently valid proof.
//! All data are synthetic.
#![cfg(feature = "experimental")]

use pmcore::certification::{certify_ode, OdeBound, OdeOptions};
use pmcore::experimental::{self, support, DynRunner, Fit, FitReport, Start};
use pmcore::prelude::*;
use pmcore::regions::{Integration, RegionalModel};

fn grid(site: f64, upper: f64) -> Result<Theta> {
    Theta::from_parts(
        faer::Mat::from_fn(1, 1, |_, _| site),
        ParameterSpace::bounded().add("u", 0., upper),
    )
}

#[derive(Debug)]
struct Saved {
    proof: OdeBound,
    integration: Integration,
    model: [u8; 32],
}

impl FitReport for Saved {
    fn evidence(&self) -> Option<(&OdeBound, Integration, [u8; 32])> {
        Some((&self.proof, self.integration, self.model))
    }
}

struct Reuse(Saved);

impl IntoRunner for Reuse {}

impl Start for Reuse {
    fn start<E: Equation>(self, problem: EstimationProblem<E, NonParametric>) -> Result<Fit<E>> {
        experimental::start(problem, |_| Ok(self))
    }
}

impl<E: Equation> DynRunner<E> for Reuse {
    fn step(&mut self, state: &mut FitState<E>) -> Result<NPSolution> {
        let psi = state.compute_psi(state.prior(), false)?;
        NPSolution::with_weights(state.prior().clone(), psi, Weights::uniform(1))
    }

    fn cycle_limit(&self) -> usize {
        1
    }

    fn stop_reason(&mut self, _: &FitState<E>, _: &NPSolution) -> Result<Option<StopReason>> {
        Ok(Some(StopReason::Converged))
    }

    fn finish(self: Box<Self>, _: &NonParametricResult<E>) -> Result<Option<Box<dyn FitReport>>> {
        Ok(Some(Box::new(self.0)))
    }
}

#[derive(Clone, Copy, Debug)]
enum Origin {
    SmallerDomain,
    OtherSite,
    OtherAssay,
    ChangedPublicFields,
}

fn stale(origin: Origin) -> Result<()> {
    let equation = ode! {
        name: "location", params: [u], states: [x], outputs: [cp],
        diffeq: |_x, _t, dx| { dx[x] = 0.; },
        out: |_x, _t, y| { y[cp] = u; },
    };
    let data = Data::new(vec![Subject::builder("p")
        .observation(1., 1., "cp")
        .build()]);
    let assay = |sd| {
        ObservationModels::new().add(
            "cp",
            ObservationModel::AssayAdditive {
                poly: ErrorPoly::new(sd, 0., 0., 0.),
                lambda: Coefficient::Fixed(0.),
            },
        )
    };
    let integration = support::default_integration();
    let t = grid(0.5, 1.)?;
    let errors = assay(0.25)?;
    let live = RegionalModel::from_equation(&equation, &data, &errors, integration)?;
    let w = Weights::uniform(1);
    let valid = certify_ode(&live, &t, &w, OdeOptions::default())?;
    assert!(!valid.is_certified());
    assert!(valid.gap_upper.is_none_or(|g| g >= 2.));

    let old_model = match origin {
        Origin::OtherAssay => {
            RegionalModel::from_equation(&equation, &data, &assay(64.)?, integration)?
        }
        _ => live,
    };
    let old_grid = match origin {
        Origin::SmallerDomain => grid(0.5, 0.5)?,
        Origin::OtherSite => grid(1., 1.)?,
        _ => t.clone(),
    };
    let mut proof = certify_ode(&old_model, &old_grid, &w, OdeOptions::default())?;
    if matches!(origin, Origin::ChangedPublicFields) {
        proof.gap_upper = Some(0.);
        proof.global_upper = Some(proof.likelihood_interval.0);
    } else {
        assert!(
            proof.is_certified(),
            "{origin:?} needs a certified control: {proof:?}"
        );
    }
    let old = Saved {
        proof,
        integration,
        model: support::trial::fingerprint(&old_model),
    };
    let (a, b) = old.proof.likelihood_interval;
    let problem = EstimationProblem::nonparametric(equation, data, t, errors)?;
    let fit = problem.fit_with(Reuse(old))?;
    assert_eq!(fit.theta().matrix()[(0, 0)], 0.5);
    assert_eq!(fit.theta().parameters().finite_ranges(), [(0., 1.)]);
    assert!(fit.report::<Saved>().is_some());
    if matches!(origin, Origin::SmallerDomain) {
        // A likelihood-only check cannot detect the stale domain.
        assert_eq!((a, b), valid.likelihood_interval);
    }
    let safe = |answer: Result<OdeBound>| -> bool {
        match answer {
            Err(_) => true, // Explicit rejection of mismatched evidence is safe.
            Ok(bound) => {
                !bound.is_certified()
                    && bound.gap_upper.is_none_or(|g| g >= 2.)
                    && bound.likelihood_interval == valid.likelihood_interval
                    && bound
                        .global_upper
                        .is_none_or(|u| u >= -(0.25 * std::f64::consts::TAU.sqrt()).ln())
            }
        }
    };
    assert!(
        safe(fit.certify_with(OdeOptions::default())),
        "{origin:?} fresh"
    );
    let answer = fit.certify();
    eprintln!("{origin:?}: {answer:?}");
    assert!(safe(answer), "{origin:?} cached, true possible gain 2");
    Ok(())
}

#[test]
fn same_score_different_domain() -> Result<()> {
    stale(Origin::SmallerDomain)
}

#[test]
fn evidence_for_other_location() -> Result<()> {
    stale(Origin::OtherSite)
}

#[test]
fn evidence_for_other_assay() -> Result<()> {
    stale(Origin::OtherAssay)
}

#[test]
fn mutable_bound_fields_cannot_supply_a_decision() -> Result<()> {
    stale(Origin::ChangedPublicFields)
}
