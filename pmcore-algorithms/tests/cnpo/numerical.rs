//! Numerical back end for ordinary deterministic equations with an opaque callback.
use super::support;
use pharmsol::Censor;
use pmcore::algorithms::StopReason;
use pmcore::prelude::*;
use pmcore::regions;
use pmcore_algorithms::{cnpo, CnpoResult, CNPO};
use std::f64::consts::TAU;

fn location(x: f64) -> f64 {
    std::hint::black_box(x)
}
fn plain() -> ODE {
    ode! {
        name:"native",
        params:[u],
        states:[central],
        outputs:[cp],
        diffeq: |_x,_t,dx| {dx[central]=0.0;},
        out: |_x,_t,y| {y[cp]=location(u);},
    }
}
fn model(
    eq: ODE,
    subject: Subject,
    start: f64,
    free: bool,
) -> Result<EstimationProblem<ODE, NonParametric>> {
    support::location_problem(eq, Data::new(vec![subject]), start, free)
}
fn one() -> Subject {
    Subject::builder("p").observation(0., 0.73, "cp").build()
}
fn cfg() -> CNPO {
    CNPO::new().numerical(true)
}

#[test]
fn callback_through_controller_and_observer_has_no_claim_of_proof() -> Result<()> {
    let make = || model(plain(), one(), 0.15, false);
    let mut c = make()?.fit_controller(cfg())?;
    assert!(c.last_cycle().is_none());
    while c.step()?.is_some() {}
    assert_eq!(c.stop_reason(), Some(StopReason::NoImprovement));
    assert!(c.step()?.is_none());
    let fit = c.finish()?;
    let mut saved = vec![];
    let same = make()?.fit_controller(cfg())?.run_until(|cycle| {
        saved.push(cycle.objf());
        false
    })?;
    assert_eq!(saved.last(), Some(&same.objf()));
    assert_eq!(fit.objf(), same.objf());
    assert!((fit.objf() - (TAU * 0.01).ln()).abs() < 1e-8);
    assert!(!fit.converged() && fit.cnpo().is_none() && fit.certify().is_err());
    let w = fit.cnpo_work().unwrap();
    assert!(w.regional_calls == 0 && w.replay_sites == 0 && w.patient_calls > 0);
    assert!(w.new_sites <= cfg().max_new_sites);
    Ok(())
}

#[test]
fn callback_keeps_the_native_no_root_fallback() -> Result<()> {
    // One tied exponent with a nonpositive combined coefficient has no
    // positive root. Check the library's actual deterministic fallback.
    let eq = ode! {
        name:"opaque",
        params:[u],
        states:[central],
        outputs:[cp],
        diffeq: |_x,_t,dx| {dx[central]=0.0;},
        out: |_x,_t,y| {y[cp]=pharmsol::estimate_effect_2(1.,1.,-3.,1.,1.)+u;},
    };
    let expected = pharmsol::estimate_effect_2(1., 1., -3., 1., 1.);
    assert!(expected.is_finite());
    let fit = model(eq, one(), 0.2, false)?.fit_with(cfg().max_new_sites(0))?;
    let difference = (expected + 0.2 - 0.73) / 0.1;
    assert!((fit.objf() - ((TAU * 0.01).ln() + difference * difference)).abs() < 1e-10);
    assert_eq!(fit.cnpo_work().unwrap().new_sites, 0);
    assert_eq!(fit.stop_reason(), Some(StopReason::EvaluationLimit));
    Ok(())
}

#[test]
fn paired_tails_are_scored_as_probabilities() -> Result<()> {
    let s = Subject::builder("c")
        .censored_observation(0., 0.5, "cp", Censor::BLOQ)
        .censored_observation(1., 0.5, "cp", Censor::ALOQ)
        .build();
    let f = model(plain(), s, 0.08, false)?.fit_with(cfg())?;
    assert!((f.objf() + 2. * 0.25_f64.ln()).abs() < 1e-8);
    Ok(())
}

#[test]
fn row_scaling_survives_underflow() -> Result<()> {
    let s = Subject::builder("p").observation(0., 8., "cp").build();
    let f = model(plain(), s, 0.22, false)?.fit_with(cfg())?;
    assert!((f.objf() - ((TAU * 0.01).ln() + 4900.)).abs() < 1e-7);
    Ok(())
}

#[test]
fn verification_must_be_explicit_and_coherent() -> Result<()> {
    let make = || model(plain(), one(), 0.1, false);
    for incompatible in [
        CNPO::new(),
        cfg().branching(true),
        cfg().directed(true),
        cfg().integration(regions::Integration {
            order: 6,
            ..Default::default()
        }),
        cfg().contribution_starts(2),
        cfg().polish(42),
        cfg().verification(cnpo::OdeOptions::replay_only()),
    ] {
        assert!(
            make()?.fit_controller(incompatible).is_err(),
            "{incompatible:?}"
        );
    }
    assert!(model(plain(), one(), 0.1, true)?
        .fit_controller(cfg())
        .is_err());
    Ok(())
}

#[test]
fn separated_subjects_get_corrected_population_weights() -> Result<()> {
    let t = support::unit_grid(&[0.5])?;
    let data = Data::new(vec![
        Subject::builder("p").observation(0., 0., "cp").build(),
        Subject::builder("q").observation(0., 1., "cp").build(),
    ]);
    let errors = support::assay(0.1)?;
    let f = EstimationProblem::nonparametric(plain(), data, t, errors)?.fit_with(cfg())?;
    // Symmetric mixture on the two observation locations. At separation
    // 10 SD the interior correction is far smaller than this tolerance.
    let here = -(TAU * 0.01).ln() + 2. * ((1. + (-50_f64).exp()) / 2.).ln();
    assert!((-0.5 * f.objf() - here).abs() < 2e-8);
    assert_eq!(f.theta().nspp(), 2);
    assert!(f.weights().iter().all(|w| (w - 0.5).abs() < 1e-6));
    assert!(f.cnpo_work().unwrap().patient_batches >= 1);
    Ok(())
}

#[cfg(feature = "dsl")]
#[test]
fn supported_analytical_law_can_be_checked_after_numerical_estimation() -> Result<()> {
    let src="name = decay\nkind = analytical\nparams = ke\nstates = central\noutputs = cp\nbolus(iv) -> central\nstructure = one_compartment\nout(cp) = central\n";
    let eq = support::analytical(src)?;
    let t = Theta::from_parts(
        faer::Mat::from_fn(1, 1, |_, _| 1.3),
        ParameterSpace::bounded().add("ke", 0.05, 1.5),
    )?;
    let s = Subject::builder("p")
        .bolus(0., 2., "iv")
        .observation(1., 2. * (-0.4f64).exp(), "cp")
        .build();
    let err = support::assay(0.1)?;
    let f = EstimationProblem::nonparametric(eq, Data::new(vec![s]), t, err)?.fit_with(cfg())?;
    assert!((f.objf() - (TAU * 0.01).ln()).abs() < 1e-8);
    let obj = f.objf();
    let proof = f.certify_with(cnpo::OdeOptions {
        max_patches: 128,
        max_boxes: 2047,
        ..Default::default()
    })?;
    assert!(proof.gap_upper.is_some_and(|g| g < 1e-6));
    assert!(f.cnpo().is_none() && f.cnpo_work().is_some() && !f.converged());
    assert_eq!(f.objf(), obj);
    Ok(())
}

#[test]
fn termination_reports_limits_and_counts_unique_initial_locations() -> Result<()> {
    let t = support::unit_grid(&[0.3; 3])?;
    let err = support::assay(0.1)?;
    let f = EstimationProblem::nonparametric(plain(), Data::new(vec![one()]), t, err)?
        .fit_with(cfg().max_cycles(1).local_steps(0))?;
    assert_eq!(f.cnpo_work().unwrap().initial_sites, 1);
    assert_eq!(f.cycles(), 1);
    assert_eq!(f.stop_reason(), Some(StopReason::MaxCycles));
    assert!(!f.converged());
    Ok(())
}

#[test]
fn invalid_callback_is_reported_at_the_initial_grid() -> Result<()> {
    let eq = ode! {
        name:"domain",
        params:[u],
        states:[central],
        outputs:[cp],
        diffeq: |_x,_t,dx| {dx[central]=0.0;},
        out: |_x,_t,y| {y[cp]=(u-0.5).sqrt();},
    };
    assert!(model(eq, one(), 0.25, false)?.fit_with(cfg()).is_err());
    Ok(())
}

#[test]
fn rejects_a_finite_likelihood_that_overflows_the_reported_objective() -> Result<()> {
    let eq = ode! {
        name: "large",
        params: [u],
        states: [central],
        outputs: [cp],
        diffeq: |_x, _t, dx| { dx[central] = 0.0; },
        out: |_x, _t, y| { y[cp] = u + 1e153; },
    };
    let subject = Subject::builder("p")
        .observation(0., 0.73, "cp")
        .observation(1., 0.73, "cp")
        .build();
    let err = model(eq, subject, 0.2, false)?
        .fit_with(cfg().max_new_sites(0))
        .expect_err("cannot return an infinite -2LL");
    assert!(
        err.to_string()
            .contains("nonfinite numerical reporting objective"),
        "{err:#}"
    );
    Ok(())
}
