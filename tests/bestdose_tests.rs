//! Integration tests for the BestDose API.
//!
//! Covers the two pieces of the refactored flow:
//! 1. Computing a patient-specific parameter distribution with the NCNPAG and
//!    NPMAP algorithms.
//! 2. Optimizing doses against a distribution with [`BestDoseProblem`].

use anyhow::Result;
use pmcore::bestdose::{BestDoseOptions, BestDoseProblem, BestDoseResult, DoseRange, Target};
use pmcore::prelude::*;

// ── Shared fixtures ─────────────────────────────────────────────────────────

/// One-compartment model with a bolus input: `C(t) = dose·exp(-ke·t) / v`.
fn bolus_model() -> ODE {
    ode! {
        name: "one_compartment_bolus",
        params: [ke, v],
        states: [central],
        outputs: [cp],
        diffeq: |x, _t, dx| {
            dx[central] = bolus[iv] - ke * x[central];
        },
        out: |x, _t, y| {
            y[cp] = x[central] / v;
        },
    }
}

/// One-compartment model with an infusion input.
fn infusion_model() -> ODE {
    ode! {
        name: "one_compartment_infusion",
        params: [ke, v],
        states: [central],
        outputs: [cp],
        diffeq: |x, _t, dx| {
            dx[central] = infusion[iv] - ke * x[central];
        },
        out: |x, _t, y| {
            y[cp] = x[central] / v;
        },
    }
}

fn parameter_space() -> ParameterSpace<BoundedParameter> {
    ParameterSpace::<BoundedParameter>::new()
        .add("ke", 0.001, 3.0)
        .add("v", 25.0, 250.0)
}

fn error_models() -> AssayErrorModels {
    AssayErrorModels::new()
        .add(
            "cp",
            AssayErrorModel::additive(ErrorPoly::new(0.0, 0.2, 0.0, 0.0), 0.0),
        )
        .unwrap()
}

/// Build a [`Theta`] from explicit `[ke, v]` support points.
fn theta(points: &[[f64; 2]]) -> Theta {
    let mat = faer::Mat::from_fn(points.len(), 2, |r, c| points[r][c]);
    Theta::from_parts(mat, parameter_space()).unwrap()
}

/// Analytic bolus concentration for a single support point.
fn conc(dose: f64, ke: f64, v: f64, t: f64) -> f64 {
    dose * (-ke * t).exp() / v
}

/// The parameter values of the highest-weight support point.
fn best_point(theta: &Theta, weights: &Weights) -> Vec<f64> {
    let m = theta.matrix();
    let mut best = 0usize;
    let mut best_w = f64::NEG_INFINITY;
    for i in 0..m.nrows() {
        if weights[i] > best_w {
            best_w = weights[i];
            best = i;
        }
    }
    (0..m.ncols()).map(|c| m[(best, c)]).collect()
}

// ── BestDoseProblem construction ────────────────────────────────────────────

/// Points without weights are not taken as equally likely.
#[test]
fn a_prior_without_weights_is_an_error() {
    let theta = theta(&[[0.3, 50.0], [0.5, 60.0]]);
    let error = BestDoseProblem::new(bolus_model(), theta.clone())
        .err()
        .expect("there are no weights")
        .to_string();
    assert!(
        error.contains("Prior::new") && error.contains("Prior::uniform"),
        "{error}"
    );
    assert!(BestDoseProblem::new(bolus_model(), Prior::uniform(theta)).is_ok());
}

/// Weights that don't sum to 1 would scale the predictions, and so the dose.
#[test]
fn weights_are_normalized() -> Result<()> {
    let theta = theta(&[[0.3, 50.0], [0.5, 60.0]]);
    let problem = BestDoseProblem::new(bolus_model(), Prior::new(theta, vec![1.0, 3.0])?)?;
    assert_eq!(problem.weights().to_vec(), [0.25, 0.75]);
    Ok(())
}

/// The dose that gives a concentration of 2.0 after an hour.
fn dose_for(prior: Prior) -> Result<BestDoseResult> {
    let target = Subject::builder("p")
        .bolus(0.0, 0.0, "iv")
        .observation(1.0, 2.0, "cp")
        .build();
    BestDoseProblem::new(bolus_model(), prior)?.optimize(
        target,
        Target::Concentration,
        DoseRange::new(0.0, 1000.0),
        0.0,
        BestDoseOptions::default(),
    )
}

/// The model reads its parameters by position, so a prior that lists them in another order must
/// be matched to it by name.
#[test]
fn the_order_of_the_parameters_does_not_matter() -> Result<()> {
    let theta = theta(&[[0.2, 50.0], [0.3, 80.0]]);
    let reversed = Theta::from_parts(
        faer::Mat::from_fn(2, 2, |i, j| theta.matrix()[(i, 1 - j)]),
        parameter_space().into_iter().rev().collect(),
    )?;
    assert_eq!(reversed.param_names(), ["v", "ke"]);
    let weights = vec![0.75, 0.25];

    let prior = Prior::new(reversed, weights.clone())?;
    let problem = BestDoseProblem::new(bolus_model(), prior.clone())?;
    assert_eq!(problem.theta(), &theta);
    assert_eq!(problem.weights().to_vec(), weights);

    let expected = dose_for(Prior::new(theta, weights)?)?;
    let result = dose_for(prior)?;
    assert_eq!(result.doses(), expected.doses());
    assert_eq!(result.cost(), expected.cost());
    Ok(())
}

/// The dose is checked against one worked out by hand, for one point in the other order.
#[test]
fn a_reordered_point_gives_the_analytic_dose() -> Result<()> {
    let space = parameter_space().into_iter().rev().collect();
    let theta = Theta::from_parts(faer::Mat::from_fn(1, 2, |_, j| [50.0, 0.2][j]), space)?;
    let result = dose_for(Prior::uniform(theta))?;
    let expected = 2.0 * 50.0 * 0.2_f64.exp();
    assert!(
        (result.doses()[0] - expected).abs() < 0.01,
        "dose {} vs expected {expected}",
        result.doses()[0]
    );
    Ok(())
}

#[test]
fn the_parameters_must_be_those_of_the_model() -> Result<()> {
    for (names, expected) in [
        (vec!["ke", "volume"], "unknown parameter name(s): volume"),
        (vec!["ke"], "missing parameter declaration(s): v"),
        (vec!["ke", "v", "v"], "duplicate parameter declarations"),
    ] {
        let space = names
            .iter()
            .map(|name| BoundedParameter::new(*name, 0.0, 100.0))
            .collect();
        let theta = Theta::from_parts(faer::Mat::from_fn(1, names.len(), |_, _| 1.0), space)?;
        let error = BestDoseProblem::new(bolus_model(), Prior::uniform(theta))
            .err()
            .unwrap_or_else(|| panic!("{names:?} should be rejected"))
            .to_string();
        assert!(error.contains(expected), "{names:?}: {error}");
    }
    Ok(())
}

/// Also for a point without weight, as it is simulated all the same.
#[test]
fn support_points_must_be_finite() -> Result<()> {
    for value in [f64::NAN, f64::INFINITY] {
        let prior = Prior::new(theta(&[[value, 50.0], [0.2, 50.0]]), vec![0.0, 1.0])?;
        let error = BestDoseProblem::new(bolus_model(), prior)
            .err()
            .expect("the point is not finite")
            .to_string();
        assert!(error.contains("'ke'"), "{error}");
    }
    Ok(())
}

#[test]
fn a_prior_without_support_points_is_an_error() {
    let error = BestDoseProblem::new(bolus_model(), Prior::uniform(theta(&[])))
        .err()
        .expect("there are no support points")
        .to_string();
    assert!(error.contains("no support points"), "{error}");
}

/// A point without weight is still simulated, but must not affect the dose, even if its own
/// prediction is infinite or not a number.
#[test]
fn points_without_weight_do_not_affect_the_dose() -> Result<()> {
    let target = Subject::builder("p")
        .bolus(0.0, 0.0, "iv")
        .observation(1.0, 2.0, "cp")
        .build();
    let optimize = |prior: Prior, target_type| {
        BestDoseProblem::new(bolus_model(), prior)?.optimize(
            target.clone(),
            target_type,
            DoseRange::new(0.0, 1000.0),
            0.5,
            BestDoseOptions::default(),
        )
    };
    for target_type in [
        Target::Concentration,
        Target::AUCFromZero,
        Target::AUCFromLastDose,
    ] {
        let expected = optimize(Prior::uniform(theta(&[[0.2, 50.0]])), target_type)?;
        // A volume of zero gives infinite concentrations, and NaN once the dose is gone.
        for ke in [0.2, 1e6] {
            let prior = Prior::new(theta(&[[ke, 0.0], [0.2, 50.0]]), vec![0.0, 1.0])?;
            let result = optimize(prior, target_type)?;
            assert_eq!(result.doses(), expected.doses(), "{target_type:?}");
            assert_eq!(result.cost(), expected.cost(), "{target_type:?}");
            assert_eq!(
                result.achievements()[0].achieved,
                expected.achievements()[0].achieved
            );
        }
    }
    Ok(())
}

// ── Concentration targeting ─────────────────────────────────────────────────

#[test]
fn concentration_single_point_hits_target() -> Result<()> {
    let (ke, v) = (0.3, 50.0);
    let problem = BestDoseProblem::new(bolus_model(), Prior::uniform(theta(&[[ke, v]])))?;

    let target_conc = 2.0;
    let target = Subject::builder("p")
        .bolus(0.0, 0.0, "iv") // optimizable
        .observation(2.0, target_conc, "cp")
        .build();

    let result = problem.optimize(
        target,
        Target::Concentration,
        DoseRange::new(0.0, 1000.0),
        0.0,
        BestDoseOptions::default(),
    )?;

    // With a single support point the target is hit exactly.
    let expected_dose = target_conc * v / (-ke * 2.0).exp();
    assert!(
        (result.doses()[0] - expected_dose).abs() < 1.0,
        "dose {} vs expected {}",
        result.doses()[0],
        expected_dose
    );

    let achievement = &result.achievements()[0];
    assert!((achievement.achieved - target_conc).abs() < 1e-3);
    assert!(result.cost() < 1e-6);
    Ok(())
}

#[test]
fn fixed_doses_are_preserved() -> Result<()> {
    let problem = BestDoseProblem::new(bolus_model(), Prior::uniform(theta(&[[0.3, 50.0]])))?;

    let target = Subject::builder("p")
        .bolus(0.0, 500.0, "iv") // fixed
        .bolus(12.0, 0.0, "iv") // optimizable
        .observation(14.0, 2.0, "cp")
        .build();

    let result = problem.optimize(
        target,
        Target::Concentration,
        DoseRange::new(0.0, 1000.0),
        0.0,
        BestDoseOptions::default(),
    )?;

    let doses = result.doses();
    assert_eq!(doses.len(), 2);
    assert_eq!(doses[0], 500.0, "fixed dose must be preserved");
    assert!(doses[1] > 0.0 && doses[1].is_finite());
    Ok(())
}

#[test]
fn dose_range_is_respected() -> Result<()> {
    let problem = BestDoseProblem::new(bolus_model(), Prior::uniform(theta(&[[0.3, 50.0]])))?;

    // The unconstrained optimum (~182 mg) lies above the allowed range.
    let target = Subject::builder("p")
        .bolus(0.0, 0.0, "iv")
        .observation(2.0, 2.0, "cp")
        .build();

    let result = problem.optimize(
        target,
        Target::Concentration,
        DoseRange::new(50.0, 150.0),
        0.0,
        BestDoseOptions::default(),
    )?;

    let dose = result.doses()[0];
    assert!(
        dose > 140.0 && dose <= 150.0 + 1e-6,
        "dose {} should be clamped to the upper bound",
        dose
    );
    Ok(())
}

#[test]
fn all_fixed_doses_return_unchanged() -> Result<()> {
    let problem = BestDoseProblem::new(bolus_model(), Prior::uniform(theta(&[[0.3, 50.0]])))?;

    let target = Subject::builder("p")
        .bolus(0.0, 100.0, "iv") // fixed, nothing to optimize
        .observation(2.0, 1.0, "cp")
        .build();

    let result = problem.optimize(
        target,
        Target::Concentration,
        DoseRange::new(0.0, 1000.0),
        0.0,
        BestDoseOptions::default(),
    )?;

    assert_eq!(result.doses(), vec![100.0]);
    assert_eq!(result.achievements().len(), 1);
    assert!(result.cost().is_finite());
    Ok(())
}

#[test]
fn infusions_are_optimizable() -> Result<()> {
    let problem = BestDoseProblem::new(infusion_model(), Prior::uniform(theta(&[[0.3, 50.0]])))?;

    let target = Subject::builder("p")
        .infusion(0.0, 0.0, "iv", 1.0) // optimizable one-hour infusion
        .observation(2.0, 2.0, "cp")
        .build();

    let result = problem.optimize(
        target,
        Target::Concentration,
        DoseRange::new(0.0, 2000.0),
        0.0,
        BestDoseOptions::default(),
    )?;

    let doses = result.doses();
    assert_eq!(doses.len(), 1);
    assert!(doses[0] > 0.0 && doses[0].is_finite());
    Ok(())
}

#[test]
fn achievements_cover_every_observation() -> Result<()> {
    let problem = BestDoseProblem::new(bolus_model(), Prior::uniform(theta(&[[0.3, 50.0]])))?;

    let target = Subject::builder("p")
        .bolus(0.0, 0.0, "iv")
        .observation(2.0, 2.0, "cp")
        .observation(4.0, 1.5, "cp")
        .observation(6.0, 1.0, "cp")
        .build();

    let result = problem.optimize(
        target,
        Target::Concentration,
        DoseRange::new(0.0, 1000.0),
        0.0,
        BestDoseOptions::default(),
    )?;

    let achievements = result.achievements();
    assert_eq!(achievements.len(), 3);
    assert_eq!(achievements[0].time, 2.0);
    assert_eq!(achievements[1].time, 4.0);
    assert_eq!(achievements[2].time, 6.0);
    for a in achievements {
        assert!(a.achieved.is_finite());
    }
    Ok(())
}

// ── AUC targeting ───────────────────────────────────────────────────────────

#[test]
fn auc_from_zero_hits_target() -> Result<()> {
    let problem = BestDoseProblem::new(bolus_model(), Prior::uniform(theta(&[[0.3, 50.0]])))?;

    let target_auc = 100.0;
    let target = Subject::builder("p")
        .bolus(0.0, 0.0, "iv")
        .observation(12.0, target_auc, "cp")
        .build();

    let result = problem.optimize(
        target,
        Target::AUCFromZero,
        DoseRange::new(0.0, 5000.0),
        0.0,
        BestDoseOptions {
            prediction_interval: 0.05,
        },
    )?;

    let achievement = &result.achievements()[0];
    let rel_error = ((achievement.achieved - target_auc) / target_auc).abs();
    assert!(
        rel_error < 0.02,
        "achieved AUC {} vs target {} (rel error {})",
        achievement.achieved,
        target_auc,
        rel_error
    );
    assert!(result.doses()[0] > 0.0);
    Ok(())
}

#[test]
fn auc_from_last_dose_optimizes_maintenance_dose() -> Result<()> {
    let problem = BestDoseProblem::new(bolus_model(), Prior::uniform(theta(&[[0.3, 50.0]])))?;

    let target = Subject::builder("p")
        .bolus(0.0, 200.0, "iv") // fixed loading dose
        .bolus(12.0, 0.0, "iv") // optimizable maintenance dose
        .observation(24.0, 40.0, "cp") // target interval AUC (12–24 h)
        .build();

    let result = problem.optimize(
        target,
        Target::AUCFromLastDose,
        DoseRange::new(0.0, 2000.0),
        0.0,
        BestDoseOptions {
            prediction_interval: 0.05,
        },
    )?;

    let doses = result.doses();
    assert_eq!(doses.len(), 2);
    assert_eq!(doses[0], 200.0, "loading dose must be preserved");
    assert!(doses[1] > 0.0 && doses[1].is_finite());

    let achievement = &result.achievements()[0];
    assert_eq!(achievement.time, 24.0);
    assert!(achievement.achieved.is_finite() && achievement.achieved > 0.0);
    Ok(())
}

// ── Patient-specific posteriors (NCNPAG / NPMAP) ─────────────────────────────

/// Past observations generated from a known support point, used to individualize.
fn history_from(point: [f64; 2]) -> Subject {
    let [ke, v] = point;
    Subject::builder("history")
        .bolus(0.0, 100.0, "iv")
        .observation(1.0, conc(100.0, ke, v, 1.0), "cp")
        .observation(3.0, conc(100.0, ke, v, 3.0), "cp")
        .observation(6.0, conc(100.0, ke, v, 6.0), "cp")
        .build()
}

#[test]
fn ncnpag_individualizes_toward_matching_point() -> Result<()> {
    let matching = [0.3, 50.0];
    let other = [1.5, 150.0];
    let prior = theta(&[matching, other]);

    let posterior = EstimationProblem::nonparametric(
        bolus_model(),
        Data::new(vec![history_from(matching)]),
        prior,
        error_models(),
    )?
    .fit_with(NCNPAG::default())?;

    // Weights remain a normalized distribution.
    let weight_sum: f64 = (0..posterior.weights().len())
        .map(|i| posterior.weights()[i])
        .sum();
    assert!((weight_sum - 1.0).abs() < 1e-6);

    // The dominant support point matches the data-generating parameters.
    let point = best_point(posterior.theta(), posterior.weights());
    assert!(
        (point[0] - matching[0]).abs() < 0.05,
        "expected ke ≈ {}, got {}",
        matching[0],
        point[0]
    );
    Ok(())
}

#[test]
fn npmap_reweights_toward_matching_point() -> Result<()> {
    let matching = [0.3, 50.0];
    let other = [1.5, 150.0];
    // The population favors the other point, but the patient's data do not.
    let prior = Prior::new(theta(&[matching, other]), vec![0.1, 0.9])?;

    let result = EstimationProblem::nonparametric(
        bolus_model(),
        Data::new(vec![history_from(matching)]),
        prior,
        error_models(),
    )?
    .fit_with(NPMAP::new())?;
    let posterior = result.posterior()?;
    let weights = posterior.subject_weights(0).expect("there is one patient");
    assert!(posterior.subject_weights(1).is_none());

    let point = best_point(result.theta(), &weights);
    assert!(
        (point[0] - matching[0]).abs() < 0.05,
        "expected ke ≈ {}, got {}",
        matching[0],
        point[0]
    );
    Ok(())
}

/// End-to-end: individualize with NCNPAG, then optimize doses against the
/// resulting posterior.
#[test]
fn ncnpag_posterior_feeds_dose_optimization() -> Result<()> {
    let matching = [0.3, 50.0];
    let other = [1.2, 120.0];
    let prior = theta(&[matching, other]);

    let posterior = EstimationProblem::nonparametric(
        bolus_model(),
        Data::new(vec![history_from(matching)]),
        prior,
        error_models(),
    )?
    .fit_with(NCNPAG::default())?;

    let problem = BestDoseProblem::new(bolus_model(), &posterior)?;

    // Target the same profile the matching patient produced at 150 mg.
    let target = Subject::builder("target")
        .bolus(0.0, 0.0, "iv")
        .observation(2.0, conc(150.0, matching[0], matching[1], 2.0), "cp")
        .build();

    let result = problem.optimize(
        target,
        Target::Concentration,
        DoseRange::new(0.0, 1000.0),
        0.0,
        BestDoseOptions::default(),
    )?;

    // The optimizer should recover the 150 mg dose.
    assert!(
        (result.doses()[0] - 150.0).abs() < 5.0,
        "expected ~150 mg, got {}",
        result.doses()[0]
    );
    Ok(())
}

/// End-to-end: individualize with NPMAP, then optimize doses against the patient's posterior.
/// The result itself is still the prior, so it gives the dose for the population.
#[test]
fn npmap_posterior_feeds_dose_optimization() -> Result<()> {
    let matching = [0.3, 50.0];
    let other = [1.2, 120.0];
    let prior = Prior::new(theta(&[matching, other]), vec![0.1, 0.9])?;

    let result = EstimationProblem::nonparametric(
        bolus_model(),
        Data::new(vec![history_from(matching)]),
        prior.clone(),
        error_models(),
    )?
    .fit_with(NPMAP::new())?;
    let weights = result
        .posterior()?
        .subject_weights(0)
        .expect("there is one patient");

    let patient = dose_for(Prior::new(result.theta().clone(), weights)?)?;
    let expected = 2.0 * matching[1] * matching[0].exp();
    assert!(
        (patient.doses()[0] - expected).abs() < 5.0,
        "expected ~{expected} mg, got {}",
        patient.doses()[0]
    );

    let population = dose_for(prior)?;
    assert_eq!(dose_for(Prior::from(&result))?.doses(), population.doses());
    assert!((population.doses()[0] - expected).abs() > 50.0);
    Ok(())
}
