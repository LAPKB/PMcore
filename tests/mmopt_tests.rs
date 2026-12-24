//! MMopt, checked against the paper it comes from:
//! Bayard & Neely (2017), <https://doi.org/10.1007/s10928-016-9498-5>.

use approx::assert_relative_eq;
use pmcore::mmopt::MmoptProblem;
use pmcore::prelude::*;

/// Solved exactly, so that predictions don't depend on which other times are observed.
fn one_compartment() -> equation::Analytical {
    analytical! {
        name: "one_compartment",
        params: [ke, v],
        states: [central],
        outputs: [cp],
        routes: [
            bolus(iv) -> central,
            infusion(iv) -> central,
        ],
        structure: one_compartment,
        out: |x, _t, y| {
            y[cp] = x[central] / v;
        },
    }
}

fn theta<const N: usize>(names: [&str; N], points: &[[f64; N]]) -> Result<Theta> {
    let parameters = names.iter().fold(ParameterSpace::bounded(), |space, name| {
        space.add(*name, 0.0, 1000.0)
    });
    let matrix = faer::Mat::from_fn(points.len(), N, |i, j| points[i][j]);
    Theta::from_parts(matrix, parameters)
}

/// An assay error with the constant standard deviation `sd` for each of `outputs`.
fn constant_error(outputs: &[&str], sd: f64) -> Result<AssayErrorModels> {
    let poly = ErrorPoly::new(sd, 0.0, 0.0, 0.0);
    let mut models = AssayErrorModels::new();
    for output in outputs {
        models = models.add(*output, AssayErrorModel::additive(poly, 0.0))?;
    }
    Ok(models)
}

/// Section 4 of the paper: exp(−a t) with a fast and a slow support point, equally probable.
fn two_points() -> Result<MmoptProblem<equation::Analytical>> {
    MmoptProblem::new(
        one_compartment(),
        theta(["ke", "v"], &[[1.5, 1.0], [0.25, 1.0]])?,
        Weights::uniform(2),
        constant_error(&["cp"], 0.3)?,
    )
}

fn unit_bolus(times: &[f64]) -> Subject {
    times
        .iter()
        .fold(
            Subject::builder("s").bolus(0.0, 1.0, "iv"),
            |subject, &time| subject.missing_observation(time, "cp"),
        )
        .build()
}

/// Section 6 of the paper: ten equally probable support points (table 6.1).
fn ten_points() -> Result<MmoptProblem<equation::Analytical>> {
    let points = [
        [0.090088, 113.7451],
        [0.111611, 93.4326],
        [0.066074, 90.2832],
        [0.108604, 89.2334],
        [0.103047, 112.1093],
        [0.033965, 94.3847],
        [0.100859, 109.8633],
        [0.023174, 111.7920],
        [0.087041, 108.6670],
        [0.095996, 100.3418],
    ];
    MmoptProblem::new(
        one_compartment(),
        theta(["ke", "v"], &points)?,
        Weights::uniform(10),
        constant_error(&["cp"], 0.1)?,
    )
}

/// The dose of section 6, and a candidate every 15 minutes for 24 hours.
fn quarter_hours() -> Subject {
    (1..=96)
        .fold(
            Subject::builder("s").infusion(0.0, 300.0, "iv", 1.0),
            |subject, i| subject.missing_observation(i as f64 * 0.25, "cp"),
        )
        .build()
}

#[test]
fn reproduces_the_two_point_example_of_the_paper() -> Result<()> {
    let problem = two_points()?;
    let times: Vec<f64> = (1..=500).map(|i| i as f64 * 0.01).collect();
    let result = problem.optimize(&unit_bolus(&times), 1)?;

    // The two responses are furthest apart at ln(6) / 1.25 = 1.4334.
    assert_eq!(result.times(), [1.43]);
    let difference = (-0.25 * 1.43_f64).exp() - (-1.5 * 1.43_f64).exp();
    let bound = 0.5 * (-difference.powi(2) / (8.0 * 0.3_f64.powi(2))).exp();
    assert_relative_eq!(result.bound(), bound, max_relative = 1e-12);

    let risk = problem.bayes_risk(result.subject(), 200_000, 1)?;
    assert_relative_eq!(risk, 0.1659, epsilon = 0.002);
    Ok(())
}

#[test]
fn reproduces_the_ten_point_example_of_the_paper() -> Result<()> {
    let problem = ten_points()?.allow_repeats(true);
    // Table 6.2.
    for (times, risk) in [
        (vec![4.25], 0.5474),
        (vec![1.0, 9.5], 0.2947),
        (vec![1.0, 1.0, 10.5], 0.2325),
    ] {
        let result = problem.optimize(&quarter_hours(), times.len())?;
        assert_eq!(result.times(), times);
        let estimate = problem.bayes_risk(result.subject(), 200_000, 1)?;
        assert_relative_eq!(estimate, risk, epsilon = 0.003);
    }
    Ok(())
}

#[test]
fn times_are_repeated_only_if_allowed() -> Result<()> {
    let result = ten_points()?.optimize(&quarter_hours(), 3)?;
    assert_eq!(result.times(), [1.0, 1.25, 10.5]);

    // One candidate can only be chosen once, unless repeats are allowed.
    let candidate = unit_bolus(&[1.0]);
    assert!(two_points()?.optimize(&candidate, 2).is_err());
    let result = two_points()?.allow_repeats(true).optimize(&candidate, 2)?;
    assert_eq!(result.times(), [1.0, 1.0]);
    Ok(())
}

/// The bound with unequal weights and an assay error that depends on the prediction.
#[test]
fn the_bound_follows_its_formula() -> Result<()> {
    let sd = |mean: f64| 0.1 + 0.2 * mean;
    let error = AssayErrorModel::additive(ErrorPoly::new(0.1, 0.2, 0.0, 0.0), 0.0);
    let problem = MmoptProblem::new(
        one_compartment(),
        theta(["ke", "v"], &[[1.5, 1.0], [0.25, 1.0]])?,
        Weights::from_vec(vec![0.9, 0.1]),
        AssayErrorModels::new().add("cp", error)?,
    )?;

    let kappa = |time: f64| {
        let (a, b) = ((-1.5 * time).exp(), (-0.25 * time).exp());
        let variances = sd(a).powi(2) + sd(b).powi(2);
        0.25 * (a - b).powi(2) / variances + 0.5 * (variances / (2.0 * sd(a) * sd(b))).ln()
    };
    let expected = (0.9_f64 * 0.1).sqrt() * (-kappa(1.0) - kappa(3.0)).exp();
    let bound = problem.bound(&unit_bolus(&[1.0, 3.0]))?;
    assert_relative_eq!(bound, expected, max_relative = 1e-12);
    Ok(())
}

#[test]
fn the_bound_is_above_the_risk() -> Result<()> {
    for weights in [[0.5, 0.5], [0.9, 0.1], [0.99, 0.01]] {
        let problem = MmoptProblem::new(
            one_compartment(),
            theta(["ke", "v"], &[[1.5, 1.0], [0.25, 1.0]])?,
            Weights::from_vec(weights.to_vec()),
            constant_error(&["cp"], 0.3)?,
        )?;
        for times in [vec![0.01], vec![1.4], vec![0.5, 1.4, 3.0]] {
            let design = unit_bolus(&times);
            let (bound, risk) = (
                problem.bound(&design)?,
                problem.bayes_risk(&design, 20_000, 1)?,
            );
            assert!(bound >= risk, "{weights:?}, {times:?}: {bound} < {risk}");
        }
    }
    Ok(())
}

/// Predictions that are equal to the parameters: `early` before 1.5 h and `late` after.
fn step_model() -> ODE {
    ode! {
        name: "step",
        params: [early, late],
        states: [unused],
        outputs: [y1, y2],
        diffeq: |_x, _t, dx| {
            dx[unused] = 0.0;
        },
        out: |_x, t, y| {
            y[y1] = if t < 1.5 { early } else { late };
            y[y2] = if t < 1.5 { late } else { early };
        },
    }
}

/// A pair of support points counts by the square root of the product of their weights.
#[test]
fn pairs_are_weighted_by_the_square_root() -> Result<()> {
    // At 1 h only the first two points look the same. At 2 h the first and third do, and so do
    // the second and fourth.
    let points = [[0.0, 0.0], [0.0, 90.0], [30.0, 0.0], [60.0, 90.0]];
    let problem = MmoptProblem::new(
        step_model(),
        theta(["early", "late"], &points)?,
        Weights::from_vec(vec![0.375, 0.375, 0.125, 0.125]),
        constant_error(&["y1"], 1.0)?,
    )?;
    let at = |time| {
        Subject::builder("s")
            .missing_observation(time, "y1")
            .build()
    };
    let (early, late) = (0.375, 2.0 * (0.375_f64 * 0.125).sqrt());
    assert_relative_eq!(problem.bound(&at(1.0))?, early, epsilon = 1e-9);
    assert_relative_eq!(problem.bound(&at(2.0))?, late, epsilon = 1e-9);

    // Weighting by the product instead would favour 2 h.
    let both = Subject::builder("s")
        .missing_observation(1.0, "y1")
        .missing_observation(2.0, "y1")
        .build();
    assert_eq!(problem.optimize(&both, 1)?.times(), [1.0]);
    Ok(())
}

#[test]
fn a_sample_measures_every_output_observed_at_its_time() -> Result<()> {
    // Each output separates one pair of values, so it takes both to tell all four points apart.
    let points = [[0.0, 0.0], [0.0, 90.0], [90.0, 0.0], [90.0, 90.0]];
    let problem = MmoptProblem::new(
        step_model(),
        theta(["early", "late"], &points)?,
        Weights::uniform(4),
        constant_error(&["y1", "y2"], 1.0)?,
    )?;
    let candidates = Subject::builder("s")
        .missing_observation(0.5, "y1")
        .missing_observation(1.0, "y1")
        .missing_observation(2.0, "y2")
        .missing_observation(1.0, "y2")
        .build();
    let result = problem.optimize(&candidates, 1)?;

    assert_eq!(result.times(), [1.0]);
    assert!(result.bound() < 1e-9);
    assert_eq!(result.subject().occasions()[0].events().len(), 2);
    Ok(())
}

/// `optimize` agrees with scoring every design by itself, and returns a subject for the best one.
#[test]
fn the_result_is_the_best_of_all_designs() -> Result<()> {
    let problem = ten_points()?;
    let times = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
    let design = |times: &[f64]| {
        times
            .iter()
            .fold(
                Subject::builder("s").infusion(0.0, 300.0, "iv", 1.0),
                |subject, &time| subject.missing_observation(time, "cp"),
            )
            .build()
    };
    let mut best = (f64::INFINITY, vec![]);
    for (i, &first) in times.iter().enumerate() {
        for (j, &second) in times.iter().enumerate().skip(i + 1) {
            for &third in &times[j + 1..] {
                let bound = problem.bound(&design(&[first, second, third]))?;
                if bound < best.0 {
                    best = (bound, vec![first, second, third]);
                }
            }
        }
    }

    let result = problem.optimize(&design(&times), 3)?;
    assert_eq!(result.times(), best.1);
    assert_relative_eq!(result.bound(), best.0, max_relative = 1e-12);

    // The returned subject keeps the dose and has only the chosen observations.
    let events = result.subject().occasions()[0].events();
    assert!(matches!(events[0], Event::Infusion(_)));
    assert_eq!(events.len(), 4);
    assert_relative_eq!(
        problem.bound(result.subject())?,
        result.bound(),
        max_relative = 1e-12
    );
    Ok(())
}

/// The risk with unequal weights and an assay error that depends on the prediction.
#[test]
fn the_risk_is_the_overlap_of_the_two_distributions() -> Result<()> {
    let error = AssayErrorModel::additive(ErrorPoly::new(0.1, 0.4, 0.0, 0.0), 0.0);
    let problem = MmoptProblem::new(
        one_compartment(),
        theta(["ke", "v"], &[[1.5, 1.0], [0.25, 1.0]])?,
        Weights::from_vec(vec![0.7, 0.3]),
        AssayErrorModels::new().add("cp", error)?,
    )?;

    // The classifier is wrong with the probability of the less likely support point.
    let density = |weight: f64, ke: f64, y: f64| {
        let mean = (-ke * 1.0_f64).exp();
        let sd = 0.1 + 0.4 * mean;
        weight * (-0.5 * ((y - mean) / sd).powi(2)).exp() / (sd * std::f64::consts::TAU.sqrt())
    };
    let step = 1e-3;
    let exact: f64 = (-5_000..5_000)
        .map(|i| i as f64 * step)
        .map(|y| density(0.7, 1.5, y).min(density(0.3, 0.25, y)) * step)
        .sum();

    let risk = problem.bayes_risk(&unit_bolus(&[1.0]), 200_000, 1)?;
    assert_relative_eq!(risk, exact, epsilon = 0.002);
    Ok(())
}

/// An observation can have an error polynomial of its own, which a fit uses too.
#[test]
fn an_observations_own_error_polynomial_is_used() -> Result<()> {
    let imprecise = ErrorPoly::new(3.0, 0.0, 0.0, 0.0);
    let candidates = Subject::builder("s")
        .bolus(0.0, 1.0, "iv")
        .observation_with_error(1.4, 0.0, "cp", imprecise, pharmsol::Censor::None)
        .missing_observation(3.0, "cp")
        .build();
    // Without the polynomial, 1.4 h would be the better time.
    let result = two_points()?.optimize(&candidates, 1)?;
    assert_eq!(result.times(), [3.0]);
    Ok(())
}

/// The way to use a patient's earlier samples that the module documentation describes.
#[test]
fn earlier_samples_update_the_weights() -> Result<()> {
    let points = theta(["ke", "v"], &[[1.5, 1.0], [0.25, 1.0]])?;
    let error_models = constant_error(&["cp"], 0.3)?;
    let patient = Subject::builder("s")
        .bolus(0.0, 1.0, "iv")
        .observation(1.0, 0.6, "cp")
        .build();
    let likelihoods = EstimationProblem::nonparametric(
        one_compartment(),
        Data::new(vec![patient]),
        points.clone(),
        error_models.clone(),
    )?
    .fit_with(NPMAP::new())?;
    let population = Weights::from_vec(vec![0.8, 0.2]);
    let posterior = Posterior::calculate(likelihoods.psi(), &population)?;
    let weights = Weights::from_vec(posterior.matrix().row(0).iter().copied().collect());

    let likelihood = |ke: f64| (-0.5 * ((0.6 - (-ke).exp()) / 0.3).powi(2)).exp();
    let (fast, slow) = (0.8 * likelihood(1.5), 0.2 * likelihood(0.25));
    assert_relative_eq!(weights[0], fast / (fast + slow), epsilon = 1e-9);
    MmoptProblem::new(one_compartment(), points, weights, error_models)?;
    Ok(())
}

#[test]
fn the_risk_is_reproducible_and_ranges_from_a_guess_to_zero() -> Result<()> {
    let problem = two_points()?;
    let design = unit_bolus(&[1.4]);
    let risk = problem.bayes_risk(&design, 2_500, 7)?;
    assert_eq!(risk, problem.bayes_risk(&design, 2_500, 7)?);
    assert_ne!(risk, problem.bayes_risk(&design, 2_500, 8)?);

    // Right after the dose the two points predict the same.
    let useless = problem.bayes_risk(&unit_bolus(&[0.0]), 2_500, 1)?;
    assert_relative_eq!(useless, 0.5, epsilon = 1e-3);
    let many = problem.bayes_risk(&unit_bolus(&[1.4; 100]), 2_500, 1)?;
    assert!(many < 1e-6, "{many}");
    Ok(())
}

#[test]
fn invalid_distributions_are_rejected() -> Result<()> {
    for (weights, message) in [
        (vec![1.0], "1 weights for 2 support points"),
        (vec![0.5, 0.6], "sum to 1"),
        (vec![1.5, -0.5], "must be probabilities"),
        (vec![f64::NAN, 0.5], "must be probabilities"),
        (vec![1.0, 0.0], "At least two support points"),
    ] {
        let error = MmoptProblem::new(
            one_compartment(),
            theta(["ke", "v"], &[[1.5, 1.0], [0.25, 1.0]])?,
            Weights::from_vec(weights),
            constant_error(&["cp"], 0.3)?,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains(message), "{error}");
    }
    Ok(())
}

#[test]
fn support_points_must_match_the_model() -> Result<()> {
    for names in [["v", "ke"], ["ke", "volume"]] {
        let error = MmoptProblem::new(
            one_compartment(),
            theta(names, &[[1.5, 1.0], [0.25, 1.0]])?,
            Weights::uniform(2),
            constant_error(&["cp"], 0.3)?,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("but the model has"), "{error}");
    }
    Ok(())
}

#[test]
fn stochastic_models_are_rejected() -> Result<()> {
    let equation = sde! {
        name: "stochastic",
        params: [ke, v],
        states: [central],
        outputs: [cp],
        particles: 10,
        routes: [bolus(iv) -> central],
        drift: |x, _t, dx| {
            dx[central] = -ke * x[central];
        },
        diffusion: |s| {
            s[central] = 0.1;
        },
        out: |x, _t, y| {
            y[cp] = x[central] / v;
        },
    };
    let error = MmoptProblem::new(
        equation,
        theta(["ke", "v"], &[[1.5, 1.0], [0.25, 1.0]])?,
        Weights::uniform(2),
        constant_error(&["cp"], 0.3)?,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("stochastic"), "{error}");
    Ok(())
}

/// A support point without weight changes nothing, even if it can't be simulated.
#[test]
fn support_points_without_weight_are_dropped() -> Result<()> {
    let problem = MmoptProblem::new(
        one_compartment(),
        theta(["ke", "v"], &[[1.5, 1.0], [1.0, 0.0], [0.25, 1.0]])?,
        Weights::from_vec(vec![0.5, 0.0, 0.5]),
        constant_error(&["cp"], 0.3)?,
    )?;
    assert_eq!(problem.theta().nspp(), 2);
    let design = unit_bolus(&[1.4]);
    assert_eq!(problem.bound(&design)?, two_points()?.bound(&design)?);
    Ok(())
}

#[test]
fn impossible_searches_are_rejected() -> Result<()> {
    let problem = two_points()?;
    let candidates = unit_bolus(&[1.0, 2.0]);
    let many: Vec<f64> = (0..1_000).map(|i| i as f64 * 0.01).collect();
    let two_occasions = Subject::builder("s")
        .bolus(0.0, 1.0, "iv")
        .missing_observation(1.0, "cp")
        .reset()
        .bolus(0.0, 1.0, "iv")
        .missing_observation(1.0, "cp")
        .build();
    for (subject, samples, message) in [
        (&candidates, 0, "at least 1"),
        (&candidates, 1_001, "at most 1000"),
        (&candidates, 3, "3 different sampling times from 2"),
        (&unit_bolus(&[]), 1, "no observations"),
        (&unit_bolus(&many), 500, "more than 100000000 ways"),
        (&two_occasions, 1, "single occasion"),
    ] {
        let error = problem.optimize(subject, samples).unwrap_err().to_string();
        assert!(error.contains(message), "{error}");
    }
    assert!(problem.bayes_risk(&candidates, 0, 1).is_err());
    Ok(())
}

/// Without an assay error there is no bound. This must not pass for a very precise observation.
#[test]
fn an_observation_without_assay_error_is_rejected() -> Result<()> {
    let problem = |error_models| {
        MmoptProblem::new(
            one_compartment(),
            theta(["ke", "v"], &[[1.5, 1.0], [0.25, 1.0]])?,
            Weights::uniform(2),
            error_models,
        )
    };
    let design = Subject::builder("s").missing_observation(1.0, "cp").build();

    // The error is proportional to a prediction of 0, as there is no dose.
    let proportional = AssayErrorModel::proportional(ErrorPoly::new(0.0, 0.1, 0.0, 0.0), 1.0);
    let zero = AssayErrorModels::new().add("cp", proportional)?;
    for error_models in [zero, AssayErrorModels::new()] {
        let error = problem(error_models)?.bound(&design).unwrap_err();
        assert!(
            error.to_string().contains("observation of cp at time 1"),
            "{error}"
        );
    }
    Ok(())
}
