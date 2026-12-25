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

fn unit_bolus(times: &[f64]) -> Data {
    times
        .iter()
        .fold(
            Subject::builder("s").bolus(0.0, 1.0, "iv"),
            |subject, &time| subject.missing_observation(time, "cp"),
        )
        .build()
        .into()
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
fn quarter_hours() -> Data {
    (1..=96)
        .fold(
            Subject::builder("s").infusion(0.0, 300.0, "iv", 1.0),
            |subject, i| subject.missing_observation(i as f64 * 0.25, "cp"),
        )
        .build()
        .into()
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

    let risk = problem.bayes_risk(result.data(), 200_000, 1)?;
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
        let estimate = problem.bayes_risk(result.data(), 200_000, 1)?;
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
            .into()
    };
    let (early, late) = (0.375, 2.0 * (0.375_f64 * 0.125).sqrt());
    assert_relative_eq!(problem.bound(&at(1.0))?, early, epsilon = 1e-9);
    assert_relative_eq!(problem.bound(&at(2.0))?, late, epsilon = 1e-9);

    // Weighting by the product instead would favour 2 h.
    let both: Data = Subject::builder("s")
        .missing_observation(1.0, "y1")
        .missing_observation(2.0, "y1")
        .build()
        .into();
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
    let candidates: Data = Subject::builder("s")
        .missing_observation(0.5, "y1")
        .missing_observation(1.0, "y1")
        .missing_observation(2.0, "y2")
        .missing_observation(1.0, "y2")
        .build()
        .into();
    let result = problem.optimize(&candidates, 1)?;

    assert_eq!(result.times(), [1.0]);
    assert!(result.bound() < 1e-9);
    assert_eq!(result.data().subjects()[0].occasions()[0].events().len(), 2);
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
            .into()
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
    let events = result.data().subjects()[0].occasions()[0].events();
    assert!(matches!(events[0], Event::Infusion(_)));
    assert_eq!(events.len(), 4);
    assert_relative_eq!(
        problem.bound(result.data())?,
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
    let candidates: Data = Subject::builder("s")
        .bolus(0.0, 1.0, "iv")
        .observation_with_error(1.4, 0.0, "cp", imprecise, pharmsol::Censor::None)
        .missing_observation(3.0, "cp")
        .build()
        .into();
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
    let two_occasions: Data = Subject::builder("s")
        .bolus(0.0, 1.0, "iv")
        .missing_observation(1.0, "cp")
        .reset()
        .bolus(0.0, 1.0, "iv")
        .missing_observation(1.0, "cp")
        .build()
        .into();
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
    let design: Data = Subject::builder("s")
        .missing_observation(1.0, "cp")
        .build()
        .into();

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

/// A subject with an infusion of `dose` over an hour, observed at `times`.
fn infusion(id: &str, dose: f64, times: &[f64]) -> Subject {
    times
        .iter()
        .fold(
            Subject::builder(id).infusion(0.0, dose, "iv", 1.0),
            |subject, &time| subject.missing_observation(time, "cp"),
        )
        .build()
}

/// One schedule for all subjects, found by comparing the mean of their bounds.
#[test]
fn several_subjects_share_the_schedule_with_the_lowest_mean_bound() -> Result<()> {
    let problem = ten_points()?;
    let doses = [("low", 50.0), ("middle", 100.0), ("high", 1000.0)];
    let design = |times: &[f64]| doses.map(|(id, dose)| Data::from(infusion(id, dose, times)));
    let mean_bound = |times: &[f64]| -> Result<f64> {
        let mut sum = 0.0;
        for subject in design(times) {
            sum += problem.bound(&subject)?;
        }
        Ok(sum / doses.len() as f64)
    };

    let hours: Vec<f64> = (1..=24).map(f64::from).collect();
    let mut best = (f64::INFINITY, vec![]);
    for (i, &first) in hours.iter().enumerate() {
        for &second in &hours[i + 1..] {
            let bound = mean_bound(&[first, second])?;
            if bound < best.0 {
                best = (bound, vec![first, second]);
            }
        }
    }

    let candidates = Data::new(doses.map(|(id, dose)| infusion(id, dose, &hours)).to_vec());
    let result = problem.optimize(&candidates, 2)?;
    assert_eq!(result.times(), best.1);
    assert_relative_eq!(result.bound(), best.0, max_relative = 1e-12);
    // The high dose alone would be sampled at other times.
    let high = problem.optimize(&infusion("high", 1000.0, &hours).into(), 2)?;
    assert_ne!(high.times(), result.times());

    // The result has every subject, with its own dose and the shared times.
    assert_relative_eq!(
        problem.bound(result.data())?,
        result.bound(),
        max_relative = 1e-12
    );
    for (subject, (id, dose)) in result.data().iter().zip(doses) {
        assert_eq!(subject.id(), id);
        let events = subject.occasions()[0].events();
        assert_eq!(events.len(), 3);
        assert!(matches!(&events[0], Event::Infusion(infusion) if infusion.amount() == dose));
    }
    Ok(())
}

/// The risk of several subjects is the mean of theirs, and they may have different observations.
#[test]
fn the_risk_is_averaged_over_the_subjects() -> Result<()> {
    let problem = two_points()?;
    let subject = |times: &[f64]| unit_bolus(times).subjects()[0].clone();
    // The two support points can't be told apart at 0 h, and always can with many samples.
    let design = Data::new(vec![subject(&[0.0]), subject(&[1.4; 100])]);
    assert_relative_eq!(problem.bayes_risk(&design, 2_500, 1)?, 0.25, epsilon = 1e-3);
    assert_relative_eq!(problem.bound(&design)?, 0.25, epsilon = 1e-6);
    Ok(())
}

/// Including a subject twice makes it count twice.
#[test]
fn repeated_subjects_count_more() -> Result<()> {
    let problem = ten_points()?;
    let (low, high) = (
        infusion("low", 50.0, &[2.0, 12.0]),
        infusion("high", 1000.0, &[2.0, 12.0]),
    );
    let (a, b) = (
        problem.bound(&low.clone().into())?,
        problem.bound(&high.clone().into())?,
    );
    let bound = problem.bound(&vec![low, high.clone(), high].into())?;
    assert_relative_eq!(bound, (a + 2.0 * b) / 3.0, max_relative = 1e-12);
    Ok(())
}

#[test]
fn subjects_that_cannot_share_a_schedule_are_rejected() -> Result<()> {
    let problem = two_points()?;
    for (times, message) in [
        (vec![1.0, 2.0], "a and b has time 3"),
        (vec![1.0, 2.0, 3.0, 4.0], "a and b has time 4"),
        (vec![1.0, 2.5, 3.0], "a and b has time 2"),
    ] {
        let subjects = vec![
            infusion("a", 1.0, &[1.0, 2.0, 3.0]),
            infusion("b", 2.0, &times),
        ];
        let error = problem.optimize(&subjects.into(), 1).unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
    }

    // There are 1.7 million ways to choose 5 of 48 times, which is too many for 100 subjects.
    let times: Vec<f64> = (1..=48).map(|i| i as f64 * 0.1).collect();
    let subjects = vec![infusion("s", 1.0, &times); 100];
    let error = problem.optimize(&subjects.into(), 5).unwrap_err();
    assert!(
        error.to_string().contains("more than 1000000 ways"),
        "{error}"
    );

    // An average over nothing must not look like a perfect design.
    let nobody = Data::default();
    assert!(problem.optimize(&nobody, 1).is_err());
    assert!(problem.bound(&nobody).is_err());
    assert!(problem.bayes_risk(&nobody, 100, 1).is_err());
    Ok(())
}

/// With a quantity, samples are only spent on what determines it.
#[test]
fn the_times_depend_on_the_quantity() -> Result<()> {
    // `early` is measured at 1 h and `late` at 2 h. The points differ more in `early`.
    let points = [[0.0, 0.0], [0.0, 4.0], [9.0, 0.0], [9.0, 4.0]];
    let problem = MmoptProblem::new(
        step_model(),
        theta(["early", "late"], &points)?,
        Weights::uniform(4),
        constant_error(&["y1"], 1.0)?,
    )?;
    let candidates: Data = Subject::builder("s")
        .missing_observation(1.0, "y1")
        .missing_observation(2.0, "y1")
        .build()
        .into();
    assert_eq!(problem.optimize(&candidates, 1)?.times(), [1.0]);

    let late = problem.clone().quantity(|_, point| Ok(point[1]));
    assert_eq!(late.optimize(&candidates, 1)?.times(), [2.0]);
    let early = problem.quantity(|_, point| Ok(point[0]));
    assert_eq!(early.optimize(&candidates, 1)?.times(), [1.0]);
    Ok(())
}

/// The bound and the risk of a quantity, for two support points where both are known.
#[test]
fn the_risk_of_a_quantity_is_its_expected_variance() -> Result<()> {
    let problem = MmoptProblem::new(
        one_compartment(),
        theta(["ke", "v"], &[[1.5, 1.0], [0.25, 1.0]])?,
        Weights::from_vec(vec![0.7, 0.3]),
        constant_error(&["cp"], 0.3)?,
    )?
    .quantity(|_, point| Ok(10.0 * point[0]));
    let squared_difference = 12.5_f64.powi(2);

    // The variance given a sample y is P(fast | y) P(slow | y) times the squared difference.
    let density = |weight: f64, ke: f64, y: f64| {
        let z = (y - (-ke * 1.4_f64).exp()) / 0.3;
        weight * (-0.5 * z * z).exp() / (0.3 * std::f64::consts::TAU.sqrt())
    };
    let step = 1e-3;
    let exact: f64 = (-4_000..5_000)
        .map(|i| i as f64 * step)
        .map(|y| {
            let (fast, slow) = (density(0.7, 1.5, y), density(0.3, 0.25, y));
            squared_difference * fast * slow / (fast + slow) * step
        })
        .sum();
    let design = unit_bolus(&[1.4]);
    let risk = problem.bayes_risk(&design, 200_000, 1)?;
    assert_relative_eq!(risk, exact, max_relative = 0.01);

    let difference = (-0.25 * 1.4_f64).exp() - (-1.5 * 1.4_f64).exp();
    let overlap = (-difference.powi(2) / (8.0 * 0.3_f64.powi(2))).exp();
    let bound = 0.5 * squared_difference * (0.7_f64 * 0.3).sqrt() * overlap;
    assert_relative_eq!(problem.bound(&design)?, bound, max_relative = 1e-12);
    assert!(bound > exact);

    // Samples that say nothing leave the variance as it was.
    let useless = problem.bayes_risk(&unit_bolus(&[0.0]), 2_500, 1)?;
    assert_relative_eq!(useless, 0.7 * 0.3 * squared_difference, max_relative = 1e-9);
    Ok(())
}

/// Clearance and volume in proportion to body weight.
fn weight_model() -> ODE {
    ode! {
        name: "weight",
        params: [cl, v],
        covariates: [wt],
        states: [central],
        outputs: [cp],
        diffeq: |x, _t, dx| {
            dx[central] = infusion[iv] - cl / v * x[central];
        },
        out: |x, _t, y| {
            y[cp] = x[central] / (v * wt);
        },
    }
}

/// A quantity can be computed by simulation, for the doses and covariates of each subject.
#[test]
fn a_quantity_can_be_simulated_for_each_subject() -> Result<()> {
    let equation = weight_model();
    let model = equation.clone();
    let auc = move |subject: &Subject, point: &[f64]| {
        let mut subject = subject.clone();
        let occasion = &mut subject.occasions_mut()[0];
        // The observations of the design must not be here.
        assert_eq!(occasion.events().len(), 1);
        for i in 0..=1_000 {
            occasion.add_missing_observation(i as f64 * 0.1, "cp");
        }
        let (predictions, _) = model.simulate(&subject, point, None)?;
        let curve: Vec<f64> = predictions
            .get_predictions()
            .iter()
            .map(|prediction| prediction.prediction())
            .collect();
        Ok(curve.windows(2).map(|w| 0.05 * (w[0] + w[1])).sum())
    };
    // The second support point has no weight, and isn't used.
    let points = [[0.1, 1.0], [0.0, 0.0], [0.2, 1.0]];
    let problem = MmoptProblem::new(
        equation,
        theta(["cl", "v"], &points)?,
        Weights::from_vec(vec![0.5, 0.0, 0.5]),
        constant_error(&["cp"], 1e6)?,
    )?
    .quantity(auc);

    // The samples say nothing, so the risk is the variance of the AUC, dose / (cl wt).
    let variance = |dose: f64, wt: f64| (0.5 * (dose / (0.1 * wt) - dose / (0.2 * wt))).powi(2);
    let subject = |dose: f64, wt: f64| {
        Subject::builder("s")
            .infusion(0.0, dose, "iv", 1.0)
            .covariate("wt", 0.0, wt)
            .missing_observation(2.0, "cp")
            .build()
    };
    let design = Data::new(vec![subject(1000.0, 50.0), subject(500.0, 100.0)]);
    let expected = 0.5 * (variance(1000.0, 50.0) + variance(500.0, 100.0));
    let risk = problem.bayes_risk(&design, 1_000, 1)?;
    assert_relative_eq!(risk, expected, max_relative = 1e-2);
    assert_relative_eq!(problem.bound(&design)?, expected, max_relative = 1e-2);
    Ok(())
}

/// With several subjects and a quantity, the bound is still a bound.
#[test]
fn the_bound_is_above_the_risk_for_several_subjects() -> Result<()> {
    let hours: Vec<f64> = (1..=24).map(f64::from).collect();
    let candidates = Data::new(vec![
        infusion("low", 50.0, &hours),
        infusion("high", 300.0, &hours),
    ]);
    let ln_clearance = ten_points()?.quantity(|_, point| Ok((point[0] * point[1]).ln()));
    for problem in [ten_points()?, ln_clearance] {
        for samples in 1..=3 {
            let result = problem.optimize(&candidates, samples)?;
            let risk = problem.bayes_risk(result.data(), 20_000, 1)?;
            assert!(
                risk > 0.0 && risk < result.bound(),
                "{risk} {}",
                result.bound()
            );
        }
    }
    Ok(())
}

#[test]
fn unusable_quantities_are_rejected() -> Result<()> {
    let design = unit_bolus(&[1.0, 2.0]);
    // Every schedule would be equally good, so none is returned.
    let constant = two_points()?.quantity(|_, _| Ok(1.0));
    let error = constant.optimize(&design, 1).unwrap_err().to_string();
    assert!(error.contains("same for all support points"), "{error}");

    // The squared difference would be infinite, and then all schedules look equally bad.
    let huge = two_points()?.quantity(|_, point| Ok(1e200 * point[0]));
    for error in [
        huge.optimize(&design, 1).unwrap_err(),
        huge.bound(&design).unwrap_err(),
        huge.bayes_risk(&design, 100, 1).unwrap_err(),
    ] {
        assert!(error.to_string().contains("too much to compare"), "{error}");
    }

    let undefined = two_points()?.quantity(|_, _| Ok(f64::NAN));
    let failing = two_points()?.quantity(|_, _| anyhow::bail!("no such thing"));
    for problem in [undefined, failing] {
        for error in [
            problem.optimize(&design, 1).unwrap_err(),
            problem.bound(&design).unwrap_err(),
            problem.bayes_risk(&design, 100, 1).unwrap_err(),
        ] {
            let error = error.to_string();
            assert!(
                error.contains("quantity of support point 0") && error.contains("subject s"),
                "{error}"
            );
        }
    }
    Ok(())
}
