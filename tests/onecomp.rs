use anyhow::Result;
use pmcore::prelude::*;

fn one_compartment_metadata() -> pharmsol::equation::ModelMetadata {
    equation::metadata::new("one_compartment")
        .parameters(["ke", "v"])
        .states(["central"])
        .outputs(["cp"])
        .route(equation::Route::bolus("iv").to_state("central"))
}

/// The data are simulated without noise from three subjects, one per known
/// support point, so the fit should put one support point near each of them
/// with a third of the probability mass.
#[track_caller]
fn assert_recovers_support_points(theta: &Theta, weights: &Weights, expected: &[(f64, f64)]) {
    let matrix = theta.matrix();
    let found: Vec<(f64, f64)> = (0..matrix.nrows())
        .map(|i| (matrix[(i, 0)], matrix[(i, 1)]))
        .collect();
    assert_eq!(found.len(), expected.len(), "support points: {found:?}");

    for &(ke, v) in expected {
        let i = found
            .iter()
            .position(|&(k, vol)| (k - ke).abs() < 0.01 && (vol - v).abs() < 0.1)
            .unwrap_or_else(|| panic!("no support point near ke={ke}, v={v} in {found:?}"));
        let w = weights[i];
        assert!(
            (w - 1.0 / 3.0).abs() < 0.01,
            "weight {w} at ke={ke}, v={v} should be about 1/3"
        );
    }
}

#[test]
fn test_one_compartment_npag() -> Result<()> {
    // Create a simple one-compartment model
    let eq = equation::ODE::new(
        |x, p, _t, dx, b, _rateiv, _cov| {
            fetch_params!(p, ke);
            dx[0] = -ke * x[0] + b[0];
        },
        |_p, _t, _cov| lag! {},
        |_p, _t, _cov| fa! {},
        |_p, _t, _cov, _x| {},
        |x, p, _t, _cov, y| {
            fetch_params!(p, _ke, v);
            y[0] = x[0] / v;
        },
    )
    .with_nstates(1)
    .with_ndrugs(1)
    .with_nout(1)
    .with_metadata(one_compartment_metadata())?;

    // Let known support points
    let spps: Vec<(f64, f64)> = vec![(0.85, 12.0), (0.52, 5.0), (0.15, 3.0)];

    // Create data
    let mut subjects: Vec<Subject> = Vec::new();
    spps.iter().enumerate().for_each(|(index, spp)| {
        let dose = 100.0;
        let ke = spp.0;
        let v = spp.1;
        let subject = Subject::builder(index.to_string())
            .bolus(0.0, 100.0, "iv")
            .observation(1.0, (dose * f64::exp(-ke * 1.0)) / v, "cp")
            .observation(2.0, (dose * f64::exp(-ke * 2.0)) / v, "cp")
            .observation(4.0, (dose * f64::exp(-ke * 4.0)) / v, "cp")
            .observation(8.0, (dose * f64::exp(-ke * 8.0)) / v, "cp")
            .build();

        subjects.push(subject);
    });

    let data = data::Data::new(subjects);

    let parameters = ParameterSpace::<BoundedParameter>::new()
        .add("ke", 0.1, 1.0)
        .add("v", 1.0, 20.0);

    let prior = Theta::sobol(&parameters, 100)?;
    let error_models = AssayErrorModels::new().add(
        "cp",
        AssayErrorModel::additive(ErrorPoly::new(0.0, 0.10, 0.0, 0.0), 2.0),
    )?;
    let result =
        EstimationProblem::nonparametric(eq, data, prior, error_models)?.fit_with(NPAG::new())?;

    // Check the results
    assert_eq!(result.cycles(), 58);
    assert!((result.objf() - (-3.2352)).abs() < 0.01);
    assert_recovers_support_points(result.theta(), result.weights(), &spps);

    // The prior is preserved on the result and is distinct from the optimized
    // solution (which is condensed to far fewer support points).
    assert_eq!(result.prior().nspp(), 100);
    assert!(result.theta().nspp() < result.prior().nspp());

    Ok(())
}

#[test]
fn test_one_compartment_npod() -> Result<()> {
    // Create a simple one-compartment model
    let eq = equation::ODE::new(
        |x, p, _t, dx, b, _rateiv, _cov| {
            fetch_params!(p, ke);
            dx[0] = -ke * x[0] + b[0];
        },
        |_p, _t, _cov| lag! {},
        |_p, _t, _cov| fa! {},
        |_p, _t, _cov, _x| {},
        |x, p, _t, _cov, y| {
            fetch_params!(p, _ke, v);
            y[0] = x[0] / v;
        },
    )
    .with_nstates(1)
    .with_ndrugs(1)
    .with_nout(1)
    .with_metadata(one_compartment_metadata())?;

    // Let known support points
    let spps: Vec<(f64, f64)> = vec![(0.85, 12.0), (0.52, 5.0), (0.15, 3.0)];

    // Create data
    let mut subjects: Vec<Subject> = Vec::new();
    spps.iter().enumerate().for_each(|(index, spp)| {
        let dose = 100.0;
        let ke = spp.0;
        let v = spp.1;
        let subject = Subject::builder(index.to_string())
            .bolus(0.0, 100.0, "iv")
            .observation(1.0, (dose * f64::exp(-ke * 1.0)) / v, "cp")
            .observation(2.0, (dose * f64::exp(-ke * 2.0)) / v, "cp")
            .observation(4.0, (dose * f64::exp(-ke * 4.0)) / v, "cp")
            .observation(8.0, (dose * f64::exp(-ke * 8.0)) / v, "cp")
            .build();

        subjects.push(subject);
    });

    let data = data::Data::new(subjects);

    let parameters = ParameterSpace::<BoundedParameter>::new()
        .add("ke", 0.1, 1.0)
        .add("v", 1.0, 20.0);
    let prior = Theta::sobol_default(&parameters)?;
    let error_models = AssayErrorModels::new().add(
        "cp",
        AssayErrorModel::additive(ErrorPoly::new(0.0, 0.10, 0.0, 0.0), 2.0),
    )?;
    let result =
        EstimationProblem::nonparametric(eq, data, prior, error_models)?.fit_with(NPOD::new())?;

    // Check the results
    assert_eq!(result.cycles(), 10);
    assert!((result.objf() - (-3.2345)).abs() < 0.01);
    assert_recovers_support_points(result.theta(), result.weights(), &spps);

    // Support points stay inside the parameter box
    let theta = result.theta().matrix();
    for (j, (lower, upper)) in parameters.finite_ranges().into_iter().enumerate() {
        for i in 0..theta.nrows() {
            assert!((lower..=upper).contains(&theta[(i, j)]));
        }
    }

    Ok(())
}

#[test]
fn test_one_compartment_postprob() -> Result<()> {
    // Create a simple one-compartment model
    let eq = equation::ODE::new(
        |x, p, _t, dx, b, _rateiv, _cov| {
            fetch_params!(p, ke);
            dx[0] = -ke * x[0] + b[0];
        },
        |_p, _t, _cov| lag! {},
        |_p, _t, _cov| fa! {},
        |_p, _t, _cov, _x| {},
        |x, p, _t, _cov, y| {
            fetch_params!(p, _ke, v);
            y[0] = x[0] / v;
        },
    )
    .with_nstates(1)
    .with_ndrugs(1)
    .with_nout(1)
    .with_metadata(one_compartment_metadata())?;

    // Let known support points
    let spps: Vec<(f64, f64)> = vec![(0.85, 12.0), (0.52, 5.0), (0.15, 3.0)];

    // Create data
    let mut subjects: Vec<Subject> = Vec::new();
    spps.iter().enumerate().for_each(|(index, spp)| {
        let dose = 100.0;
        let ke = spp.0;
        let v = spp.1;
        let subject = Subject::builder(index.to_string())
            .bolus(0.0, 100.0, "iv")
            .observation(1.0, (dose * f64::exp(-ke * 1.0)) / v, "cp")
            .observation(2.0, (dose * f64::exp(-ke * 2.0)) / v, "cp")
            .observation(4.0, (dose * f64::exp(-ke * 4.0)) / v, "cp")
            .observation(8.0, (dose * f64::exp(-ke * 8.0)) / v, "cp")
            .build();

        subjects.push(subject);
    });

    let data = data::Data::new(subjects);

    // Generate a prior distribution to test against
    let parameters = ParameterSpace::<BoundedParameter>::new()
        .add("ke", 0.1, 1.0)
        .add("v", 1.0, 20.0);

    let theta = Theta::sobol(&parameters, 100)?;

    let error_models = AssayErrorModels::new().add(
        "cp",
        AssayErrorModel::additive(ErrorPoly::new(0.0, 0.10, 0.0, 0.0), 2.0),
    )?;
    let result =
        EstimationProblem::nonparametric(eq, data, Prior::uniform(theta.clone()), error_models)?
            .fit_with(NPMAP::new())?;

    // NPMAP is a single pass
    assert_eq!(result.cycles(), 1);
    assert_eq!(result.cycle_log().cycles().len(), 1);

    // Should be 100 points in theta (no change in points)
    assert_eq!(result.theta().nspp(), theta.nspp());

    // The weights are still those of the prior, and each subject has its own posterior.
    assert!(result.weights().iter().all(|w| (w - 0.01).abs() < 1e-15));
    let posterior = result.posterior()?;
    assert_eq!(posterior.matrix().nrows(), result.data().subjects().len());
    assert_eq!(posterior.matrix().ncols(), theta.nspp());

    Ok(())
}
