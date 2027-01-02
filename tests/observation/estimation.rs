use super::*;

fn data() -> Data {
    Data::new(vec![
        subject("a", 100.),
        subject("b", 120.),
        subject("c", 135.),
    ])
}

fn prior() -> Result<Theta> {
    let params = ParameterSpace::bounded()
        .add("ke", 0.01, 0.5)
        .add("v", 12., 35.);
    Theta::sobol_with_seed(&params, 16, 42)
}

fn residual(model: ObservationModel) -> Result<ObservationModels> {
    Ok(ObservationModels::new()
        .add("cp", model)?
        .add("auc", PredictOnly)?)
}

#[test]
fn the_same_declaration_builds_both_kinds_of_problem() -> Result<()> {
    let models = residual(Combined {
        additive: Fixed(0.3),
        proportional: Fixed(0.1),
    })?;
    let np = EstimationProblem::nonparametric(analytical(), data(), prior()?, models.clone())?;
    let param = || {
        EstimationProblem::parametric(analytical(), data())
            .parameter(Parameter::log("ke"))
            .parameter(Parameter::log("v"))
    };
    let p = param().observation_models(models.clone()).build()?;
    assert_eq!(np.observation_models(), p.observation_models());
    let reversed = EstimationProblem::parametric(analytical(), data())
        .parameter(Parameter::log("v").with_initial(20.))
        .parameter(Parameter::log("ke").with_initial(0.1))
        .observation_models(models.clone())
        .build()?;
    assert_eq!(reversed.parameters().names(), ["ke", "v"]);
    assert_eq!(reversed.parameters().items[0].initial, Some(0.1));
    assert!(param()
        .observation_models(models)
        .observation_models(ObservationModels::new().add("cp", PredictOnly)?)
        .build()
        .is_err());
    let varying = residual(Constant { sd: Estimate(0.4) })?;
    assert_eq!(
        param()
            .observation_models(varying.clone())
            .build()?
            .observation_models(),
        &varying
    );
    let error =
        EstimationProblem::nonparametric(analytical(), data(), prior()?, varying).unwrap_err();
    assert!(error.to_string().contains("fixed residual coefficients"));
    Ok(())
}

#[test]
fn both_estimators_match_the_normal_mixture_with_prediction_dependent_variance() -> Result<()> {
    let values = [3., 4.5, 6.];
    let data = Data::new(
        values
            .iter()
            .enumerate()
            .map(|(i, &y)| {
                Subject::builder(i.to_string())
                    .bolus(0., 100., "iv")
                    .observation_with_error(
                        1.,
                        y,
                        "cp",
                        ErrorPoly::new(100., 0., 0., 0.),
                        Censor::None,
                    )
                    .build()
            })
            .collect(),
    );
    let models = residual(Combined {
        additive: Fixed(0.3),
        proportional: Fixed(0.1),
    })?;
    let methods: [NonParametricAlgorithm; 2] = [
        NPAG::new().progress(false).max_cycles(3).into(),
        NPOD::new().progress(false).max_cycles(3).into(),
    ];
    for method in methods {
        let fit =
            EstimationProblem::nonparametric(analytical(), data.clone(), prior()?, models.clone())?
                .fit_with(method)?;
        // Independent formula. The row's assay polynomial does not enter a residual model.
        let mut ll = 0.;
        for y in values {
            let mut q = 0.;
            for (p, w) in fit.theta().matrix().row_iter().zip(fit.weights().iter()) {
                let f = 100. * (-p[0]).exp() / p[1];
                let v = 0.3_f64.powi(2) + (0.1 * f).powi(2);
                q += w * (-0.5 * (y - f).powi(2) / v).exp() / (std::f64::consts::TAU * v).sqrt();
            }
            ll += q.ln();
        }
        assert!((ll + 0.5 * fit.objf()).abs() < 1e-6);
    }
    Ok(())
}

#[test]
fn npod_can_score_a_direction_when_all_raw_densities_underflow() -> Result<()> {
    let record = Subject::builder("p")
        .bolus(0., 100., "iv")
        .observation(1., 60., "cp")
        .build();
    let m = residual(Constant { sd: Fixed(1.) })?;
    let problem =
        EstimationProblem::nonparametric(analytical(), Data::new(vec![record]), prior()?, m)?;
    let result = problem.fit_with(NPOD::new().progress(false).max_cycles(2))?;
    assert_eq!(result.cycles(), 2);
    let ll = -0.5 * result.objf();
    assert!(ll.is_finite() && ll.exp() == 0.);
    Ok(())
}

#[test]
fn residuals_reach_npod_search_cycles_chaining_and_predictions() -> Result<()> {
    let models = residual(Combined {
        additive: Fixed(0.3),
        proportional: Fixed(0.1),
    })?;
    let problem = EstimationProblem::nonparametric(analytical(), data(), prior()?, models.clone())?;
    let mut controller = problem.fit_controller(NPOD::new().max_cycles(3).progress(false))?;
    assert_eq!(controller.observation_models(), &models);
    assert!(controller.step()?.unwrap().status().is_continue());
    let result = controller.finish()?;
    assert!(result.cycles() >= 2);
    assert_eq!(result.observation_models(), &models);
    for cycle in result.cycle_log().cycles() {
        assert_eq!(cycle.observation_models(), &models);
        assert_eq!(
            serde_json::to_value(cycle)?["observation_models"],
            serde_json::to_value(&models)?
        );
    }
    let result = result.chain(NPMAP::new())?;
    assert_eq!(result.observation_models(), &models);
    // Evaluate the reported variance at the summary prediction, even when
    // a measurement supplied an assay polynomial.
    let predictions = result.predictions(PredictionGrid::new())?;
    assert!(!predictions.predictions().is_empty());
    for row in predictions {
        if row.outeq().as_str() == "cp" {
            let expected = 0.09 + 0.01 * row.post_mean().powi(2);
            assert!((row.post_mean_var().unwrap() - expected).abs() < 1e-12);
        } else {
            assert!(row.post_mean_var().is_none());
        }
    }
    Ok(())
}

#[test]
fn assay_cycles_serialize_the_updated_factor() -> Result<()> {
    let m = residual(AssayProportional {
        poly: poly(),
        gamma: Estimate(5.),
    })?;
    let fit = EstimationProblem::nonparametric(analytical(), data(), prior()?, m.clone())?
        .fit_with(NPAG::new().max_cycles(3).progress(false))?;
    assert_ne!(fit.observation_models(), &m);
    assert!(matches!(
        fit.observation_models().get("cp"),
        Some(AssayProportional {
            gamma: Estimate(_),
            ..
        })
    ));
    for c in fit.cycle_log().cycles() {
        assert_eq!(
            serde_json::to_value(c)?["observation_models"],
            serde_json::to_value(c.observation_models())?
        );
    }
    Ok(())
}

#[test]
fn assay_updates_keep_the_fixed_residual_in_the_likelihood() -> Result<()> {
    // At the single site the assay residual is zero and the other output is one SD high.
    let amount = 100. * (-0.1_f64).exp();
    let data = Data::new(vec![Subject::builder("p")
        .bolus(0., 100., "iv")
        .observation(1., amount / 20., "cp")
        .observation(1., amount + 1.5, "auc")
        .build()]);
    let grid = Theta::from_parts(
        faer::Mat::from_fn(1, 2, |_, j| [0.1, 20.][j]),
        ParameterSpace::bounded()
            .add("ke", 0.01, 0.5)
            .add("v", 12., 35.),
    )?;
    let fixed = Constant { sd: Fixed(1.5) };
    let m = ObservationModels::new().add("auc", fixed)?.add(
        "cp",
        AssayProportional {
            poly: ErrorPoly::new(1., 0., 0., 0.),
            gamma: Estimate(5.),
        },
    )?;
    let methods: [NonParametricAlgorithm; 2] = [
        NPAG::new().progress(false).max_cycles(1).into(),
        NPOD::new().progress(false).max_cycles(1).into(),
    ];
    for method in methods {
        let fit =
            EstimationProblem::nonparametric(analytical(), data.clone(), grid.clone(), m.clone())?
                .fit_with(method)?;
        let gamma = fit
            .observation_models()
            .get("cp")
            .unwrap()
            .assay_factor()
            .unwrap()
            .value();
        assert!(gamma < 5.);
        assert_eq!(fit.observation_models().get("auc"), Some(&fixed));
        let ll = -(std::f64::consts::TAU * gamma * 1.5).ln() - 0.5;
        assert!((ll + 0.5 * fit.objf()).abs() < 1e-6);
    }
    Ok(())
}

#[test]
fn lognormal_variance_is_on_the_observation_scale() -> Result<()> {
    let m = residual(LogNormal { log_sd: Fixed(0.3) })?;
    let result = EstimationProblem::nonparametric(analytical(), data(), prior()?, m)?
        .fit_with(NPMAP::new())?;
    let predictions = result.predictions(PredictionGrid::new())?;
    let row = predictions
        .predictions()
        .iter()
        .find(|p| p.outeq().as_str() == "cp")
        .unwrap();
    let expected = row.pop_mean().powi(2) * 0.09_f64.exp() * 0.09_f64.exp_m1();
    assert!((row.pop_mean_var().unwrap() - expected).abs() < 1e-12);
    Ok(())
}

#[test]
fn npmap_uses_the_subject_likelihoods() -> Result<()> {
    let eq = analytical();
    let theta = prior()?;
    let data = data();
    let points = Array2::from_shape_fn((theta.nspp(), 2), |(i, j)| theta.matrix()[(i, j)]);
    let scores = individual_scores(&eq, &data, &points);
    let result =
        EstimationProblem::nonparametric(eq, data, theta, models())?.fit_with(NPMAP::new())?;
    for (i, row) in scores.rows().into_iter().enumerate() {
        let peak = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for (j, &v) in row.iter().enumerate() {
            assert_eq!(result.psi().matrix()[(i, j)], (v - peak).exp());
        }
    }
    Ok(())
}

#[test]
fn json_uses_the_same_format_for_assay_and_mixed_outputs() -> Result<()> {
    let path =
        std::env::temp_dir().join(format!("pmcore-observations-{}.json", std::process::id()));
    let mixed = ObservationModels::new()
        .add(
            "cp",
            AssayAdditive {
                poly: poly(),
                lambda: Fixed(0.2),
            },
        )?
        .add("auc", Constant { sd: Fixed(100.) })?;
    for (models, expected) in [
        (models(), serde_json::to_value(models())?),
        (mixed.clone(), serde_json::to_value(mixed)?),
    ] {
        let fit = EstimationProblem::nonparametric(analytical(), data(), prior()?, models)?
            .fit_with(NPMAP::new())?;
        fit.write_json(&path, PredictionGrid::new())?;
        let json: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        std::fs::remove_file(&path)?;
        assert_eq!(json["observation_models"], expected);
        assert_eq!(
            json["cyclelog"]["cycles"][0]["observation_models"],
            expected
        );
    }
    Ok(())
}

#[test]
fn a_mixed_model_cannot_be_certified_as_an_assay_subset() -> Result<()> {
    let mixed = ObservationModels::new()
        .add(
            "cp",
            AssayAdditive {
                poly: poly(),
                lambda: Fixed(0.2),
            },
        )?
        .add("auc", Constant { sd: Fixed(100.) })?;
    let problem =
        || EstimationProblem::nonparametric(analytical(), data(), prior()?, mixed.clone());
    let fit = problem()?.fit_with(NPMAP::new())?;
    assert!(fit
        .certify()
        .err()
        .unwrap()
        .to_string()
        .contains("fixed assay models"));
    Ok(())
}

#[test]
fn parameter_scales_and_variability_are_validated_before_fitting() -> Result<()> {
    let build = |ke: UnboundedParameter| {
        EstimationProblem::parametric(analytical(), data())
            .parameter(ke)
            .parameter(
                Parameter::log("v")
                    .with_initial(20.)
                    .without_random_effect(),
            )
            .observation_models(models())
            .build()
    };
    for bad in [
        Parameter::log("ke").with_initial(0.),
        UnboundedParameter::real("ke").with_initial(f64::NAN),
        UnboundedParameter::from(Parameter::bounded("ke", 0., 1.)).with_initial(1.),
        UnboundedParameter::from(Parameter::bounded("ke", 1., 0.)),
    ] {
        assert!(build(bad).is_err());
    }
    let p = build(Parameter::log("ke").with_initial(0.1).fixed())?;
    let (_, _, obs, ps) = p.into_parts();
    assert_eq!(obs, models());
    assert!(!ps.items[0].estimate && ps.items[0].random_effect);
    assert!(ps.items[1].estimate && !ps.items[1].random_effect);
    Ok(())
}
