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
    let legacy = param()
        .error_model("cp", ResidualErrorModel::Combined { a: 0.3, b: 0.1 })
        .error_model("auc", PredictOnly)
        .build()?;
    assert_eq!(legacy.observation_models(), &models);
    assert!(param()
        .observation_models(models)
        .error_model("cp", PredictOnly)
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
        NpagConfig::new().progress(false).max_cycles(3).into(),
        NpodConfig::new().progress(false).max_cycles(3).into(),
    ];
    for method in methods {
        let fit =
            EstimationProblem::nonparametric(analytical(), data.clone(), prior()?, models.clone())?
                .fit_with(method)?;
        // Independent formula. The row's assay polynomial does not enter a residual model.
        let mut ll = 0.;
        for y in values {
            let mut q = 0.;
            for (p, w) in fit
                .get_theta()
                .matrix()
                .row_iter()
                .zip(fit.weights().iter())
            {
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
    let result = problem.fit_with(NpodConfig::new().progress(false).max_cycles(2))?;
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
    let mut controller = problem.fit_controller(NpodConfig::new().max_cycles(3).progress(false))?;
    assert_eq!(controller.observation_models(), &models);
    assert!(controller.step()?.is_continue());
    let result = controller.finish()?;
    assert!(result.cycles() >= 2);
    assert_eq!(result.observation_models(), &models);
    for cycle in result.cycle_log().cycles() {
        assert_eq!(cycle.observation_models(), &models);
        assert_eq!(
            serde_json::to_value(cycle)?["error_models"],
            serde_json::to_value(&models)?
        );
    }
    let result = result.chain(NpmapConfig::new())?;
    assert_eq!(result.observation_models(), &models);
    // Evaluate the reported variance at the summary prediction, even when
    // a measurement supplied an assay polynomial.
    let predictions = result.predictions(0., 0.)?;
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
fn assays_keep_the_archive_format_and_an_updated_factor() -> Result<()> {
    let m = residual(AssayProportional {
        poly: poly(),
        gamma: Estimate(5.),
    })?;
    let fit = EstimationProblem::nonparametric(analytical(), data(), prior()?, m.clone())?
        .fit_with(NpagConfig::new().max_cycles(3).progress(false))?;
    assert_ne!(fit.observation_models(), &m);
    assert_eq!(
        ObservationModels::try_from(fit.error_models())?,
        *fit.observation_models()
    );
    for c in fit.cycle_log().cycles() {
        assert_eq!(
            ObservationModels::try_from(c.error_models())?,
            *c.observation_models()
        );
        assert_eq!(
            serde_json::to_value(c)?["error_models"],
            serde_json::to_value(c.error_models())?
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
        NpagConfig::new().progress(false).max_cycles(1).into(),
        NpodConfig::new().progress(false).max_cycles(1).into(),
    ];
    for method in methods {
        let fit =
            EstimationProblem::nonparametric(analytical(), data.clone(), grid.clone(), m.clone())?
                .fit_with(method)?;
        let gamma = fit.error_models().get("cp").unwrap().factor()?;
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
        .fit_with(NpmapConfig::new())?;
    let predictions = result.predictions(0., 0.)?;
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
fn npmap_uses_filtered_particle_likelihoods() -> Result<()> {
    let eq = stochastic().with_seed(456);
    let theta = prior()?;
    let data = data();
    let points = Array2::from_shape_fn((theta.nspp(), 2), |(i, j)| theta.matrix()[(i, j)]);
    let scores = individual_scores(&eq, &data, &points);
    let result =
        EstimationProblem::nonparametric(eq, data, theta, models())?.fit_with(NpmapConfig::new())?;
    for (i, row) in scores.rows().into_iter().enumerate() {
        let peak = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for (j, &v) in row.iter().enumerate() {
            assert_eq!(result.psi().matrix()[(i, j)], (v - peak).exp());
        }
    }
    Ok(())
}

#[test]
fn json_exports_all_outputs_and_preserves_legacy_assay_files() -> Result<()> {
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
        (models(), serde_json::to_value(old())?),
        (mixed.clone(), serde_json::to_value(mixed)?),
    ] {
        let fit = EstimationProblem::nonparametric(analytical(), data(), prior()?, models)?
            .fit_with(NpmapConfig::new())?;
        fit.write_json(&path, 0., 0.)?;
        let json: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        std::fs::remove_file(&path)?;
        assert_eq!(json["error_models"], expected);
        assert_eq!(json["cyclelog"]["cycles"][0]["error_models"], expected);
    }
    Ok(())
}

#[cfg(feature = "npbb")]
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
    let fit = problem()?.fit_with(NpmapConfig::new())?;
    assert!(fit
        .certify()
        .err()
        .unwrap()
        .to_string()
        .contains("fixed assay models"));
    for numerical in [false, true] {
        let error = problem()?
            .fit_with(NpbbConfig::new().numerical(numerical))
            .unwrap_err();
        assert!(error.to_string().contains("fixed assay models"));
    }
    Ok(())
}

#[cfg(feature = "npbb")]
#[test]
fn fixed_assays_reach_both_npbb_backends_and_preserve_verification() -> Result<()> {
    let (eq, _) = npbb::ode_with_source! {
        name: "location", params: [u], states: [central], outputs: [cp],
        diffeq: |_x, _t, dx| { dx[central] = 0.0; },
        out: |_x, _t, y| { y[cp] = u; },
    };
    let data = Data::new(vec![Subject::builder("p")
        .observation(1., 0.4, "cp")
        .build()]);
    let grid = Theta::from_parts(
        faer::Mat::from_fn(1, 1, |_, _| 0.4),
        ParameterSpace::bounded().add("u", 0., 1.),
    )?;
    let poly = ErrorPoly::new(0.1, 0., 0., 0.);
    let m = ObservationModels::new().add(
        "cp",
        AssayAdditive {
            poly,
            lambda: Fixed(0.),
        },
    )?;
    let original = AssayErrorModels::new().add("cp", AssayErrorModel::additive_fixed(poly, 0.))?;
    for numerical in [false, true] {
        let fit =
            EstimationProblem::nonparametric(eq.clone(), data.clone(), grid.clone(), m.clone())?
                .fit_with(NpbbConfig::new().numerical(numerical).max_cycles(2))?;
        assert_eq!(fit.error_models(), &original);
        assert_eq!(fit.observation_models(), &m);
        let ll = -0.5 * (std::f64::consts::TAU * 0.1 * 0.1).ln();
        assert!((-0.5 * fit.objf() - ll).abs() < 1e-7);
        let bound = fit.certify_with(npbb::OdeOptions {
            max_boxes: 64,
            max_patches: 16,
            ..Default::default()
        })?;
        assert!(bound
            .global_upper
            .is_some_and(|upper| upper >= ll && upper - ll < 1e-6));
    }
    Ok(())
}

#[test]
fn diffusion_optimization_uses_the_declared_observation_model() -> Result<()> {
    let eq = sde! {
        name: "diffusion", params: [ke,v,sd], states: [central], outputs: [cp],
        particles: 16, routes: [bolus(iv) -> central],
        drift: |x, _t, dx| { dx[central] = -ke * x[central]; },
        diffusion: |sigma| { sigma[central] = sd; },
        out: |x, _t, y| { y[cp] = x[central]/v; },
    }
    .with_seed(123)
    .disable_cache();
    let data = Data::new(vec![Subject::builder("p")
        .bolus(0., 100., "iv")
        .observation(0.5, 4.7, "cp")
        .observation(1., 4.3, "cp")
        .build()]);
    let space = ParameterSpace::bounded()
        .add("ke", 0.05, 0.2)
        .add("v", 15., 25.)
        .add("sd", 0.01, 2.);
    let mut grid = Theta::sobol_with_seed(&space, 2, 42)?;
    let m = ObservationModels::new().add("cp", Constant { sd: Fixed(0.3) })?;
    let result = eq.optimize_diffusion(
        &data,
        &mut grid,
        &["sd".into()],
        &m,
        None,
        DiffusionConfig {
            max_iter: 3,
            resampling_samples: 1,
            ..Default::default()
        },
    )?;
    for (point, &ll) in grid.matrix().row_iter().zip(&result.per_point_likelihood) {
        let params: Vec<_> = point.iter().copied().collect();
        let direct = log_likelihood_subject(&eq, data.iter().next().unwrap(), &params, &m)?;
        assert!((ll - direct).abs() < 1e-11);
    }
    Ok(())
}
