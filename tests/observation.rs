//! Observation models in conditional scoring and population estimation.
#[path = "observation/error_model_entry_points.rs"]
mod error_model_entry_points;
#[path = "observation/error_model_labels.rs"]
mod error_model_labels;
#[path = "observation/estimation.rs"]
mod estimation;
#[path = "observation/numeric_labels.rs"]
mod numeric_labels;
#[path = "observation/particles.rs"]
mod particles;
#[path = "observation/unfitted_outputs.rs"]
mod unfitted_outputs;
use ndarray::{array, s, Array2};
use pharmsol::{Cache, Censor, Event, PharmsolError};
use pmcore::observation::{ResidualErrorModel, ResidualErrorModels};
use pmcore::{
    likelihood::{
        log_likelihood_batch, log_likelihood_matrix, log_likelihood_subject, predict_and_score,
    },
    observation::{Coefficient::*, ObservationError, ObservationModel::*},
    prelude::*,
};

fn row(y: f64, f: f64, censor: Censor) -> Prediction {
    let subject = Subject::builder("p")
        .censored_observation(1., y, "cp", censor)
        .build();
    let Event::Observation(observation) = &subject.occasions()[0].events()[0] else {
        unreachable!()
    };
    observation.to_prediction(f, vec![])
}

fn poly() -> ErrorPoly {
    ErrorPoly::new(0.1, 0.02, 0.001, 0.)
}
fn old() -> AssayErrorModels {
    AssayErrorModels::new()
        .add("cp", AssayErrorModel::additive_fixed(poly(), 0.2))
        .unwrap()
        .add("auc", AssayErrorModel::None)
        .unwrap()
}
fn models() -> ObservationModels {
    ObservationModels::new()
        .add(
            "cp",
            AssayAdditive {
                poly: poly(),
                lambda: Fixed(0.2),
            },
        )
        .unwrap()
        .add("auc", PredictOnly)
        .unwrap()
}
fn subject(id: &str, dose: f64) -> Subject {
    Subject::builder(id)
        .bolus(0., dose, "iv")
        .observation_with_error(0.5, 5., "cp", ErrorPoly::new(0.4, 0., 0., 0.), Censor::None)
        .observation(1., 4.5, "cp")
        .observation(1., 0.1, "auc")
        .missing_observation(1.25, "cp")
        .censored_observation(1.5, 4., "cp", Censor::ALOQ)
        .censored_observation(2., 3., "cp", Censor::BLOQ)
        .reset()
        .bolus(0., dose, "iv")
        .observation(0.5, 4., "cp")
        .build()
}

fn individual_scores(eq: &impl Equation, data: &Data, points: &Array2<f64>) -> Array2<f64> {
    let imported = ObservationModels::try_from(&old()).unwrap();
    Array2::from_shape_fn((data.len(), points.nrows()), |(i, j)| {
        predict_and_score(
            eq,
            data.subjects()[i],
            points.row(j).as_slice().unwrap(),
            &imported,
        )
        .unwrap()
        .1
    })
}

fn compare(eq: &impl Equation, points: &Array2<f64>) {
    let a = subject("p1", 100.);
    let b = subject("p2", 140.);
    let data = Data::new(vec![a.clone(), b]);
    let errors = models();
    let expected = individual_scores(eq, &data, points);
    // Force strided rows and preserve subject and site ordering.
    let sites = points
        .t()
        .to_owned()
        .as_standard_layout()
        .to_owned()
        .reversed_axes();
    assert!(!sites.is_standard_layout());
    let matrix = log_likelihood_matrix(eq, &data, &sites, &errors, false).unwrap();
    assert_eq!(matrix, expected);
    let params = sites.slice(s![0..2, ..]).to_owned();
    let scores = log_likelihood_batch(eq, &data, &params, &errors).unwrap();
    assert_eq!(scores, [expected[(0, 0)], expected[(1, 1)]]);
    assert_eq!(
        log_likelihood_subject(eq, &a, points.row(0).as_slice().unwrap(), &errors).unwrap(),
        scores[0]
    );
    assert!(matches!(
        log_likelihood_batch(eq, &data, points, &errors),
        Err(ObservationError::Shape { .. })
    ));
}

fn analytical() -> equation::Analytical {
    analytical! {
        name: "assay_analytical", params: [ke,v], states: [central], outputs: [cp, auc],
        routes: [bolus(iv) -> central],
        structure: one_compartment,
        out: |x, _t, y| { y[cp] = x[central]/v; y[auc]=x[central]; },
    }
}

#[test]
fn standalone_npod_refinement_uses_the_same_population_score() -> Result<()> {
    use pmcore::algorithms::nonparametric::npod::refine_point;
    let eq = analytical();
    let data = Data::new(vec![subject("first", 100.), subject("second", 120.)]);
    let policy = models();
    let site = [0.35, 25.];
    let score = |p: &[f64]| {
        data.iter()
            .map(|s| log_likelihood_subject(&eq, s, p, &policy))
            .collect::<std::result::Result<Vec<_>, _>>()
    };
    let marginal = score(&site)?;
    let candidate = refine_point(&eq, &data, &policy, &marginal, &site)?;
    let gain: f64 = score(&candidate)?
        .iter()
        .zip(&marginal)
        .map(|(k, q)| (k - q).exp() - 1.)
        .sum();
    assert!(gain > 0.);
    assert!(refine_point(&eq, &data, &policy, &marginal[..1], &site).is_err());
    assert!(refine_point(&eq, &data, &policy, &marginal, &[]).is_err());
    Ok(())
}

#[test]
fn analytical_and_ode_matrix_match_individual_scores() {
    let ode = ode! {
        name: "assay_ode", params: [ke,v], states: [central], outputs: [cp, auc],
        diffeq: |x, _t, dx| { dx[central] = bolus[iv] - ke * x[central]; },
        out: |x, _t, y| { y[cp] = x[central]/v; y[auc]=x[central]; },
    };
    let points = array![[0.1, 20.], [0.2, 20.], [0.3, 10.]];
    compare(&analytical(), &points);
    compare(&ode, &points);
}

fn stochastic() -> equation::SDE {
    sde! {
        name: "assay_sde", params: [ke,v], states: [central], outputs: [cp, auc],
        particles: 32, routes: [bolus(iv) -> central],
        drift: |x, _t, dx| { dx[central] = -ke * x[central]; },
        diffusion: |sigma| { sigma[central] = 2.; },
        out: |x, _t, y| { y[cp] = x[central]/v; y[auc]=x[central]; },
    }
}

#[test]
fn particle_means_cannot_replace_filtering() {
    let eq = stochastic();
    let points = array![[0.1, 20.], [0.2, 25.], [0.3, 18.]];
    for seed in [42, 123, 456] {
        compare(&eq.clone().with_seed(seed), &points);
    }
}

#[test]
fn additive_assays_keep_representable_scales_when_squares_underflow_or_overflow() {
    let point = row(1., 1., Censor::None);
    for sd in [1e-200, 1e-158, 1e200] {
        let assay = AssayErrorModel::additive_fixed(ErrorPoly::new(sd, 0., 0., 0.), 0.);
        assert_eq!(assay.sigma(&point).unwrap(), sd);
        let model = ObservationModel::from(assay);
        assert_eq!(model.sigma(&point).unwrap(), Some(sd));
        assert!(model.log_likelihood(&point).unwrap().is_finite());
    }
}

#[test]
fn fixed_and_estimated_values_have_identical_conditional_scores() {
    let p = row(2., 1.5, Censor::None);
    let combined = Combined {
        additive: Fixed(0.2),
        proportional: Estimate(0.1),
    };
    let score = combined.log_likelihood(&p).unwrap();
    assert!((score - (-1.532644172084782)).abs() < 1e-14);
    for m in [
        Constant { sd: Fixed(0.25) },
        Combined {
            additive: Fixed(0.2),
            proportional: Fixed(0.1),
        },
        AssayProportional {
            poly: ErrorPoly::new(0.25, 0., 0., 0.),
            gamma: Estimate(1.),
        },
        CorrelatedCombined {
            additive: Fixed(0.2),
            proportional: Fixed(0.1),
            correlation: Fixed(0.),
        },
    ] {
        assert!((m.log_likelihood(&p).unwrap() - score).abs() < 1e-14);
    }
    let signed = CorrelatedCombined {
        additive: Fixed(0.2),
        proportional: Fixed(0.1),
        correlation: Fixed(0.5),
    };
    let sd = signed.sigma(&row(2., -1.5, Censor::None)).unwrap().unwrap();
    assert!((sd.powi(2) - 0.0325).abs() < 1e-14);
    assert_eq!(
        Proportional {
            fraction: Fixed(0.2)
        }
        .sigma(&row(2., 0., Censor::None))
        .unwrap(),
        Some(f64::EPSILON.sqrt())
    );
}

#[test]
fn lognormal_density_and_probabilities_use_different_units() {
    let model = LogNormal {
        log_sd: Fixed(0.25),
    };
    let ll = |y, censor| model.log_likelihood(&row(y, 10., censor)).unwrap();
    assert!((ll(10., Censor::None) + 1.835229265078828).abs() < 1e-14);
    for c in [Censor::BLOQ, Censor::ALOQ] {
        assert_eq!(ll(10., c), -std::f64::consts::LN_2);
    }
    assert_eq!(ll(0., Censor::BLOQ), f64::NEG_INFINITY);
    assert_eq!(ll(0., Censor::ALOQ), 0.);
    assert_eq!(ll(0., Censor::None), f64::NEG_INFINITY);
    assert!(model.log_likelihood(&row(1., -1., Censor::None)).is_err());
}

#[test]
fn extreme_censoring_limits_retain_small_probabilities() {
    let m = Constant { sd: Fixed(1.) };
    for (z, expected) in [
        (8., -35.01343715991455),
        (32., -516.3856486257254),
        (40., -804.6084420137538),
    ] {
        let below = m.log_likelihood(&row(-z, 0., Censor::BLOQ)).unwrap();
        let above = m.log_likelihood(&row(z, 0., Censor::ALOQ)).unwrap();
        assert_eq!(below, above);
        assert!((below - expected).abs() < 1e-9);
    }
    assert!(m.log_likelihood(&row(10., 0., Censor::BLOQ)).unwrap() < 0.);
}

#[test]
fn invalid_declarations_and_unknown_outputs_fail_before_scoring() {
    for model in [
        Constant { sd: Fixed(0.) },
        Proportional {
            fraction: Estimate(f64::NAN),
        },
        Combined {
            additive: Fixed(-1.),
            proportional: Fixed(0.2),
        },
        CorrelatedCombined {
            additive: Fixed(1.),
            proportional: Fixed(1.),
            correlation: Fixed(-1.),
        },
    ] {
        assert!(ObservationModels::new().add("cp", model).is_err());
    }
    assert!(models().add("cp", PredictOnly).is_err());
    let undeclared = models().add("typo", PredictOnly).unwrap();
    assert!(matches!(
        log_likelihood_subject(&analytical(), &subject("1", 100.), &[0.1, 20.], &undeclared),
        Err(ObservationError::Simulation(
            PharmsolError::UnknownOutputLabel { .. }
        ))
    ));
    assert!(matches!(
        ObservationModels::new().log_likelihood(&[row(1., 2., Censor::None)]),
        Err(ObservationError::MissingModel(_))
    ));
    assert_eq!(
        PredictOnly
            .log_likelihood(&row(1., f64::NAN, Censor::None))
            .unwrap(),
        0.
    );
    let json = serde_json::to_string(&models()).unwrap();
    assert_eq!(
        serde_json::from_str::<ObservationModels>(&json).unwrap(),
        models()
    );
}

#[test]
fn configured_particle_scores_are_isolated_by_model_and_seed() {
    let eq = stochastic();
    let sub = subject("p1", 100.);
    let mut previous = None;
    for model in [
        AssayAdditive {
            poly: poly(),
            lambda: Fixed(0.2),
        },
        AssayAdditive {
            poly: ErrorPoly::new(0.3, 0.02, 0.001, 0.),
            lambda: Fixed(0.2),
        },
        AssayAdditive {
            poly: poly(),
            lambda: Fixed(0.3),
        },
        AssayProportional {
            poly: poly(),
            gamma: Fixed(0.3),
        },
        Combined {
            additive: Fixed(0.2),
            proportional: Fixed(0.1),
        },
        CorrelatedCombined {
            additive: Fixed(0.2),
            proportional: Fixed(0.1),
            correlation: Fixed(-0.2),
        },
        LogNormal { log_sd: Fixed(0.2) },
    ] {
        let models = ObservationModels::new()
            .add("cp", model)
            .unwrap()
            .add("auc", PredictOnly)
            .unwrap();
        let score =
            |e: &equation::SDE| log_likelihood_subject(e, &sub, &[0.1, 20.], &models).unwrap();
        for seed in [42, 123, 456] {
            let seeded = eq.clone().with_seed(seed);
            let fresh = score(&seeded.clone().disable_cache());
            assert_eq!(score(&seeded), fresh);
            assert_eq!(score(&seeded), fresh);
            if seed == 42 {
                assert_ne!(previous, Some(fresh));
                previous = Some(fresh);
            }
        }
    }
}

#[test]
fn imports_retain_assay_flags_and_the_residual_data_scale() {
    assert_eq!(ObservationModels::try_from(&old()).unwrap(), models());
    let assays = AssayErrorModels::new()
        .add("cp", AssayErrorModel::proportional(poly(), 1.))
        .unwrap();
    let imported = ObservationModels::try_from(&assays).unwrap();
    assert_eq!(
        imported.get("cp"),
        Some(&AssayProportional {
            poly: poly(),
            gamma: Estimate(1.)
        })
    );
    let eq = analytical();
    let data = Data::new(vec![Subject::builder("p")
        .bolus(0., 100., "iv")
        .observation(0.5, 4.7, "cp")
        .observation(1., 4.1, "cp")
        .build()]);
    let params = array![[0.1, 20.]];
    for model in [
        ResidualErrorModel::constant(0.2),
        ResidualErrorModel::proportional(0.1),
        ResidualErrorModel::combined(0.2, 0.1),
        ResidualErrorModel::exponential(0.2),
    ] {
        let old = ResidualErrorModels::new().add("cp", model);
        let new = ObservationModels::try_from(&old).unwrap();
        let rows = eq.predict(data.subjects()[0], &[0.1, 20.]).unwrap();
        let expected = old.total_log_likelihood(
            rows.predictions()
                .iter()
                .map(|row| (row.outeq(), row.observation().unwrap(), row.prediction())),
        );
        let value = log_likelihood_batch(&eq, &data, &params, &new).unwrap()[0];
        assert!((value - expected).abs() < 1e-13);
    }
}

#[test]
fn a_mixed_model_uses_the_same_conditional_likelihood_in_a_batch_and_grid() {
    let eq = analytical();
    let data = Data::new(vec![subject("first", 100.), subject("second", 120.)]);
    let params = array![[0.2, 20.], [0.12, 19.]];
    let models = ObservationModels::new()
        .add(
            "cp",
            Combined {
                additive: Fixed(0.2),
                proportional: Estimate(0.1),
            },
        )
        .unwrap()
        .add("auc", LogNormal { log_sd: Fixed(0.4) })
        .unwrap();
    let batch = log_likelihood_batch(&eq, &data, &params, &models).unwrap();
    let grid = log_likelihood_matrix(&eq, &data, &params, &models, false).unwrap();
    for (i, s) in data.iter().enumerate() {
        let p = params.row(i);
        let rows = eq.predict(s, p.as_slice().unwrap()).unwrap();
        assert_eq!(batch[i], grid[(i, i)]);
        assert_eq!(batch[i], models.log_likelihood(rows.predictions()).unwrap());
        assert!(batch[i].is_finite());
    }
}

#[test]
fn loading_cannot_bypass_validation() {
    for s in [
        r#"{"cp":"PredictOnly","cp":{"Constant":{"sd":{"Fixed":1.0}}}}"#,
        r#"{"cp":{"Constant":{"sd":{"Estimate":-0.1}}}}"#,
    ] {
        assert!(serde_json::from_str::<ObservationModels>(s).is_err());
    }
}

#[test]
fn extreme_measurement_units_preserve_the_normal_density() {
    let sd = 1e308;
    let score = Constant { sd: Fixed(sd) }
        .log_likelihood(&row(sd, -sd, Censor::None))
        .unwrap();
    let reference = Constant { sd: Fixed(1.) }
        .log_likelihood(&row(2., 0., Censor::None))
        .unwrap();
    assert!((score + sd.ln() - reference).abs() < 1e-12);
}

#[cfg(feature = "dsl")]
#[test]
fn runtime_models_use_the_same_scorer_as_native_models() {
    use pharmsol::dsl::{compile_module_source_to_runtime, CompiledRuntimeModel};
    fn check(eq: &impl Equation) {
        let old = AssayErrorModels::new()
            .add("cp", AssayErrorModel::additive_fixed(poly(), 0.2))
            .unwrap();
        let m = ObservationModels::try_from(&old).unwrap();
        let s = Subject::builder("p1")
            .bolus(0., 100., "iv")
            .observation(0.5, 5., "cp")
            .censored_observation(1.5, 4., "cp", Censor::BLOQ)
            .build();
        let p = [0.2, 20.];
        assert_eq!(
            log_likelihood_subject(eq, &s, &p, &m).unwrap(),
            predict_and_score(eq, &s, &p, &m).unwrap().1
        );
    }
    for (kind, body) in [
        ("ode", "dx(central) = bolus(iv) - ke * central"),
        (
            "analytical",
            "bolus(iv) -> central\nstructure = one_compartment",
        ),
        (
            "sde",
            "particles = 16\ndx(central) = -ke * central + bolus(iv)\nnoise(central) = 0.1",
        ),
    ] {
        let src = format!("name = obs_{kind}\nkind = {kind}\nparams = ke, v\nstates = central\noutputs = cp\n{body}\nout(cp) = central / v\n");
        match compile_module_source_to_runtime(&src, None, |_, _| {}).unwrap() {
            CompiledRuntimeModel::Ode(eq) => check(&eq),
            CompiledRuntimeModel::Analytical(eq) => check(&eq),
            CompiledRuntimeModel::Sde(eq) => check(&eq),
        }
    }
}

#[test]
fn missing_unmodeled_measurement_is_neutral_but_keeps_the_particle_draw() {
    let sub = Subject::builder("p")
        .bolus(0., 100., "iv")
        .missing_observation(0.5, "auc")
        .observation(1., 4.5, "cp")
        .build();
    let eq = stochastic();
    let p = [0.2, 20.];
    let obs = AssayErrorModel::additive_fixed(poly(), 0.2);
    let cp = AssayErrorModels::new().add("cp", obs.clone()).unwrap();
    let both = cp.clone().add("auc", obs).unwrap();
    let new = ObservationModels::try_from(&cp).unwrap();
    let expected = predict_and_score(&eq, &sub, &p, &both.into()).unwrap().1;
    assert_eq!(
        log_likelihood_subject(&eq, &sub, &p, &new).unwrap(),
        expected
    );
}

#[test]
fn grid_order_is_independent_of_parallel_axis_and_empty_dimensions() {
    let eq = analytical();
    let data = Data::new(vec![subject("first", 100.), subject("second", 120.)]);
    let points = array![[0.1, 20.], [0.2, 20.], [0.3, 10.]];
    let expected = individual_scores(&eq, &data, &points);
    for workers in [1, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let actual = pool
            .install(|| log_likelihood_matrix(&eq, &data, &points, &models(), false))
            .unwrap();
        assert_eq!(actual, expected);
    }
    let empty = Data::new(vec![]);
    let zero = Array2::zeros((0, 2));
    assert_eq!(
        log_likelihood_matrix(&eq, &empty, &points, &models(), false)
            .unwrap()
            .dim(),
        (0, 3)
    );
    assert_eq!(
        log_likelihood_matrix(&eq, &data, &zero, &models(), false)
            .unwrap()
            .dim(),
        (2, 0)
    );
    assert!(log_likelihood_batch(&eq, &empty, &zero, &models())
        .unwrap()
        .is_empty());
}
