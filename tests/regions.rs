//! Exercise the public API from a downstream crate.
use pharmsol::Censor;
use pmcore::prelude::*;
use pmcore::regions::{Integration, RegionError, RegionalModel};
use std::f64::consts::{LN_2, TAU};

#[test]
fn bounds_follow_subject_order_and_include_the_entire_record() -> Result<()> {
    let equation = ode! {
        name: "iv",
        params: [ke, v],
        states: [a],
        outputs: [cp],
        diffeq: |x, _t, dx| { dx[a] = bolus[iv] - ke * x[a]; },
        out: |x, _t, y| { y[cp] = x[a] / v; },
    };
    let data = Data::new(vec![
        Subject::builder("B")
            .bolus(0., 100., "iv")
            .observation(1., 8., "cp")
            .observation(2., 6., "cp")
            .build(),
        Subject::builder("A")
            .censored_observation(0., 0., "cp", Censor::BLOQ)
            .build(),
    ]);
    let assays = ObservationModels::new().add(
        "cp",
        ObservationModel::AssayAdditive {
            poly: ErrorPoly::new(1., 0., 0., 0.),
            lambda: Coefficient::Fixed(0.),
        },
    )?;
    let model = RegionalModel::from_equation(&equation, &data, &assays, Integration::default())?;
    assert_eq!(model.parameters(), ["ke", "v"]);

    let region = model.enclose(&[(0.2, 0.3), (9., 11.)])?;
    let mut bounds = region.log_likelihoods();
    assert_eq!(bounds.len(), 2);
    let (lo, hi) = bounds.next().unwrap();
    let (left, right) = bounds.next().unwrap();
    assert!(left <= -LN_2 && -LN_2 <= right);
    for ke in [0.2_f64, 0.25, 0.3] {
        for v in [9., 10., 11.] {
            let prediction = |t: f64| 100. * (-ke * t).exp() / v;
            let ll =
                -TAU.ln() - 0.5 * ((8. - prediction(1.)).powi(2) + (6. - prediction(2.)).powi(2));
            assert!(lo <= ll && ll <= hi);
            let point = model.enclose(&[(ke, ke), (v, v)])?;
            let (low, high) = point.log_likelihoods().next().unwrap();
            assert!(low <= ll && ll <= high && high - low < 1e-8);
        }
    }
    for invalid in [
        &[(0.3, 0.2), (9., 11.)][..],
        &[(0.2, 0.3)],
        &[(0.2, f64::NAN), (9., 11.)],
    ] {
        assert!(matches!(
            model.enclose(invalid),
            Err(RegionError::Invalid(_))
        ));
    }
    Ok(())
}

#[test]
fn npag_and_npod_bound_the_same_known_maximum_without_an_extension() -> Result<()> {
    let equation = ode! {
        name: "location", params: [u], states: [x], outputs: [cp],
        diffeq: |_x, _t, dx| { dx[x] = 0.; },
        out: |_x, _t, y| { y[cp] = u; },
    };
    let data = Data::new(vec![Subject::builder("p")
        .observation(1., 0.5, "cp")
        .build()]);
    let grid = Theta::from_parts(
        faer::Mat::from_fn(1, 1, |_, _| 0.5),
        ParameterSpace::bounded().add("u", 0., 1.),
    )?;
    let errors = ObservationModels::new().add(
        "cp",
        ObservationModel::AssayAdditive {
            poly: ErrorPoly::new(0.1, 0., 0., 0.),
            lambda: Coefficient::Fixed(0.),
        },
    )?;
    let problem = || {
        EstimationProblem::nonparametric(
            equation.clone(),
            data.clone(),
            grid.clone(),
            errors.clone(),
        )
    };
    let optimum = -(0.1 * TAU.sqrt()).ln();
    for fit in [
        problem()?.fit_with(NPAG::new().max_cycles(1).progress(false))?,
        problem()?.fit_with(NPOD::new().max_cycles(1).progress(false))?,
    ] {
        let bound = fit.certify()?;
        assert!(bound.is_certified());
        assert!(bound.likelihood_interval.0 <= optimum && optimum <= bound.global_upper.unwrap());
        let replay = fit.certify_with(pmcore::certification::OdeOptions::replay_only())?;
        assert_eq!(bound.likelihood_interval, replay.likelihood_interval);
        assert!(replay.global_upper.is_none());
    }
    Ok(())
}

#[test]
fn regional_inputs_require_fixed_assays_for_each_scored_output() -> Result<()> {
    use Coefficient::{Estimate, Fixed};
    let eq = ode! {
        name: "multi",
        params: [k],
        states: [a],
        outputs: [cp, effect],
        diffeq: |x, _t, dx| { dx[a] = -k*x[a]; },
        out: |x, _t, y| { y[cp] = x[a]; y[effect]=k; },
    };
    let data = Data::new(vec![Subject::builder("p")
        .observation(1., 0.1, "cp")
        .observation(1., 0.2, "effect")
        .build()]);
    let assay = |lambda| ObservationModel::AssayAdditive {
        poly: ErrorPoly::new(0.5, 0., 0., 0.),
        lambda,
    };
    let models = ObservationModels::new().add("cp", assay(Fixed(0.)))?;
    let build = |effect| -> Result<_> {
        let errors = models.clone().add("effect", effect)?;
        Ok(RegionalModel::from_equation(
            &eq,
            &data,
            &errors,
            Integration::default(),
        )?)
    };
    build(ObservationModel::PredictOnly)?;
    build(assay(Fixed(0.)))?;
    for bad in [
        assay(Estimate(0.1)),
        ObservationModel::Proportional {
            fraction: Fixed(0.2),
        },
    ] {
        let error = build(bad)
            .err()
            .expect("unsupported model should fail")
            .to_string();
        assert!(
            error.contains("effect") && error.contains("fixed assay"),
            "{error}"
        );
    }
    Ok(())
}
