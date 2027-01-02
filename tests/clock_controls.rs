//! Public execution checks distinguishing hard invalidity from unresolved integration.
use pmcore::certification::{certify_ode, OdeOptions};
use pmcore::prelude::*;
use pmcore::regions::{RegionError, RegionalModel};

fn assay() -> Result<ObservationModels> {
    Ok(ObservationModels::new().add(
        "cp",
        ObservationModel::AssayAdditive {
            poly: ErrorPoly::new(0.125, 0., 0., 0.),
            lambda: Coefficient::Fixed(0.),
        },
    )?)
}

fn one_at(name: &str, x: f64) -> Result<Theta> {
    Theta::from_parts(
        faer::Mat::from_fn(1, 1, |_, _| x),
        ParameterSpace::bounded().add(name, 0., 2.),
    )
}

#[test]
fn analytical_and_ode_event_clocks_do_not_share_a_rounded_tie() -> Result<()> {
    let source = "name = clock\nkind = analytical\nparams = ke\nstates = a\noutputs = cp\nbolus(iv) -> a\nlag(iv) = LAG\nstructure = one_compartment\nout(cp) = a\n";
    let dynamic = "name = clock\nkind = ode\nparams = ke\nstates = a\noutputs = cp\nlag(iv) = LAG\ndx(a) = bolus(iv) - ke*a\nout(cp) = a\n";
    let data = Data::new(vec![Subject::builder("p")
        .bolus(65536., 1., "iv")
        .observation(65537., 1., "cp")
        .build()]);
    let grid = one_at("ke", 0.)?;
    let weights = Weights::uniform(1);
    let errors = assay()?;
    for (lag, predose) in [
        ("0.999999999996362", false),
        ("1.0", true),
        ("1.000000000003638", true),
    ] {
        let delay = lag.parse::<f64>()?;
        assert_eq!(65536. + delay, 65537.);
        let expected =
            -(0.125 * std::f64::consts::TAU.sqrt()).ln() - if predose { 32. } else { 0. };
        // The ODE path has exact compensated ordering. The analytical path
        // must refuse the overlap and still evaluate an exact tie predose.
        for (src, analytical) in [(source, true), (dynamic, false)] {
            let model =
                RegionalModel::new(&src.replace("LAG", lag), &data, &errors, Default::default());
            if analytical && delay != 1. {
                assert!(matches!(model, Err(RegionError::Unresolved(_))));
                continue;
            }
            let model = model?;
            let proof = certify_ode(&model, &grid, &weights, OdeOptions::replay_only())?;
            let (lo, hi) = proof.likelihood_interval;
            assert!(
                lo <= expected && expected <= hi && hi - lo < 1e-8,
                "{lag}: {lo} {expected} {hi}"
            );
            assert!(proof.global_upper.is_none());
            assert!(!proof.is_certified());
        }
    }
    Ok(())
}

#[cfg(feature = "experimental")]
#[test]
fn undefined_proposal_is_never_an_admissible_required_point() -> Result<()> {
    let src = "name = volume\nkind = ode\nparams = v\nstates = x\noutputs = cp\ndx(x) = bolus(iv)\nout(cp) = x/v\n";
    let data = Data::new(vec![Subject::builder("p")
        .bolus(0., 1., "iv")
        .observation(1., 1., "cp")
        .build()]);
    let model = RegionalModel::new(src, &data, &assay()?, Default::default())?;
    let good = one_at("v", 1.)?;
    let bad = one_at("v", 0.)?;
    let weights = Weights::uniform(1);
    let point = OdeOptions::replay_only();
    assert!(matches!(
        model.ode_proposal(&[f64::NAN], 0),
        Err(RegionError::Invalid(_))
    ));
    assert!(matches!(
        model.ode_patient_proposal(1, &[1.], 0),
        Err(RegionError::Invalid(_))
    ));
    assert!(model.ode_proposal(&[0.], 0).is_err());
    assert!(certify_ode(&model, &bad, &weights, point).is_err());
    model.ode_proposal(&[1.], 0)?;
    let checked = certify_ode(&model, &good, &weights, point)?;
    assert!(!checked.is_certified());
    assert!(checked.global_upper.is_none());
    Ok(())
}

fn evaluate(sd: f64, domain: (f64, f64)) -> std::result::Result<(), RegionError> {
    let source = "name = dosing\nkind = ode\nparams = delay\nstates = x\noutputs = cp\nlag(iv) = delay\ndx(x) = bolus(iv)\nout(cp) = x\n";
    let p = Subject::builder("p")
        .bolus(0., 1., "iv")
        .observation_with_error(
            1.,
            1.,
            "cp",
            ErrorPoly::new(sd, 0., 0., 0.),
            pharmsol::Censor::None,
        )
        .observation(2., 2., "cp")
        .build();
    let errors = ObservationModels::new()
        .add(
            "cp",
            ObservationModel::AssayAdditive {
                poly: ErrorPoly::new(1., 0., 0., 0.),
                lambda: Coefficient::Fixed(0.),
            },
        )
        .unwrap();
    let model = RegionalModel::new(source, &Data::new(vec![p]), &errors, Default::default())?;
    model.enclose(&[domain])?;
    Ok(())
}

#[test]
fn invalid_moving_assay_cannot_be_hidden_by_uncertain_event_order() {
    assert!(matches!(
        evaluate(0., (0.25, 0.25)),
        Err(RegionError::Invalid(_))
    ));
    assert!(matches!(
        evaluate(1., (0.5, 1.5)),
        Err(RegionError::Unresolved(_))
    ));
    let both = evaluate(0., (0.5, 1.5));
    assert!(matches!(both, Err(RegionError::Invalid(_))), "{both:?}");
}
