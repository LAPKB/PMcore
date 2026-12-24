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
    let assays = AssayErrorModels::new().add(
        "cp",
        AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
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
