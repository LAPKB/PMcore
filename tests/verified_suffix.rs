//! Check the implicit suffix on a smooth system with an analytic solution.
#![cfg(feature = "experimental")]

use pmcore::experimental::support::trial;
use pmcore::prelude::*;
use pmcore::regions::RegionalModel;

use pmcore::regions::{Integration, RegionError};

const SYSTEM: &str = r#"
name = late_saturation
kind = ode
params = p
states = amount, removed
outputs = cp
loss = p * amount / (0.00001 + amount)
dx(amount) = bolus(iv) - loss
dx(removed) = loss
out(cp) = amount
"#;

fn problem(config: Integration) -> Result<RegionalModel> {
    let row = Subject::builder("p")
        .bolus(0., 1., "iv")
        .observation(4., 0.25, "cp")
        .build();
    let err = ObservationModels::new().add(
        "cp",
        ObservationModel::AssayAdditive {
            poly: ErrorPoly::new(1., 0., 0., 0.),
            lambda: Coefficient::Fixed(0.),
        },
    )?;
    Ok(RegionalModel::new(
        SYSTEM,
        &Data::new(vec![row]),
        &err,
        config,
    )?)
}

#[test]
fn rapid_decay_in_smooth_interval() -> Result<()> {
    // At rate one, x + 1e-5 log(x) = 1 - t. Thus at t=4,
    // 0 < x < exp(-300000). Bound the error of using zero here
    // well inside the last digit of the Gaussian log density.
    let cfg = Integration::default();
    let m = problem(cfg)?;
    let (a, trials) = trial::values(&m, &[1.])?;
    let limit = -0.5 * std::f64::consts::TAU.ln() - 0.03125;
    assert!(a.len() == 1 && a[0].is_valid() && trials <= cfg.max_attempts);
    assert!(a[0].lower() <= limit + 1e-14 && a[0].upper() >= limit - 1e-14);
    assert!(a[0].upper() - a[0].lower() < 1e-6);
    println!(
        "\nsaturated\t{trials}\t{:.17e}\t{:.17e}",
        a[0].lower(),
        a[0].upper()
    );
    Ok(())
}

#[test]
fn insufficient_allowance_still_fails() -> Result<()> {
    let m = problem(Integration {
        max_attempts: 1,
        ..Default::default()
    })?;
    assert!(matches!(
        trial::values(&m, &[1.]),
        Err(RegionError::Unresolved(_))
    ));
    Ok(())
}
