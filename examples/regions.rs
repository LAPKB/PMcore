//! Bound each subject's log likelihood over a range of elimination rates and volumes.
//! cargo run --features cnpo --example regions

use pmcore::prelude::*;
use pmcore::regions::{Integration, RegionalModel};

fn main() -> Result<()> {
    let equation = ode! {
        name: "decay",
        params: [ke, v],
        states: [central],
        outputs: [cp],
        diffeq: |x, _t, dx| { dx[central] = bolus[iv] - ke * x[central]; },
        out: |x, _t, y| { y[cp] = x[central] / v; },
    };
    let data = Data::new(vec![
        Subject::builder("A")
            .bolus(0., 100., "iv")
            .observation(1., 8., "cp")
            .observation(2., 6., "cp")
            .build(),
        Subject::builder("B")
            .bolus(0., 50., "iv")
            .observation(1., 3., "cp")
            .build(),
    ]);
    let assays = AssayErrorModels::new().add(
        "cp",
        AssayErrorModel::additive_fixed(ErrorPoly::new(0.5, 0., 0., 0.), 0.),
    )?;
    let model = RegionalModel::from_equation(&equation, &data, &assays, Integration::default())?;

    // Bounds follow the declaration order. Use (x, x) to fix a parameter.
    let region = model.enclose(&[(0.20, 0.30), (9., 11.)])?;
    for (subject, (lower, upper)) in data.iter().zip(region.log_likelihoods()) {
        println!(
            "Subject {} has log likelihood in [{lower}, {upper}]",
            subject.id()
        );
    }
    Ok(())
}
