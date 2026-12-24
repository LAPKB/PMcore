use super::support;
use pmcore::observation::{
    Coefficient::Fixed,
    ObservationModel::{AssayAdditive, Constant},
};
use pmcore::prelude::*;
use pmcore_algorithms::{cnpo, CNPO};

#[test]
fn neither_backend_may_drop_a_residual_output() -> Result<()> {
    let eq = ode! {
        name: "mixed", params: [u], states: [x], outputs: [cp, auc],
        diffeq: |_x, _t, dx| { dx[x] = 0.; },
        out: |_x, _t, y| { y[cp] = u; y[auc] = 2. * u; },
    };
    let data = Data::new(vec![Subject::builder("p")
        .observation(0., 0.4, "cp")
        .observation(1., 1., "auc")
        .build()]);
    let mixed = ObservationModels::new()
        .add(
            "cp",
            AssayAdditive {
                poly: ErrorPoly::new(0.1, 0., 0., 0.),
                lambda: Fixed(0.2),
            },
        )?
        .add("auc", Constant { sd: Fixed(100.) })?;
    let problem = || {
        EstimationProblem::nonparametric(
            eq.clone(),
            data.clone(),
            support::unit_grid(&[0.4])?,
            mixed.clone(),
        )
    };
    for numerical in [false, true] {
        let error = problem()?
            .fit_with(CNPO::new().numerical(numerical))
            .unwrap_err();
        assert!(error.to_string().contains("fixed assay models"));
    }
    Ok(())
}

#[test]
fn fixed_assays_reach_both_cnpo_backends_and_preserve_verification() -> Result<()> {
    let eq = ode! {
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
                .fit_with(CNPO::new().numerical(numerical).max_cycles(2))?;
        assert_eq!(fit.error_models(), &original);
        assert_eq!(fit.observation_models(), &m);
        let ll = -0.5 * (std::f64::consts::TAU * 0.1 * 0.1).ln();
        assert!((-0.5 * fit.objf() - ll).abs() < 1e-7);
        let bound = fit.certify_with(cnpo::OdeOptions {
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
