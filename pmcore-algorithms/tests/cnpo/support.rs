//! Model, assay and replay fixtures shared by CNPO integration tests.
use faer::Mat;
use pmcore::prelude::*;
use pmcore_algorithms::{cnpo, CNPO};

pub fn fixed(outputs: &[&str], sd: f64) -> Result<AssayErrorModels> {
    let mut errors = AssayErrorModels::new();
    for &name in outputs {
        errors = errors.add(
            name,
            AssayErrorModel::additive_fixed(ErrorPoly::new(sd, 0., 0., 0.), 0.),
        )?;
    }
    Ok(errors)
}

pub fn assay(sd: f64) -> Result<AssayErrorModels> {
    fixed(&["cp"], sd)
}

#[track_caller]
pub fn assert_same_cover(a: &cnpo::OdeBound, b: &cnpo::OdeBound) {
    assert_eq!(a.work, b.work);
    assert_eq!(a.global_upper, b.global_upper);
}

#[cfg(feature = "dsl")]
pub fn ode(src: &str) -> Result<pharmsol::dsl::RuntimeOdeModel> {
    use pharmsol::dsl::{compile_module_source_to_runtime, CompiledRuntimeModel};
    match compile_module_source_to_runtime(src, None, |_, _| {})? {
        CompiledRuntimeModel::Ode(runtime) => Ok(runtime),
        _ => anyhow::bail!("expected an ODE"),
    }
}

pub fn budget(max_patches: usize, max_boxes: usize) -> cnpo::OdeOptions {
    cnpo::OdeOptions {
        max_patches,
        max_boxes,
        ..CNPO::new().verification
    }
}

pub fn location() -> ODE {
    ode! {
        name: "location",
        params: [u],
        states: [central],
        outputs: [cp],
        diffeq: |_x, _t, dx| { dx[central] = 0.0; },
        out: |_x, _t, y| { y[cp] = u; },
    }
}

pub fn unit_grid(rows: &[f64]) -> Result<Theta> {
    Theta::from_parts(
        Mat::from_fn(rows.len(), 1, |i, _| rows[i]),
        ParameterSpace::bounded().add("u", 0., 1.),
    )
}

pub fn location_problem(
    eq: ODE,
    data: Data,
    start: f64,
    free: bool,
) -> Result<EstimationProblem<ODE, NonParametric>> {
    let errors = if free {
        let poly = ErrorPoly::new(0.1, 0., 0., 0.);
        AssayErrorModels::new().add("cp", AssayErrorModel::additive(poly, 0.1))?
    } else {
        assay(0.1)?
    };
    EstimationProblem::nonparametric(eq, data, unit_grid(&[start])?, errors)
}

#[cfg(feature = "dsl")]
pub fn analytical(src: &str) -> Result<pharmsol::dsl::RuntimeAnalyticalModel> {
    use pharmsol::dsl::{compile_module_source_to_runtime, CompiledRuntimeModel};
    match compile_module_source_to_runtime(src, None, |_, _| {})? {
        CompiledRuntimeModel::Analytical(runtime) => Ok(runtime),
        _ => anyhow::bail!("expected analytical driver"),
    }
}

pub const ORAL: &str = r#"
name = oral
kind = analytical
params = ke, ka
states = depot, central
outputs = cp
bolus(oral) -> depot
structure = one_compartment_with_absorption
out(cp) = central
"#;

pub const KE: f64 = 0.25;

pub fn oral_data(missing: bool) -> Data {
    let p = Subject::builder("p").bolus(0., 6., "oral");
    let p = if missing {
        p.observation(0., 0., "cp").missing_observation(2., "cp")
    } else {
        p.observation(2., 12. * KE * (-2. * KE).exp(), "cp")
    };
    Data::new(vec![p.build()])
}
