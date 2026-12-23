//! Shared fixtures for the public and internal CNPO tests.
use super::*;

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
