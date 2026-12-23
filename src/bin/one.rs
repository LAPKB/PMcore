use anyhow::{ensure, Result};
use pharmsol::{
    dsl::{compile_module_source_to_runtime, CompiledRuntimeModel},
    Censor, Equation,
};
use pmcore::prelude::*;
use serde_json::json;
fn check<E: Equation + pmcore::model::EquationMetadataSource>(
    eq: E,
    src: &str,
    kind: &str,
    seed: usize,
    scenario: usize,
    mixed: bool,
) -> Result<()> {
    let count = if mixed { 4 } else { 2 };
    let mut subjects = vec![];
    for i in 0..count {
        let mut b = Subject::builder(i.to_string()).bolus(0., 2., "dose");
        if scenario > 0 {
            b = b.bolus(1., 0.5, "dose").infusion(0.5, 1., "iv", 1.);
        }
        if scenario == 2 {
            b = b.bolus(2., 3., "dose");
        }
        b = match i {
            0 | 1 => b.observation(2., 1. + 0.5 * i as f64, "cp"),
            _ => b.censored_observation(
                2.,
                1.25,
                "cp",
                if i == 2 { Censor::BLOQ } else { Censor::ALOQ },
            ),
        };
        subjects.push(b.build());
    }
    let assay = AssayErrorModels::new().add(
        "cp",
        AssayErrorModel::additive_fixed(ErrorPoly::new(0.125, 0., 0., 0.), 0.),
    )?;
    let domain = ParameterSpace::bounded().add("ke", 0.05, 1.5);
    let initial = Theta::sobol_with_seed(&domain, 16, seed.try_into()?)?;
    let data = Data::new(subjects);
    let cfg = NpbbConfig::new().replay_only();
    let model = npbb::RegionalModel::new(src, &data, &assay, cfg.integration)?;
    let p = EstimationProblem::nonparametric(eq, data, initial, assay)?;
    let result = p.fit_with(cfg)?;
    let fit = result.npbb().unwrap();
    let proof = npbb::certify_ode(
        &model,
        fit.theta(),
        fit.weights(),
        npbb::OdeOptions {
            max_boxes: 255,
            max_patches: 32,
            ..Default::default()
        },
    )?;
    ensure!(fit.theta().nspp() <= count);
    let rows = fit
        .theta()
        .matrix()
        .row_iter()
        .zip(fit.weights().iter())
        .map(|(r, w)| [r[0], w])
        .collect::<Vec<_>>();
    println!(
        "{}",
        json!({"backend":kind,"scenario":scenario,"seed":seed,"mixed":mixed,"ll":fit.report_interval(),"rows":rows,"stop":format!("{:?}",fit.search_stop()),"upper":proof.global_upper,"gap":proof.gap_upper,"boxes":proof.work.boxes,"work":fit.work().new_sites,"cycles":result.cycles()})
    );
    Ok(())
}
fn main() -> Result<()> {
    for scenario in 0..=2 {
        for mixed in [false, true] {
            for seed in [42, 123, 456] {
                for kind in ["ode", "analytical"] {
                    let body = if kind == "ode" {
                        "dx(a) = bolus(dose) + infusion(iv) - ke*a"
                    } else {
                        "bolus(dose) -> a\ninfusion(iv) -> a\nstructure = one_compartment"
                    };
                    let src=format!("name = exact\nkind = {kind}\nparams = ke\nstates = a\noutputs = cp\n{body}\nout(cp) = a\n");
                    let out = match compile_module_source_to_runtime(&src, None, |_, _| {})? {
                        CompiledRuntimeModel::Ode(eq) => {
                            check(eq, &src, kind, seed, scenario, mixed)
                        }
                        CompiledRuntimeModel::Analytical(eq) => {
                            check(eq, &src, kind, seed, scenario, mixed)
                        }
                        _ => anyhow::bail!("unexpected equation"),
                    };
                    out?;
                }
            }
        }
    }
    Ok(())
}
