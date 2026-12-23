//! Blind estimation followed by independent fixed-law verification, using the paper's snapshot.
use anyhow::{ensure, Context, Result};
use pmcore::prelude::*;
use serde_json::json;
use std::time::Instant;

fn main() -> Result<()> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build_global()?;
    for kind in ["explicit", "ode"] {
        for seed in [42, 123, 456] {
            let (eq, src) = if kind == "explicit" {
                npbb::ode_with_source! {
                    name: "formula",
                    params: [vol,k],
                    states: [dummy],
                    outputs: [cp],
                    diffeq: |_x,_t,dx| { dx[dummy]=0.0; },
                    out: |_x,t,y| { y[cp]=4.0*(-k*t).exp()/vol; },
                }
            } else {
                npbb::ode_with_source! {
                    name: "integral",
                    params: [vol,k],
                    states: [amount],
                    outputs: [cp],
                    diffeq: |x,_t,dx| { dx[amount]=bolus[iv]-k*x[amount]; },
                    out: |x,_t,y| { y[cp]=x[amount]/vol; },
                }
            };
            let mut subjects = Vec::new();
            for a in [2., 2.5] {
                for b in [1., 1.5] {
                    let s = Subject::builder(format!("p{}", subjects.len()));
                    let s = if kind == "ode" {
                        s.bolus(0., 4., "iv")
                    } else {
                        s.missing_observation(0., "cp")
                    };
                    subjects.push(s.observation(1., a, "cp").observation(2., b, "cp").build());
                }
            }
            let data = Data::new(subjects);
            let assay = AssayErrorModels::new().add(
                "cp",
                AssayErrorModel::additive_fixed(ErrorPoly::new(0.125, 0., 0., 0.), 0.),
            )?;
            let domain = ParameterSpace::bounded()
                .add("vol", 0.5, 1.6)
                .add("k", 0.2, 1.);
            let grid = Theta::sobol_with_seed(&domain, 2028, seed)?;
            let cfg = NpbbConfig::new().replay_only();
            let model = npbb::RegionalModel::new(src, &data, &assay, cfg.integration)?;
            let start = Instant::now();
            let result = EstimationProblem::nonparametric(eq, data, grid, assay)?.fit_with(cfg)?;
            let fit_s = start.elapsed().as_secs_f64();
            let f = result.npbb().context("missing fit")?;
            let support: Vec<_> = f
                .weights()
                .iter()
                .enumerate()
                .map(|(j, w)| [f.theta().matrix()[(j, 0)], f.theta().matrix()[(j, 1)], w])
                .collect();
            for boxes in [31, 65535] {
                let patches = 65535;
                let t = Instant::now();
                let b = npbb::certify_ode(
                    &model,
                    f.theta(),
                    f.weights(),
                    npbb::OdeOptions {
                        max_boxes: boxes,
                        max_patches: patches,
                        coordinates: npbb::OdeCoordinates::Physical,
                        tolerance: 1e-4,
                    },
                )?;
                let seconds = t.elapsed().as_secs_f64();
                ensure!(
                    b.work.unbounded == 0 && b.global_upper.is_some(),
                    "incomplete upper endpoint"
                );
                println!(
                    "{}",
                    json!({"backend":kind,"seed":seed,"cycles":result.cycles(),"search":format!("{:?}",f.search_stop()),
                   "support":support,"ll":-0.5*result.objf(),"fitted":b.likelihood_interval,"upper":b.global_upper,"gap":b.gap_upper,
                   "fit_s":fit_s,"verify_s":seconds,"patch_limit":patches,"box_limit":boxes,"boxes":b.work.boxes,"patches":b.work.patches,"steps":b.work.regional_steps,"open":b.work.open,"unbounded":b.work.unbounded,"cover":format!("{:?}",b.work.cover),"stop":format!("{:?}",b.stop)})
                );
            }
        }
    }
    Ok(())
}
