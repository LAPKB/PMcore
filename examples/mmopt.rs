//! Optimal sampling times with MMopt, for the example in section 6 of the paper it comes from:
//!
//! Bayard DS, Neely M. Experiment design for nonparametric models based on minimizing Bayes risk:
//! application to voriconazole. J Pharmacokinet Pharmacodyn 2017;44(2):95-111.
//! <https://doi.org/10.1007/s10928-016-9498-5>

use pmcore::mmopt::MmoptProblem;
use pmcore::prelude::*;

fn main() -> Result<()> {
    let equation = ode! {
        name: "mmopt",
        params: [ke, v],
        states: [central],
        outputs: [cp],
        diffeq: |x, _t, dx| {
            dx[central] = infusion[iv] - ke * x[central];
        },
        out: |x, _t, y| {
            y[cp] = x[central] / v;
        },
    };

    // Ten equally probable support points (table 6.1). After a fit, take them from the result.
    let points = [
        [0.090088, 113.7451],
        [0.111611, 93.4326],
        [0.066074, 90.2832],
        [0.108604, 89.2334],
        [0.103047, 112.1093],
        [0.033965, 94.3847],
        [0.100859, 109.8633],
        [0.023174, 111.7920],
        [0.087041, 108.6670],
        [0.095996, 100.3418],
    ];
    let parameters = ParameterSpace::bounded()
        .add("ke", 0.01, 0.2)
        .add("v", 80.0, 120.0);
    let theta = Theta::from_parts(
        faer::Mat::from_fn(points.len(), 2, |i, j| points[i][j]),
        parameters,
    )?;
    let error_models = AssayErrorModels::new().add(
        "cp",
        AssayErrorModel::additive(ErrorPoly::new(0.1, 0.0, 0.0, 0.0), 0.0),
    )?;

    // The paper lets samples be taken at the same time, so this does too.
    let problem = MmoptProblem::new(
        equation,
        theta,
        Weights::uniform(points.len()),
        error_models,
    )?
    .allow_repeats(true);

    // 300 units over one hour, and a candidate sample every 15 minutes for 24 hours.
    let mut candidates = Subject::builder("candidates").infusion(0.0, 300.0, "iv", 1.0);
    for quarter in 1..=96 {
        candidates = candidates.missing_observation(quarter as f64 * 0.25, "cp");
    }
    let candidates = candidates.build();

    println!("Samples  Times                 Bound   Bayes risk  In the paper (table 6.2)");
    for (samples, paper) in [
        (1, "[4.25], 0.5474"),
        (2, "[1.0, 9.5], 0.2947"),
        (3, "[1.0, 1.0, 10.5], 0.2325"),
    ] {
        let result = problem.optimize(&candidates, samples)?;
        let risk = problem.bayes_risk(result.subject(), 1_000_000, 1)?;
        let times = format!("{:?}", result.times());
        let bound = result.bound();
        println!("{samples:<8} {times:<21} {bound:.4}  {risk:.4}      {paper}");
    }

    // Any other design can be judged the same way.
    let design = Subject::builder("design")
        .infusion(0.0, 300.0, "iv", 1.0)
        .missing_observation(1.0, "cp")
        .missing_observation(24.0, "cp")
        .build();
    let risk = problem.bayes_risk(&design, 1_000_000, 1)?;
    println!("Samples at 1 and 24 h give a Bayes risk of {risk:.4} (0.3272 in the paper)");
    Ok(())
}
