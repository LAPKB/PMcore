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

    // An infusion over one hour, and a candidate sample every 15 minutes for 24 hours.
    let regimen = |id: &str, dose: f64| {
        let mut subject = Subject::builder(id).infusion(0.0, dose, "iv", 1.0);
        for quarter in 1..=96 {
            subject = subject.missing_observation(quarter as f64 * 0.25, "cp");
        }
        subject.build()
    };
    let candidates = Data::from(regimen("300 units", 300.0));

    println!("Samples  Times                 Bound   Bayes risk  In the paper (table 6.2)");
    for (samples, paper) in [
        (1, "[4.25], 0.5474"),
        (2, "[1.0, 9.5], 0.2947"),
        (3, "[1.0, 1.0, 10.5], 0.2325"),
    ] {
        let result = problem.optimize(&candidates, samples)?;
        let risk = problem.bayes_risk(result.data(), 1_000_000, 1)?;
        let times = format!("{:?}", result.times());
        let bound = result.bound();
        println!("{samples:<8} {times:<21} {bound:.4}  {risk:.4}      {paper}");
    }

    // Any other design can be judged the same way.
    let design: Data = Subject::builder("design")
        .infusion(0.0, 300.0, "iv", 1.0)
        .missing_observation(1.0, "cp")
        .missing_observation(24.0, "cp")
        .build()
        .into();
    let risk = problem.bayes_risk(&design, 1_000_000, 1)?;
    println!("Samples at 1 and 24 h give a Bayes risk of {risk:.4} (0.3272 in the paper)");

    // Beyond the paper: one schedule for several regimens.
    let regimens = Data::new(vec![
        regimen("50 units", 50.0),
        regimen("300 units", 300.0),
        regimen("1000 units", 1000.0),
    ]);
    let shared = problem.optimize(&regimens, 2)?;
    // The times with the lowest bound don't always have the lowest risk, so a regimen's own times
    // can turn out worse than the shared ones.
    println!("\nOne schedule for three regimens: {:?}", shared.times());
    for (subject, candidates) in shared.data().iter().zip(regimens) {
        let risk = problem.bayes_risk(&subject.clone().into(), 1_000_000, 1)?;
        let own = problem.optimize(&candidates.into(), 2)?;
        let own_risk = problem.bayes_risk(own.data(), 1_000_000, 1)?;
        println!(
            "{:<11} Bayes risk {risk:.4}, and {own_risk:.4} at {:?}, the times with the lowest bound \
             for this regimen alone",
            subject.id(),
            own.times()
        );
    }

    // If the samples are meant to determine the AUC, let mistakes cost the error in that. Here
    // ln(AUC) is ln(dose) - ln(ke * v), so knowing it is the same as knowing ln(ke * v).
    let exposure = problem
        .clone()
        .quantity(|_subject, point| Ok((point[0] * point[1]).ln()));
    println!("\nStandard deviation of ln(AUC) given the samples, for 300 units");
    println!("Samples  To tell support points apart   To determine the AUC");
    for samples in 1..=3 {
        print!("{samples:<8}");
        for problem in [&problem, &exposure] {
            let result = problem.optimize(&candidates, samples)?;
            let sd = exposure.bayes_risk(result.data(), 1_000_000, 1)?.sqrt();
            print!(" {sd:.4} at {:<20}", format!("{:?}", result.times()));
        }
        println!();
    }
    Ok(())
}
