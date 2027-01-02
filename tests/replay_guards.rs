//! Public replay and guide guards, independent of stored patient data.
#![cfg(feature = "experimental")]

use pmcore::certification::{certify_ode, OdeOptions, OdeStop};
use pmcore::experimental::support::{panel::LastReplay, price_sites, replay};
use pmcore::prelude::*;
use pmcore::regions::{Integration, RegionalModel};

const DOMAIN: &[(f64, f64)] = &[(0., 1.)];
const ODE: &str = "name = site\nkind = ode\nparams = u\nstates = x\noutputs = cp\ndx(x) = bolus(iv)\nout(cp) = u*x\n";

fn model(
    source: &str,
    time: f64,
    dose: f64,
    y: f64,
    sigma: f64,
    config: Integration,
) -> Result<RegionalModel> {
    let subject = Subject::builder("p")
        .bolus(time, dose, "iv")
        .observation(1., y, "cp")
        .build();
    let errors = ObservationModels::new().add(
        "cp",
        ObservationModel::AssayAdditive {
            poly: ErrorPoly::new(sigma, 0., 0., 0.),
            lambda: Coefficient::Fixed(0.),
        },
    )?;
    Ok(RegionalModel::new(
        source,
        &Data::new(vec![subject]),
        &errors,
        config,
    )?)
}

fn base() -> Result<RegionalModel> {
    model(ODE, 0., 1., 1., 0.25, Integration::default())
}

fn grid() -> Result<Theta> {
    Theta::from_parts(
        faer::Mat::from_fn(1, 1, |_, _| 0.5),
        ParameterSpace::bounded().add("u", 0., 1.),
    )
}

#[test]
fn raw_batch_is_bound_to_all_model_inputs_even_when_prediction_matches() -> Result<()> {
    let m = base()?;
    let t = grid()?;
    let w = Weights::uniform(1);
    let b = replay(&m, &t, &w)?;
    let normal = price_sites(&base()?, &t, OdeOptions::replay_only(), DOMAIN, &b)?;
    assert_eq!(normal.stop, OdeStop::ReplayOnly);
    let changed = ODE.replace("u*x", "2*u*x");
    let config = Integration::default();
    let variants = [
        model(&changed, 0., 1., 1., 0.25, config)?,
        model(ODE, 0.5, 1., 1., 0.25, config)?,
        model(ODE, 0., 2., 1., 0.25, config)?,
        model(ODE, 0., 1., 0.5, 0.25, config)?,
        model(ODE, 0., 1., 1., 0.5, config)?,
        model(
            ODE,
            0.,
            1.,
            1.,
            0.25,
            Integration {
                max_attempts: 8191,
                ..config
            },
        )?,
    ];
    for (index, other) in variants.iter().enumerate() {
        let p = price_sites(other, &t, OdeOptions::replay_only(), DOMAIN, &b);
        assert!(p.is_err(), "accepted substitution {index}: {p:?}");
    }
    Ok(())
}

#[test]
fn last_replay_reuses_points_only_with_identical_problem_inputs() -> Result<()> {
    let m = base()?;
    let t = grid()?;
    let w = Weights::uniform(1);
    let mut previous = LastReplay::default();
    let (mut sites, mut hits) = (0, 0);
    let original = previous.score(&m, &t, &w, None, (&mut sites, &mut hits))?;
    assert_eq!((sites, hits), (1, 0));
    previous.score(&base()?, &t, &w, None, (&mut sites, &mut hits))?;
    assert_eq!((sites, hits), (1, 1));
    let other = model(ODE, 0., 2., 1., 0.25, Integration::default())?;
    let fresh = previous.score(&other, &t, &w, None, (&mut sites, &mut hits))?;
    assert_eq!((sites, hits), (2, 1));
    assert_ne!(fresh.reference().ll, original.reference().ll);
    assert_eq!(fresh.reference().ll, replay(&other, &t, &w)?.reference().ll);
    Ok(())
}

#[test]
fn nonfinite_guide_scores_are_rejected_even_without_a_search() -> Result<()> {
    let t = grid()?;
    let m = base()?;
    let mut b = replay(&m, &t, &Weights::uniform(1))?;
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        b.atoms[0].ll[0] = invalid;
        let result = price_sites(&m, &t, OdeOptions::replay_only(), DOMAIN, &b);
        assert!(result.is_err(), "accepted {invalid}: {result:?}");
    }
    Ok(())
}

#[test]
fn invalid_guide_cannot_disappear_in_anchor_thinning() -> Result<()> {
    let t = grid()?;
    let m = base()?;
    let mut b = replay(&m, &t, &Weights::uniform(1))?;
    let mut extra = b.atoms[0].clone();
    extra.point[0] = 2.;
    b.atoms.push(extra);
    // Sorted anchors are [0.5, 2]. The final checker only sees 0.5 with a cap of one.
    let result = price_sites(&m, &t, OdeOptions::replay_only(), DOMAIN, &b);
    assert!(
        result.is_err(),
        "accepted omitted out-of-domain anchor: {result:?}"
    );
    Ok(())
}

#[test]
fn a_witness_is_a_recomputation_recipe_and_never_a_cached_decision() -> Result<()> {
    let t = grid()?;
    let w = Weights::uniform(1);
    let m = base()?;
    let best = model(ODE, 0., 2., 1., 0.25, Integration::default())?;
    let saved = certify_ode(&best, &t, &w, OdeOptions::default())?;
    assert!(saved.is_certified());
    // On the original cohort u=0.5 has a feasible improvement of exactly two.
    // The exported recipe may either be explicitly refused or fully recomputed.
    if let Ok(recheck) = saved.witness().recheck(&m, &t, &w, OdeOptions::default()) {
        assert!(!recheck.is_certified());
        assert!(recheck.gap_upper.is_none_or(|delta| delta >= 2.));
        assert_eq!(
            recheck.likelihood_interval,
            replay(&m, &t, &w)?.reference().ll
        );
    }
    Ok(())
}
