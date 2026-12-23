use ndarray::array;
use pharmsol::{prelude::*, simulator::V, Cache, Covariates, SDE};
use pmcore::{
    likelihood::{log_likelihood_matrix, log_likelihood_subject, predict_and_score},
    observation::{Coefficient::Fixed, ObservationModel, ObservationModels},
};

fn simple_sde() -> SDE {
    let drift = |x: &V, _p: &V, _t: f64, dx: &mut V, rateiv: &V, _cov: &Covariates| {
        dx[0] = rateiv[0] - x[0];
    };
    let diffusion = |_p: &V, g: &mut V| {
        g[0] = 1.0;
    };
    let lag = |_p: &V, _t: f64, _cov: &Covariates| lag! {};
    let fa = |_p: &V, _t: f64, _cov: &Covariates| fa! {};
    let init = |_p: &V, _t: f64, _cov: &Covariates, x: &mut V| {
        x[0] = 0.0;
    };
    let out = |x: &V, p: &V, _t: f64, _cov: &Covariates, y: &mut V| {
        fetch_params!(p, _ke, v);
        y[0] = x[0] / v;
    };

    SDE::new(drift, diffusion, lag, fa, init, out, 128)
        .with_nstates(1)
        .with_ndrugs(1)
        .with_nout(1)
}

fn filter_subject() -> Subject {
    Subject::builder("filter")
        .infusion(0.0, 100.0, 0, 1.0)
        .observation(0.5, 0.8, 0)
        .observation(1.0, 1.2, 0)
        .observation(2.0, 0.9, 0)
        .build()
}

fn constant(sd: f64) -> ObservationModels {
    ObservationModels::new()
        .add(0, ObservationModel::Constant { sd: Fixed(sd) })
        .unwrap()
}

#[test]
fn one_filtered_pass_retains_each_cloud_before_resampling() -> anyhow::Result<()> {
    let eq = simple_sde().disable_cache();
    let subject = filter_subject();
    let models = constant(0.5);
    let parameters = [1., 50.];
    let direct = log_likelihood_subject(&eq, &subject, &parameters, &models)?;
    let (predictions, ll) = predict_and_score(&eq, &subject, &parameters, &models)?;
    assert!(ll.is_finite());
    assert_eq!(ll, direct);
    assert_eq!(predictions.dim(), (128, 3));
    let unfiltered = eq.predict(&subject, &parameters)?;
    let columns_equal = |j: usize| {
        predictions
            .column(j)
            .iter()
            .map(Prediction::prediction)
            .eq(unfiltered.column(j).iter().map(Prediction::prediction))
    };
    assert!(columns_equal(0));
    assert!(!columns_equal(2));
    Ok(())
}

#[test]
fn repeated_subjects_and_points_share_a_key_without_blocking() -> anyhow::Result<()> {
    let eq = simple_sde();
    let subject = filter_subject();
    let data = Data::new(vec![subject.clone(); 6]);
    let points = array![[1., 50.], [1., 50.], [1., 40.]];
    let models = constant(0.5);
    let matrix = log_likelihood_matrix(&eq, &data, &points, &models, false)?;
    let uncached = eq.disable_cache();
    for (j, p) in points.rows().into_iter().enumerate() {
        let direct = log_likelihood_subject(&uncached, &subject, p.as_slice().unwrap(), &models)?;
        assert!(matrix.column(j).iter().all(|ll| *ll == direct));
    }
    Ok(())
}

#[test]
fn particle_filter_distinguishes_extreme_tails_from_impossible_observations() -> anyhow::Result<()>
{
    let eq = simple_sde().disable_cache();
    let subject = Subject::builder("far")
        .observation(1., 1e6, 0)
        .observation(2., 1., 0)
        .build();
    let p = [1., 50.];
    let tail = log_likelihood_subject(&eq, &subject, &p, &constant(1e-3))?;
    assert!(tail.is_finite());
    assert_eq!(tail.exp(), 0.);
    let tiny = ObservationModels::new().add(
        0,
        ObservationModel::AssayAdditive {
            poly: ErrorPoly::new(1e-200, 0., 0., 0.),
            lambda: Fixed(0.),
        },
    )?;
    assert_eq!(
        log_likelihood_subject(&eq, &subject, &p, &tiny)?,
        f64::NEG_INFINITY
    );
    let (rows, ll) = predict_and_score(&eq, &subject, &p, &tiny)?;
    assert_eq!(ll, f64::NEG_INFINITY);
    assert_eq!(rows.dim(), (128, 2));
    Ok(())
}

#[test]
fn seeded_large_filter_repeats_on_cache_hits() -> anyhow::Result<()> {
    let subject = Subject::builder("id1")
        .bolus(0.0, 20.0, "dose")
        .observation(0.2, 16.6434, "cp")
        .observation(0.4, 14.3233, "cp")
        .observation(0.6, 9.8468, "cp")
        .observation(0.8, 9.4177, "cp")
        .observation(1.0, 7.5170, "cp")
        .build();

    let sde = equation::SDE::new(
        |x, p, _t, dx, _rateiv, _cov| {
            dx[0] = -x[0] * x[1]; // ke *x[0]
            dx[1] = -x[1] + p[0]; // mean reverting
        },
        |_p, d| {
            d[0] = 1.0;
            d[1] = 0.01;
        },
        |_p, _t, _cov| lag! {},
        |_p, _t, _cov| fa! {},
        |_p, _t, _cov, x| x[1] = 1.0,
        |x, _p, _t, _cov, y| {
            y[0] = x[0];
        },
        10000,
    )
    .with_nstates(2)
    .with_ndrugs(1)
    .with_nout(1);

    let sde = sde
        .with_metadata(
            equation::metadata::new("particle_filter_test")
                .kind(equation::ModelKind::Sde)
                .parameters(["ke0"])
                .states(["central", "ke_latent"])
                .outputs(["cp"])
                .route(
                    equation::Route::bolus("dose")
                        .to_state("central")
                        .inject_input_to_destination(),
                )
                .particles(10000),
        )
        .expect("particle filter metadata should validate");

    let errors =
        ObservationModels::new().add("cp", ObservationModel::Constant { sd: Fixed(0.5) })?;
    let parameters = Parameters::with_model(&sde, [("ke0", 1.)])?;
    let first = log_likelihood_subject(&sde, &subject, &parameters, &errors)?;
    assert!(first.is_finite());
    for _ in 0..10 {
        assert_eq!(
            log_likelihood_subject(&sde, &subject, &parameters, &errors)?,
            first
        );
    }
    Ok(())
}
