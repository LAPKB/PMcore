use super::*;
use crate::prelude::{
    Coefficient, Data, ErrorPoly, ObservationModel, ObservationModels, Subject, SubjectBuilderExt,
};
use crate::regions::RegionalModel;
use pharmsol::Censor;

#[test]
fn conditional_chord_respects_roundoff_and_tiny_contributions() {
    for h in [
        -745., -743., -712., -700., -128., -1., 0., 1., 350., 699., 708.,
    ] {
        let hi = I::point(h);
        let top = hi.exp();
        assert!(top.is_valid());
        for shift in [0., 1e-14, 1e-10, 0.125, 1., 10., 50.] {
            let t = I::point(h - shift);
            let f = t.exp();
            for goal in [0., f.lower() * 0.5, f.lower().next_down().max(0.)] {
                let b = I::point(top.upper()) - I::point(goal);
                let mut l = restricted_lower(h - 64., top, b);
                assert!(l <= t.upper(), "{l} > {t:?}, goal={goal}, top={top:?}");
                l = l.min(h);
                let beta = slope(I::point(l), hi, top);
                let line = top + beta * (t - hi);
                assert!(
                    line.is_valid() && line.upper() >= f.lower(),
                    "{line:?} excludes {f:?}"
                );
            }
        }
    }
    for x in [
        f64::from_bits(1),
        f64::MIN_POSITIVE.next_down(),
        f64::MIN_POSITIVE,
        1e-200,
        1e-9,
        1f64.next_down(),
        1.,
        1f64.next_up(),
        1e200,
        f64::MAX,
    ] {
        let u = lower_log(x).unwrap();
        assert!(u <= I::point(x).ln().upper(), "{x} -> {u}");
    }
    assert!(lower_log(0.).is_none());
    assert!(lower_log(-1.).is_none());
    assert!(lower_log(f64::INFINITY).is_none());
}

// No integration is needed to evaluate this nonlinear response. The
// separately replayed log includes a measured value and both tails.
const SOURCE: &str = r#"
name = tangent
kind = ode
params = a,b,c
states = amount
outputs = cp
init(amount) = a*b
dx(amount) = 0.0
out(cp) = (amount+c)/(1.0+a)
"#;

fn model() -> anyhow::Result<RegionalModel> {
    let data = Data::new(vec![
        Subject::builder("p")
            .observation(0., 0.25, "cp")
            .censored_observation(0., 0.5, "cp", Censor::BLOQ)
            .build(),
        Subject::builder("q")
            .observation(0., 0.625, "cp")
            .censored_observation(0., 0.375, "cp", Censor::ALOQ)
            .build(),
        Subject::builder("r").observation(0., 0.5, "cp").build(),
    ]);
    let errors = ObservationModels::new().add(
        "cp",
        ObservationModel::AssayAdditive {
            poly: ErrorPoly::new(0.125, 0., 0., 0.),
            lambda: Coefficient::Fixed(0.),
        },
    )?;
    Ok(RegionalModel::new(
        SOURCE,
        &data,
        &errors,
        Default::default(),
    )?)
}

#[test]
fn translated_chart_tangents_cover_opposite_tails_and_hidden_interiors() -> anyhow::Result<()> {
    let m = model()?;
    let domain = [(0.25, 0.875), (0.125, 0.75), (0.0625, 0.5)];
    let center = [0.5, 0.5, 0.25];
    let p = m.ode_patch(&domain, &center)?;
    assert!(p.log_tangents(&[0., 0.]).is_none());
    assert!(p.log_tangents(&[f64::NAN, 0., 0.]).is_none());
    let contacts = [[0.; 3], [0.2, -0.1, 0.03], [-1., 0.4, 1.], [8., -6., 0.]];
    let tangents = contacts
        .iter()
        .map(|d| p.log_contacts(d).unwrap())
        .collect::<Vec<_>>();
    for cell in [
        domain,
        [(0.25, 0.375), (0.25, 0.625), (0.3125, 0.5)],
        [(0.5, 0.625), (0.625, 0.75), (0.25, 0.375)],
    ] {
        let scores = p.scores(&cell)?;
        let v = p.displacement(&cell)?;
        let mut caps = vec![];
        for bias in [-700., -12., 0., 16., 700.] {
            let q = [bias - 0.125, bias, bias + 0.125].map(I::point);
            for f in [0.125, 1., 2., 4., 8., 12.] {
                let goal = f * (-bias).exp();
                let h = tangent_cap(&p, &scores, &q, &v, goal, &[]).unwrap();
                caps.push((q, h));
            }
        }
        let mut d = vec![I::ZERO; 3];
        for code in 0..125 {
            let x: [f64; 3] = std::array::from_fn(|j| {
                let (l, h) = cell[j];
                l + (h - l) * ((code / 5usize.pow(j as u32)) % 5) as f64 / 4.
            });
            let delta = std::array::from_fn::<_, 3, _>(|j| I::point(x[j]) - I::point(center[j]));
            let ell: [I; 3] = m.ode_values(&x)?.0.try_into().unwrap();
            for rows in &tangents {
                for (contact, r) in rows.iter().zip(ell) {
                    let s = &contact.tangent;
                    let t = s.value + super::super::dot_change(s, &delta, &mut d);
                    let n2 = contact.contact_squared;
                    let a = contact.log_peak;
                    let projection = a + I::point(0.5) * n2 - t;
                    let r2 = I::point(2.) * (a - r);
                    assert!(projection.is_valid() && r2.is_valid() && n2.is_valid());
                    assert!(
                        I::point(projection.lower().max(0.)).square().lower() <= (n2 * r2).upper(),
                        "{x:?} projection={projection:?}, norm²={n2:?}, actual²={r2:?}"
                    );
                    assert!(
                        t.is_valid() && t.upper() >= r.lower(),
                        "{t:?} misses {r:?} at {x:?}"
                    );
                }
            }
            for &(q, h) in &caps {
                let price = q
                    .iter()
                    .zip(ell)
                    .fold(I::ZERO, |z, (&s, t)| z + (t - s).exp());
                assert!(
                    price.is_valid() && h >= price.lower(),
                    "{h} misses {price:?} at {x:?}"
                );
            }
        }
    }
    Ok(())
}

// The same nonlinear mean serves both observations. Its two standardized
// errors are -1-r and 1-r, so the exact log score is -log(2*pi)-1-r^2.
// The supporting log planes cancel both the linear and mixed terms at r=0.
#[test]
fn opposing_residuals_cancel_the_same_mixed_quadratic() -> anyhow::Result<()> {
    let source = r#"
name = mixed
kind = ode
params = a,b,c
states = amount
outputs = cp
init(amount) = 8.0+a+b+c+2.0*a*b
dx(amount) = 0.0
out(cp) = amount
"#;
    let data = Data::new(vec![Subject::builder("p")
        .observation(0., 7., "cp")
        .observation(1., 9., "cp")
        .build()]);
    let errors = ObservationModels::new().add(
        "cp",
        ObservationModel::AssayAdditive {
            poly: ErrorPoly::new(1., 0., 0., 0.),
            lambda: Coefficient::Fixed(0.),
        },
    )?;
    let m = RegionalModel::new(source, &data, &errors, Default::default())?;
    let domain = [(-1., 1.); 3];
    let p = m.ode_patch(&domain, &[0.; 3])?;
    let scores = p.scores(&domain)?;
    let v = p.displacement(&domain)?;
    let old = super::super::cap(&scores, &[I::ZERO], &v).unwrap();
    let h = tangent_cap(&p, &scores, &[I::ZERO], &v, 0.1, &[]).unwrap();
    let exact = (-I::ONE).exp() / (I::point(2.) * I::pi());
    assert!(
        h >= exact.lower() && h - exact.upper() < 1e-10,
        "{h}, {exact:?}"
    );
    assert!(old > h + 0.03, "{old} versus {h}");
    Ok(())
}

// The most adverse permitted orientation of the residual is aligned with
// the contact, until the separate lower on the log tangent takes effect.
// Test that entire range against scalar exponentials.
#[test]
fn radial_prices_cover_contacts_chords_clipping_and_underflow() {
    let p = I::point;
    let mut checks = 0usize;
    for peak in [-746., -709., -1., 0., 12., 700.] {
        for t in [1e-6, 0.125, 0.625, 0.999999, 1., 1.125, 3., 12., 36.] {
            for lo in [0.0_f64, 0.0625, 0.875, 1., 1.001, 2.25, 8.] {
                for hi in [lo + 1e-9, lo + 0.125, lo + 1., lo + 6., lo + 28.] {
                    for projection in [hi + 1., hi.midpoint(lo)] {
                        let shift = p(peak) + p(0.5) * p(t).square();
                        let log = |x| p(peak) - p(0.5) * p(x).square();
                        let low = (shift - p(t) * p(projection)).lower();
                        let Some((a, b)) = radial::line(
                            p(peak),
                            p(t).square(),
                            p(log(lo).upper()),
                            log(hi).lower(),
                            low,
                        ) else {
                            continue;
                        };
                        for x in (0..=12)
                            .map(|k| lo + (hi - lo) * (k as f64) / 12.)
                            .chain([t, 1., projection])
                        {
                            if x < lo || x > hi {
                                continue;
                            }
                            let actual = log(x).exp();
                            let tangent = shift - p(t) * p(x.min(projection));
                            let cap = a + b * tangent;
                            assert!(cap.is_valid() && actual.lower()<=cap.upper(),
                                "{peak} {t} [{lo},{hi}] projection {projection}, x={x}, {actual:?} > {cap:?}");
                            checks += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(checks > 38_000, "{checks}");
    assert!(radial::line(I::ZERO, I::ZERO, I::ZERO, -3., -4.).is_none());
    assert!(radial::line(p(f64::MAX), I::ONE, I::ZERO, -3., -4.).is_none());
}

// For two measured values ±0.4, a common prediction x in [-0.25,0.25]
// keeps both residuals in the unit ball. Their opposing price tangents
// cancel exactly at x=0. Separate maxima overstate the true price.
#[test]
fn opposing_patient_prices_meet_the_global_maximum() -> anyhow::Result<()> {
    let source = r#"
name = radial_contact
kind = ode
params = a,b,c
states = amount
outputs = cp
init(amount) = a + b + c
dx(amount) = 0.0
out(cp) = amount
"#;
    let data = Data::new(vec![
        Subject::builder("p").observation(0., -0.4, "cp").build(),
        Subject::builder("q").observation(0., 0.4, "cp").build(),
    ]);
    let errors = ObservationModels::new().add(
        "cp",
        ObservationModel::AssayAdditive {
            poly: ErrorPoly::new(1., 0., 0., 0.),
            lambda: Coefficient::Fixed(0.),
        },
    )?;
    let m = RegionalModel::new(source, &data, &errors, Default::default())?;
    let domain = [(-0.125, 0.125), (-0.0625, 0.0625), (-0.0625, 0.0625)];
    let patch = m.ode_patch(&domain, &[0.; 3])?;
    let exact = 2. * (-0.08f64).exp() / std::f64::consts::TAU.sqrt();
    let scores = patch.scores(&domain)?;
    let v = patch.displacement(&domain)?;
    let independent = scores.iter().map(|z| z.bound.upper().exp()).sum::<f64>();
    assert!(independent > exact + 0.04);
    let joint = tangent_cap(&patch, &scores, &[I::ZERO; 2], &v, 0.5, &[]).unwrap();
    assert!(
        joint >= exact - 1e-15 && joint < exact + 1e-11,
        "{joint} != {exact}"
    );
    Ok(())
}
