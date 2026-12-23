//! Stable application of the same omitted-response restrictions to
//! arbitrary log-score enclosures, including censored trajectories.
use super::{log_price, Conflict, I};
use pharmsol::regions::rounding_supported;

// For each possible common attenuation z, its price is at most
// exp(m) sum z_i w_i with w_i >= exp(upper(log_i - q_i) - m).
// Apply the restriction to these nonnegative coefficients *before*
// undoing the shift. No monotonicity of the cap algorithm is required.
fn upper(logs: impl Iterator<Item = I>, q: &[I], c: &Conflict) -> Option<f64> {
    if q.is_empty() || !rounding_supported() {
        return None;
    }
    let mut w = Vec::with_capacity(q.len());
    let mut m = f64::NEG_INFINITY;
    for (i, ll) in logs.enumerate() {
        let value = I::point(ll.upper()) - I::point(q.get(i)?.lower());
        if !value.is_valid() {
            return None;
        }
        w.push(value.upper());
        m = m.max(value.upper());
    }
    if w.len() != q.len() {
        return None;
    }
    let shift = I::point(m);
    for x in &mut w {
        let delta = I::point(*x) - shift;
        if !delta.is_valid() {
            return None;
        }
        // Very small positive terms must not be rounded to zero. A
        // larger coefficient is safe and stays in the quick exp range.
        let y = I::point(delta.upper().max(-700.)).fast_exp();
        if !y.is_valid() {
            return None;
        }
        *x = y.upper();
    }
    let h = shift + I::point(c.cap(&w)?).ln();
    h.is_valid().then_some(h.upper())
}

/// Never discard a valid upper if the optional coupled check fails.
pub(super) fn tighten(
    existing: Option<f64>,
    logs: impl Iterator<Item = I>,
    q: &[I],
    conflict: Option<&Conflict>,
) -> Option<f64> {
    let coupled = conflict.and_then(|c| upper(logs, q, c));
    existing.into_iter().chain(coupled).reduce(f64::min)
}

/// A coupled point score is only a guide for prioritization and
/// resolution. It does not certify a feasible likelihood or lower.
pub(super) fn guide(
    logs: impl Iterator<Item = I>,
    q: &[I],
    conflict: Option<&Conflict>,
) -> Option<f64> {
    match conflict {
        Some(c) => upper(logs, q, c),
        None => log_price(logs, q).map(I::lower),
    }
}

/// Reusing an old patch can give a wide interval even for one point.
/// Only the lower coefficient estimates guide the search in this case.
pub(super) fn probe(
    logs: impl Iterator<Item = I> + Clone,
    q: &[I],
    conflict: Option<&Conflict>,
) -> Option<(f64, f64)> {
    if let Some(c) = conflict {
        let hi = upper(logs.clone(), q, c)?;
        let rank = upper(logs.map(|r| I::point(r.lower())), q, c)?;
        Some((rank.min(hi), hi))
    } else {
        let p = log_price(logs, q)?;
        Some((p.lower(), p.upper()))
    }
}

#[cfg(all(test, feature = "npbb-diagnostics"))]
mod tests {
    use super::super::super::relax::Conflict as PairConflict;
    use super::super::{coupled, restricted, OdeOptions, RegionalModel};
    use super::*;
    use pharmsol::{
        AssayErrorModel, AssayErrorModels, Censor, Data, ErrorPoly, Subject, SubjectBuilderExt,
    };

    fn pair() -> PairConflict {
        PairConflict::new(&[vec![0., 5.], vec![5., 0.]], &[0.; 2]).unwrap()
    }

    #[test]
    fn coupled_log_prices_survive_common_offsets_and_wide_probes() {
        let c = pair();
        let q = [I::ZERO; 2];
        let gain = (I::ONE + I::point(-5.).exp()).ln();
        for m in [-1000., 0., 1000.] {
            let rows = [I::point(m); 2];
            let h = upper(rows.into_iter(), &q, &c).unwrap();
            let reference = I::point(m) + gain;
            assert!(reference.lower() <= h && h < reference.upper() + 1e-10);
            assert_eq!(guide(rows.into_iter(), &q, Some(&c)), Some(h));
            let previous = m - 1.;
            assert_eq!(
                tighten(Some(previous), rows.into_iter(), &q, Some(&c)),
                Some(previous)
            );
        }
        let rows = [I::new(-1000., 1000.); 2];
        let (rank, h) = probe(rows.into_iter(), &q, Some(&c)).unwrap();
        assert!(rank < -999.9 && h >= 1000.);
        let rows = [I::point(1000.), I::point(-1000.)];
        assert!(upper(rows.into_iter(), &q, &c).unwrap() >= 1000.);
    }

    #[test]
    fn optional_failure_never_erases_an_inherited_cap() {
        let c = pair();
        let q = [I::ZERO; 2];
        for rows in [
            vec![],
            vec![I::ONE],
            vec![I::ZERO; 3],
            vec![I::point(f64::NAN); 2],
        ] {
            assert!(upper(rows.iter().copied(), &q, &c).is_none());
            assert_eq!(tighten(Some(2.), rows.into_iter(), &q, Some(&c)), Some(2.));
        }
        assert_eq!(tighten(None, [I::ZERO; 2].into_iter(), &q, None), None);
    }

    #[test]
    fn ordinary_and_scaled_censored_fallbacks_retain_the_conflict() -> anyhow::Result<()> {
        let data = Data::new(
            ["a", "b"]
                .into_iter()
                .map(|name| {
                    Subject::builder(name)
                        .censored_observation(0., 0., "cp", Censor::BLOQ)
                        .build()
                })
                .collect(),
        );
        let errors = AssayErrorModels::new().add(
            "cp",
            AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )?;
        let c = pair();
        let cfg = OdeOptions {
            tolerance: 0.01,
            max_patches: 8,
            max_boxes: 64,
            ..Default::default()
        };
        for scaled in [false, true] {
            let (params, output, cell) = if scaled {
                ("k,v", "u/v", vec![(0.1, 0.2), (0.5, 2.)])
            } else {
                ("k", "u", vec![(0.1, 0.2)])
            };
            let source=format!("name = flat\nkind = ode\nparams = {params}\nstates = u\noutputs = cp\ndx(u) = -k*u\nout(cp) = {output}\n");
            let model = RegionalModel::new(&source, &data, &errors, Default::default())?;
            assert!(model.ode_bands(&cell)?.unwrap().gaussians().is_none());
            // Both retained likelihoods are 1/2 throughout the box.
            let q = [-2_f64.ln() - 1000.; 2];
            let result = coupled(&model, &cell, &[], &q, 1000.1, cfg, Some(&c))?;
            assert_eq!(result.work.scale_checks > 0, scaled);
            let h = result.maximum.unwrap();
            assert!((1000.006..1000.007).contains(&h), "{scaled}: {h}");
            assert_eq!(result.work.patches, 0);
            if !scaled {
                let patch = model.ode_patch(&cell, &[0.15])?;
                let dual = q.map(I::point);
                let base = restricted(&patch, &cell, &dual, 1000.1, None, None).unwrap();
                let h = restricted(&patch, &cell, &dual, 1000.1, None, Some(&c)).unwrap();
                assert!(base > 1000.69 && (1000.006..1000.007).contains(&h));
            }
        }
        Ok(())
    }
}
