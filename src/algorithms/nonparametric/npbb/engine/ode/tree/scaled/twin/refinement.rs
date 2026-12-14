//! Combine only full enclosures of the *same* normalized readout.
//! No coefficient of a Taylor expansion can be transplanted from one
//! graph to another without first proving equality on its extension.
use super::{clip, Cell, Coordinates, Group, I};
use pharmsol::regions::{AffineReadout, GaussianBand, OdeCircuit, RegionalModel};

pub(super) fn companion(
    model: &RegionalModel,
    g: &Group,
    coords: &Coordinates<'_>,
    censored: bool,
) -> Option<OdeCircuit> {
    // Log-CDF rows have a second source of overestimation from the
    // envelope itself. Its width depends on the raw time enclosure.
    let mut c = if censored {
        model.ode_circuit_panels(4).ok().flatten()
    } else {
        None
    }
    .or_else(|| model.ode_circuit_panels(1).ok().flatten())?;
    if c.reciprocal_group(g.axis)? != g.mask {
        return None;
    }
    if let Some(j) = coords.gain {
        let (mask, other) = c.separate_transfer(j)?;
        if mask != g.mask {
            return None;
        }
        c = other;
    }
    if let Some(j) = coords.blend {
        c = c.mixed_rate(j, coords.gain?)?;
    }
    if let Some((a, b)) = coords.difference {
        c = c.contrast(a, b)?;
    }
    Some(c)
}

/// All readouts use the same shape displacement. The intercept of
/// each affine enclosure includes its complete directed error.
pub(super) fn tighten(rows: &mut [GaussianBand], forms: &[Vec<AffineReadout>], u: &Cell) {
    let delta = u
        .iter()
        .map(|&(l, h)| I::new(l, h) - I::point(l.midpoint(h)))
        .collect::<Vec<_>>();
    for (row, line) in rows.iter_mut().zip(forms) {
        for ((_, x), f) in row.readings.iter_mut().zip(line) {
            if f.direction.len() != delta.len() {
                continue;
            }
            let enclosure = f
                .direction
                .iter()
                .zip(&delta)
                .fold(f.offset, |a, (&b, &v)| a + b * v);
            if let Some(v) = clip(*x, enclosure) {
                *x = v;
            }
        }
    }
}

/// A better time discretization can be worse in broad parameter
/// boxes. Keep the direct interval intersection and select a whole
/// affine form per reading, with either intercept already certified.
pub(super) fn refine(
    c: &OdeCircuit,
    u: &Cell,
    h: Option<I>,
    rows: &mut [GaussianBand],
    forms: &mut [Vec<AffineReadout>],
    mask: &[Vec<bool>],
    scales: [I; 2],
) -> Option<()> {
    let (b, t) = if let Some(h) = h {
        c.mixed_trace(u, h)
    } else {
        c.trace(u)
    }
    .ok()?;
    // A refined time grid can shrink the log-CDF argument range.
    // Keep virtual observations and normalization from ONE construction.
    let mut extra = b.gaussians().or_else(|| b.quadratic_upper(scales, mask))?;
    let new = t.affine().ok()?;
    if extra.len() != rows.len() || extra.len() != new.len() || new.len() != forms.len() {
        return None;
    }
    tighten(&mut extra, &new, u);
    let censored = !c.all_measured();
    for (((a, b), l), m) in rows.iter_mut().zip(extra).zip(forms).zip(new) {
        if a.readings.len() != b.readings.len() || l.len() != m.len() || l.len() != a.readings.len()
        {
            return None;
        }
        if censored {
            let width = |row: &GaussianBand| {
                row.readings
                    .iter()
                    .map(|(_, x)| x.upper() - x.lower())
                    .sum::<f64>()
            };
            if width(&b) < width(a) {
                a.normalization = b.normalization;
                for ((y, _), &(z, _)) in a.readings.iter_mut().zip(&b.readings) {
                    *y = z;
                }
            }
        }
        for ((((_, x), (_, y)), old), next) in a.readings.iter_mut().zip(b.readings).zip(l).zip(m) {
            if let Some(v) = clip(*x, y) {
                *x = v;
            }
            let width = |f: &AffineReadout| f.offset.upper() - f.offset.lower();
            if width(&next) < width(old) {
                *old = next;
            }
        }
    }
    Some(())
}
