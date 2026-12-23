//! Pull back two response coordinates while retaining the original
//! amplitude and rate restrictions. All restrictions are inferred from
//! the compiled model. No design, number of patients or site is hardcoded.
use super::*;
use elementary::{exp, ln};

// log A, log B, additional relative late response T = C/B-1,
// then up to three ordered scalar rates and an explicit backup share.
// Indices 7..=12 store the fractions, scale and three rate differences.
pub(super) type State = [I; 13];

#[derive(Clone, Copy)]
pub(super) struct Chart {
    pub root: State,
    pub third: usize,
    pub step: [I; 2],
    pub alpha: I, // c0/(c0+c1)
    pub beta: I,  // c2/sum(c)
    pub scale: I, // sum(c)
    pub det_lo: f64,
}

pub(super) struct Domain {
    pub state: State,
    pub third: usize,
    pub at: [Arc<Curve>; 3],
    pub a: I,
    pub b: I,
    pub w: I,
    pub z: I,
    pub h: I,
    pub f: I,
    pub det: I,
    pub share: I,
    pub p_early: I,
    pub q: I,
    pub t: I,
    pub alpha: I,
    pub beta: I,
    pub scale: I,
}

fn positive(u: I) -> Option<I> {
    (u.is_valid() && u.lower() > 0.).then_some(u)
}

fn odds(x: I) -> I {
    x / (I::ONE - x)
}

fn fraction(x: I) -> Option<I> {
    let [a, b] = ends(valid(x)?).map(p);
    valid(I::new(
        (a / (I::ONE + a)).lower(),
        (b / (I::ONE + b)).upper(),
    ))
}
// Enclose a/(a+b) by monotonicity for known nonnegative a,b
// with positive total. Intersect harmless outward tails at zero.
fn share_of(a: I, b: I) -> Option<I> {
    let [al, ah] = ends(valid(a)?).map(p);
    let [bl, bh] = ends(valid(b)?).map(p);
    valid(I::new(
        if al.lower() <= 0. {
            0.
        } else {
            valid(al / (al + bh))?.lower()
        },
        if bl.lower() <= 0. {
            1.
        } else {
            valid(ah / (ah + bl))?.upper()
        },
    ))
}

/// p x + (1-p) y = 0. Enforce each one-sided bound on p
/// even if the full interval for x-y includes zero.
fn restrict(share: &mut I, first: I, second: I) -> Option<bool> {
    for (a, b) in [(first, second), (-first, -second)] {
        let (x, y) = (p(valid(a)?.lower()), p(valid(b)?.lower()));
        if x.lower() > 0. && y.lower() > 0. {
            return Some(false);
        }
        if x.lower() > 0. || y.lower() > 0. {
            let u = valid(y / (y - x))?;
            if !clip(
                share,
                if x.lower() > 0. {
                    I::new(0., u.upper().min(1.))
                } else {
                    I::new(0_f64.max(u.lower()), 1.)
                },
            )? {
                return Some(false);
            }
        }
    }
    Some(true)
}
#[derive(Clone, Copy)]
struct Layout {
    domain: [I; 3],
    scale: I,
    alpha: I,
    beta: I,
    step: [I; 2],
    span: I,
    reverse: bool,
    excess: f64,
}
impl Layout {
    // One compiled expression may expose k and another -k as the
    // common scalar. Try both orientations. Prefer the grouping whose
    // independent shares add the least excess marginal width at corners.
    fn new(vertices: &[Vec<(I, I)>], reverse: bool) -> Option<Self> {
        let signed = |k: I| if reverse { -k } else { k };
        let rate = |i: usize| vertices.iter().map(|v| signed(v[i].1)).reduce(I::hull);
        let mut order = (0..vertices.first()?.len()).collect::<Vec<_>>();
        order.sort_by(|&i, &j| {
            rate(i)
                .unwrap()
                .midpoint()
                .total_cmp(&rate(j).unwrap().midpoint())
        });
        let two = order.len() == 2;
        if two {
            order.insert(0, order[0]);
        }
        let domain = [rate(order[0])?, rate(order[1])?, rate(order[2])?];
        let mut corners = Vec::new();
        for row in vertices {
            let [(a, s), (mut b, m), (c, f)] = [row[order[0]], row[order[1]], row[order[2]]];
            let [s, m, f] = [s, m, f].map(signed);
            if two {
                b = I::ZERO;
            }
            if a.lower() <= 0. || b.lower() < 0. || c.lower() <= 0. {
                return None;
            }
            let scale = positive(a + b + c)?;
            // Each coordinate is multi-affine on the same transformed
            // box. Positive denominator ratios are convex combinations
            // of their corner ratios with reweighted barycentric masses.
            corners.push([
                if two { I::ZERO } else { m - s },
                f - m,
                f - s,
                if two { I::ONE } else { a / (a + b) },
                c / scale,
                scale,
                a / scale,
                b / scale,
            ]);
        }
        let span = |j: usize| valid(corners.iter().map(|c| c[j]).reduce(I::hull)?);
        let step = [span(0)?, span(1)?];
        let alpha = both(span(3)?, unit())?;
        let beta = both(span(4)?, unit())?;
        if step[1].lower().min(span(2)?.lower()) <= 0. || alpha.lower() <= 0. || beta.upper() >= 1.
        {
            return None;
        }
        let excess = width((I::ONE - beta) * alpha) - width(span(6)?)
            + width((I::ONE - beta) * (I::ONE - alpha))
            - width(span(7)?);
        Some(Layout {
            domain,
            scale: span(5)?,
            alpha,
            beta,
            step,
            span: span(2)?,
            reverse,
            excess,
        })
    }
}
impl Chart {
    pub fn new(r: &Responses, limits: &[(f64, f64)]) -> Option<(Self, Tables)> {
        if !(2..=3).contains(&r.component_count()) {
            return None;
        }
        let data = r.component_vertices(limits)?;
        let mut options = [false, true]
            .into_iter()
            .filter_map(|reverse| Layout::new(&data, reverse))
            .collect::<Vec<_>>();
        if options.len() == 2 && options[1].excess + 1e-12 < options[0].excess {
            options.swap(0, 1);
        }
        options
            .into_iter()
            .find_map(|layout| Self::build(r, layout))
    }
    fn build(r: &Responses, layout: Layout) -> Option<(Self, Tables)> {
        let Layout {
            domain,
            scale,
            alpha,
            beta,
            step,
            span,
            reverse,
            ..
        } = layout;
        let sep = step[1].lower().min(span.lower());
        let hull = domain[0].hull(domain[1]).hull(domain[2]);
        let mut table = Tables::build(r, hull, reverse)?;
        // A slow component may keep the response positive even when a
        // single fast exponential has no positive binary64 lower bound.
        table.raw_range = (0..r.designs())
            .map(|i| {
                let at = |k: I| Some(r.basis(i, if reverse { -k } else { k })?.value);
                let earlier = alpha * at(domain[0])? + (I::ONE - alpha) * at(domain[1])?;
                valid(scale * ((I::ONE - beta) * earlier + beta * at(domain[2])?))
            })
            .collect::<Option<_>>()?;
        // Integrate -(log L/E)' >= eta between either grouped rate
        // and the last rate. This common lower bound also holds after
        // averaging the two values of E/L with the unknown share p.
        let det_lo = valid(I::ONE - (-p(table.eta) * p(sep)).exp())?.lower();
        if det_lo <= 0. {
            return None;
        }
        let mut cache = Cache::new();
        let s = table.curve(domain[0], false, &mut cache)?;
        let m = table.curve(domain[1], false, &mut cache)?;
        let f = table.curve(domain[2], true, &mut cache)?;
        let early = scale * mix(beta, f.e.val, mix(alpha, s.e.val, m.e.val));
        let late = scale * mix(beta, f.l.val, mix(alpha, s.l.val, m.l.val));
        // Extra shape coordinate. Choose the most variable late
        // profile across the first two rates. Only the cost of the proof
        // depends on this heuristic. If C=B, the coordinate is zero.
        let third = (0..table.late.len())
            .filter(|&j| table.late[j])
            .max_by(|&i, &j| {
                let spread = |k: usize| width(s.relative[k].hull(m.relative[k]));
                spread(i).total_cmp(&spread(j))
            })?;
        let root = [
            valid(early.ln())?,
            valid(late.ln())?,
            valid(
                s.relative[third]
                    .hull(m.relative[third])
                    .hull(f.relative[third])
                    - I::ONE,
            )?,
            domain[0],
            domain[1],
            domain[2],
            unit(),
            alpha,
            beta,
            scale,
            step[0],
            step[1],
            span,
        ];
        Some((
            Self {
                root,
                third,
                step,
                alpha,
                beta,
                scale,
                det_lo,
            },
            table,
        ))
    }

    /// None means an unresolved numerical operation, Some(None) proves
    /// the preimage is empty. This distinction must survive every caller.
    pub fn contract(&self, x: State, tables: &Tables, cache: &mut Cache) -> Option<Option<Domain>> {
        let mut local = *self;
        local.alpha = x[7];
        local.beta = x[8];
        local.scale = x[9];
        local.step = [x[10], x[11]];
        local.restrict_box(x, tables, cache)
    }

    fn restrict_box(
        &self,
        mut x: State,
        tables: &Tables,
        cache: &mut Cache,
    ) -> Option<Option<Domain>> {
        macro_rules! keep {
            ($a:expr,$b:expr) => {
                if !clip(&mut $a, $b)? {
                    return Some(None);
                }
            };
        }
        let [ref mut loga, ref mut logb, ref mut shape, ref mut slow, ref mut mid, ref mut fast, initial_share, _, _, _, _, _, span] =
            x;
        keep!(*fast, *slow + span);
        keep!(*slow, *fast - span);
        keep!(*mid, *slow + self.step[0]);
        keep!(*fast, *mid + self.step[1]);
        keep!(*mid, *fast - self.step[1]);
        keep!(*slow, *mid - self.step[0]);
        let u = tables.curve(*slow, false, cache)?;
        let v = tables.curve(*mid, false, cache)?;
        let y = tables.curve(*fast, true, cache)?;
        // Pull the two physical responses back into the anchor box.
        // This is critical after a first-order condition fixes a face.
        // A,B are actual mixtures with the *same* S, alpha and beta.
        let physical =
            |a: I, b: I, c: I| positive(self.scale * mix(self.beta, c, mix(self.alpha, a, b)));
        keep!(*loga, ln(physical(u.e.val, v.e.val, y.e.val)?));
        keep!(*logb, ln(physical(u.l.val, v.l.val, y.l.val)?));
        let f = y.h.val;
        let mut share = initial_share;
        keep!(
            share,
            I::ONE / (I::ONE + ((I::ONE - self.alpha) / self.alpha) * (v.l.val / u.l.val))
        );
        let omega = valid(odds(self.beta))?;
        let mut ratio = positive(exp(*logb - *loga))?;
        let mut h = positive(mix(share, u.h.val, v.h.val))?;
        let [a0, a1, a2] = [&u, &v, &y].map(|r| r.residual[self.third].val);
        for _ in 0..2 {
            keep!(h, positive(mix(share, u.h.val, v.h.val))?);
            let d = positive(mix(share, I::ONE / u.l.val, I::ONE / v.l.val))?;
            let j = positive(omega * y.e.val * d)?;
            // L/E=(1+FJ)/(H+J), decreasing in J because 1-HF>0.
            let lo = (I::ONE + p(f.lower()) * p(j.upper())) / (p(h.upper()) + p(j.upper()));
            let hi = (I::ONE + p(f.upper()) * p(j.lower())) / (p(h.lower()) + p(j.lower()));
            keep!(ratio, I::new(valid(lo)?.lower(), valid(hi)?.upper()));
            let diff = ln(ratio);
            keep!(*logb, *loga + diff);
            keep!(*loga, *logb - diff);
            keep!(ratio, exp(*logb - *loga));
            // H = 1/r + J(F/r-1), r=B/A. Use both constraints.
            keep!(h, I::ONE / ratio + j * (f / ratio - I::ONE));
            keep!(h, I::new(0., valid(I::ONE / ratio)?.upper()));
            // Eliminate both anchored weights. For j=0,1 set
            // Pj=(1-FR)(aj-T)+(R-hj)(a2-FT), R=A/B.
            // The common share satisfies p P0 + (1-p) P1 = 0.
            let r = I::ONE / ratio;
            let mut num = I::ONE - f * r;
            keep!(num, unit());
            let mut k = [I::ZERO; 2];
            let mut delta = k;
            let mut ell = k;
            for (i, (a, hj)) in [(a0, u.h.val), (a1, v.h.val)].into_iter().enumerate() {
                let mut di = I::ONE - f * hj;
                keep!(di, I::new(self.det_lo, 1.));
                ell[i] = valid((a2 - f * a) / di)?;
                k[i] = valid(a + (r - hj) * ell[i])?;
                delta[i] = di;
            }
            keep!(*shape, k[0].hull(k[1]));
            let j = |a: I, hj: I, i: usize| {
                let t = *shape;
                let lhs = num * (a - t) + (r - hj) * (a2 - f * t);
                let rhs = a - hj * a2 + r * (a2 - f * a) - t * delta[i];
                both(both(lhs, rhs)?, delta[i] * (k[i] - t))
            };
            let d0 = j(a0, u.h.val, 0)?;
            let d1 = j(a1, v.h.val, 1)?;
            if !restrict(&mut share, d0, d1)? {
                return Some(None);
            }
            let mut den = valid(d1 - d0)?;
            keep!(
                den,
                num * (a1 - a0) - (v.h.val - u.h.val) * (a2 - f * *shape)
            );
            let mut t = unit();
            keep!(t, I::ONE / (I::ONE + y.l.val * d * omega));
            keep!(
                *shape,
                mix(t, mix(share, a0, a1), y.relative[self.third] - I::ONE)
            );
            let x2 = omega * y.e.val * (a2 - f * *shape);
            if !restrict(
                &mut share,
                a0 - *shape + x2 / u.l.val,
                a1 - *shape + x2 / v.l.val,
            )? {
                return Some(None);
            }
            let geom = a0 - a1 - (u.h.val - v.h.val) * ell[1];
            keep!(den, -t * delta[1] * geom);
            let lo = u.h.val + omega * (y.e.val - r * y.l.val) / u.l.val - r;
            let hi = v.h.val + omega * (y.e.val - r * y.l.val) / v.l.val - r;
            if !restrict(&mut share, lo, hi)? {
                return Some(None);
            }
            if !den.contains(0.) {
                keep!(share, d1 / den);
                keep!(share, d0 / den + I::ONE);
            }
            // Solve the necessary linear inequality on the share
            // using H <= A/B and both component lower endpoints.
            if v.h.val.lower() > u.h.val.lower() {
                let vm = p(v.h.val.lower());
                let bound = valid((vm - p(h.upper())) / (vm - p(u.h.val.lower())))?;
                if bound.lower() > 1. {
                    return Some(None);
                }
                keep!(share, I::new(bound.lower().max(0.), 1.));
            }
            if v.h.val.upper() > u.h.val.upper() {
                let vm = p(v.h.val.upper());
                let bound = valid((vm - p(h.lower())) / (vm - p(u.h.val.upper())))?;
                if bound.upper() < 0. {
                    return Some(None);
                }
                keep!(share, I::new(0., bound.upper().min(1.)));
            }
        }
        let a = positive(exp(*loga))?;
        let b = positive(exp(*logb))?;
        keep!(h, positive(mix(share, u.h.val, v.h.val))?);
        let d = positive(mix(share, I::ONE / u.l.val, I::ONE / v.l.val))?;
        let mut det = I::ONE - h * f;
        keep!(det, I::new(self.det_lo, 1.));
        let mut q = unit(); // z/A
        let mut t = unit(); // w/B
        keep!(q, (I::ONE - ratio * h) / det);
        keep!(t, (I::ONE - f / ratio) / det);
        keep!(q, fraction(y.e.val * d * omega / h)?);
        keep!(t, I::ONE / (I::ONE + y.l.val * d * omega));
        keep!(t, I::ONE - q * f / ratio);
        keep!(q, I::ONE - t * ratio * h);
        keep!(*shape, t * mix(share, a0, a1) + q * a2 / ratio);
        let mut z = a * q;
        let mut w = b * t;
        keep!(z, y.e.val * self.beta * self.scale);
        keep!(w, (I::ONE - self.beta) * self.scale / d);
        let mut scale = self.scale;
        keep!(scale, w * d + z / y.e.val);
        let mut alpha = self.alpha;
        let mut beta = self.beta;
        keep!(alpha, (share / u.l.val) / d);
        keep!(beta, (z / y.e.val) / scale);
        // Keep the simplex relations through normalization. Given
        // positive anchor weights, these recover the physical fractions.
        let first = share / u.l.val;
        let second = (I::ONE - share) / v.l.val;
        keep!(alpha, share_of(first, second)?);
        keep!(beta, share_of(z / y.e.val, w * d)?);
        keep!(beta, share_of(q / y.e.val, t * ratio * d)?);
        let earlier = mix(alpha, u.e.val, v.e.val);
        let later = mix(alpha, u.l.val, v.l.val);
        keep!(scale, a / mix(beta, y.e.val, earlier));
        keep!(scale, b / mix(beta, y.l.val, later));
        // A/B=R implies R*late-early = odds(beta)*(E2-R*L2).
        let group_lhs = later / ratio - earlier;
        let gap = y.e.val - y.l.val / ratio;
        if gap.lower() > 0. && valid(group_lhs)?.lower() > 0. {
            keep!(beta, share_of(group_lhs, gap)?);
        }
        let mut p_early = unit();
        keep!(p_early, (share * u.h.val) / h);
        keep!(p_early, I::ONE - (I::ONE - share) * v.h.val / h);
        x[6] = share;
        x[7] = alpha;
        x[8] = beta;
        x[9] = scale;
        let k0 = x[3];
        let k1 = x[4];
        let k2 = x[5];
        keep!(x[10], k1 - k0);
        keep!(x[11], k2 - k1);
        keep!(x[12], k2 - k0);
        Some(Some(Domain {
            state: x,
            third: self.third,
            at: [u, v, y],
            a,
            b,
            w,
            z,
            h,
            f,
            det,
            share,
            p_early,
            q,
            t,
            alpha,
            beta,
            scale,
        }))
    }
}
