//! A fallback when a product of two exponentials is not representable
//! or one factor overflows before the other factor can compensate.
use super::{exp_upper, GaussianBand, Group, Rectangle, I};

impl Group {
    /// Called only after narrow has checked the shapes and masks.
    /// Use a direct upper in log units on the full rectangle, before
    /// intersecting with any cap inherited for a subset of the rectangle.
    #[cold]
    pub(super) fn log_rect(&self, rows: &[GaussianBand], q: &[I], x: I, y: I) -> Option<Rectangle> {
        let mut scores = Vec::with_capacity(rows.len());
        for ((r, reference), mask) in rows.iter().zip(q).zip(&self.mask) {
            let mut hi = (r.normalization.upper() - reference.lower()).next_up();
            if !hi.is_finite() {
                return None;
            }
            for (&(obs, p), &second) in r.readings.iter().zip(mask) {
                let z = obs - p * if second { y } else { x };
                if !z.is_valid() {
                    return None;
                }
                // Only the nearest residual is needed. A downward step
                // from +infinity is MAX, still a lower bound on an
                // overflowing nonnegative loss. Do not square the far end.
                let d = z.lower().max(-z.upper());
                if d > 0. {
                    let half = (d * 0.5).next_down().max(0.);
                    let loss = (half * d).next_down().max(0.);
                    hi = (hi - loss).next_up();
                }
            }
            if !hi.is_finite() {
                return None;
            }
            scores.push(hi);
        }
        let shift = scores.iter().copied().reduce(f64::max)?;
        let mut total = 0.;
        for score in scores {
            // score <= shift. When subtraction overflows to -infinity,
            // the next upward float is still a valid upper on the delta.
            let delta = (score - shift).next_up().min(0.);
            total = (total + exp_upper(delta)?).next_up();
        }
        // The largest summand is one. No subnormal log argument remains.
        let cap = (shift + I::point(total).ln().upper()).next_up();
        cap.is_finite().then_some(Rectangle {
            stale: false,
            x,
            y,
            cap,
            trial: f64::NEG_INFINITY,
            split: (x.upper() - x.lower()) * y.upper() >= (y.upper() - y.lower()) * x.upper(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Frontier, Scales, Window};
    use super::*;

    fn model(n: usize) -> (Group, Vec<GaussianBand>) {
        let group = Group {
            axis: 1,
            mask: vec![vec![false, true]; n],
            gain: None,
        };
        let rows = (0..n)
            .map(|_| GaussianBand {
                normalization: I::ZERO,
                readings: vec![(I::ONE, I::ONE), (I::point(41.), I::ONE)],
            })
            .collect();
        (group, rows)
    }

    #[test]
    fn combine_both_groups_before_exponentiating() {
        let (g, rows) = model(1);
        // At s=v=1 the factors are exp(-q) and exp(-800).
        for q in [-1_600., -800., 0., 800.] {
            let truth = -800. - q;
            let (upper, count) = g
                .narrow(
                    (&rows, &[I::point(q)]),
                    Scales::Relative(I::ONE, I::ONE),
                    truth - 1.,
                    1,
                    &mut Frontier::from(None, I::ONE),
                    |_, _, _, _| panic!("a partial vector of caps must never reach this callback"),
                )
                .unwrap();
            assert_eq!(count, 1);
            assert!(
                (truth..=truth + 1e-10).contains(&upper),
                "q={q} upper={upper}"
            );
        }
    }

    #[test]
    fn common_shift_preserves_ties_and_extreme_patient_imbalance() {
        let (g, rows) = model(2);
        for (reference, expected) in [
            ([-800., -800.], I::point(2.).ln()),
            ([-800., 800.], (I::ONE + I::point(-1_600.).exp()).ln()),
            ([1e308, -1e308], I::point(1e308) - I::point(800.)),
        ] {
            let (upper, _) = g
                .adaptive(&rows, &reference.map(I::point), I::ONE, I::ONE, 0., 1)
                .unwrap();
            assert!(upper.is_finite() && upper >= expected.lower());
            assert!(upper <= expected.upper() + 1e-10 * upper.abs().max(1.));
        }
    }

    #[test]
    fn a_repriced_point_needs_one_valid_label_despite_a_lower_overlapping_cap() {
        let (g, rows) = model(1);
        let q = [I::point(-800.)];
        // For v=1 the exact log-price is -(s-1)^2/2. Every distant
        // window admits an upper of -1/8, but the center price is zero.
        // Compressing the tails spans the center without owning it.
        let leaf = |s, cap| Rectangle {
            stale: false,
            x: I::point(s),
            y: I::ONE,
            cap,
            trial: f64::NEG_INFINITY,
            split: false,
        };
        let mut live = std::collections::BinaryHeap::from([leaf(1., 0.5)]);
        for j in 0..128 {
            let d = 0.875 - j as f64 / 512.;
            live.push(leaf(1. - d, -0.125));
            live.push(leaf(1. + d, -0.125));
        }
        let mut frontier = Frontier::from(None, I::ONE);
        frontier.save(&live, -1.);
        assert!(frontier
            .windows
            .as_ref()
            .unwrap()
            .iter()
            .any(|w| { w.x.contains(1.) && w.y.contains(1.) && w.cap < 0. }));
        let (upper, count) = g
            .narrow(
                (&rows, &q),
                Scales::Relative(I::ONE, I::ONE),
                -1.,
                1,
                &mut frontier,
                |_, _, _, _| None,
            )
            .unwrap();
        assert_eq!(count, 1);
        assert!((0.0..=1e-10).contains(&upper));
    }

    #[test]
    fn a_failed_refresh_preserves_the_prior_cap() {
        let (g, mut rows) = model(1);
        rows[0].readings[1].1 = I::point(f64::MAX);
        let scale = I::point(2.);
        let q = [I::point(-800.)];
        // Without an inherited cap this remains unresolved.
        assert!(g.adaptive(&rows, &q, scale, I::ONE, -10., 1).is_none());
        let mut frontier = Frontier::from(Some(scale), scale);
        frontier.windows = Some(
            vec![Window {
                x: scale,
                y: scale,
                cap: 0.,
            }]
            .into(),
        );
        let result = g.narrow(
            (&rows, &q),
            Scales::Relative(scale, I::ONE),
            -10.,
            1,
            &mut frontier,
            |_, _, _, _| None,
        );
        assert_eq!(result, Some((0., 1)));
        assert_eq!(frontier.windows.unwrap()[0].cap, 0.);
    }
}
