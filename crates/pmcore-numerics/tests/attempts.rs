//! Count Taylor remainder requests separately from the solver's work counter.
use pmcore_numerics::{
    taylor::{Field, Inputs, Integration, Segment},
    Affine,
};
use std::cell::Cell;

#[derive(Default)]
struct ConstantRate {
    probes: Cell<usize>,
}

impl Field for ConstantRate {
    fn evaluate(&self, _: &[Affine], _: &Inputs<'_>) -> Option<Vec<Affine>> {
        Some(vec![Affine::value(2.)])
    }

    fn flow(&self, x: &[Affine], _: &Inputs<'_>, degree: usize) -> Option<Vec<Vec<Affine>>> {
        if degree == Integration::default().order + 1 {
            let previous = self.probes.get();
            self.probes.set(previous + 1);
            // Reject only the first slab, forcing a retry on two half steps.
            if previous == 0 {
                return None;
            }
        }
        let mut terms = vec![Affine::zero(); degree + 1];
        terms[0] = x[0].clone();
        terms[1] = Affine::value(2.);
        Some(vec![terms])
    }
}

#[test]
fn the_shared_budget_charges_rejections_and_stops_before_an_extra_probe() {
    for remaining in [2, 3] {
        let rhs = ConstantRate::default();
        let mut attempts = 7;
        let segment = Segment {
            rhs: &rhs,
            params: &[],
            rates: &[],
            covariates: &[],
            config: Integration {
                max_attempts: attempts + remaining,
                ..Integration::default()
            },
        };
        let mut x = vec![Affine::value(1.)];
        let result = segment.advance(&mut x, &Affine::zero(), &Affine::value(1.), &mut attempts);
        assert_eq!(rhs.probes.get(), remaining);
        assert_eq!(attempts, 7 + rhs.probes.get());
        if remaining == 2 {
            assert!(result.unwrap_err().contains("integration budget exhausted"));
            assert!(x[0].range().contains(2.));
            assert!(!x[0].range().contains(3.));
        } else {
            result.unwrap();
            assert!(x[0].range().contains(3.));
        }
    }
}
