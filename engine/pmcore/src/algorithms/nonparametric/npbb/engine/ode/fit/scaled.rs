//! Optional numerical chart for a damped observation-metric solve.
//! The population, observation model and accepted trials remain physical.
use super::Span;
use pharmsol::regions::OdeMetric;

pub(super) struct Chart {
    pub span: Span,
    log: Vec<bool>,
}

impl Chart {
    pub fn new(physical: &Span) -> Self {
        let log = physical
            .bounds
            .iter()
            .map(|&(l, h)| l > 0. && h / l > 4.)
            .collect::<Vec<_>>();
        let bounds = physical
            .bounds
            .iter()
            .zip(&log)
            .map(|(&(l, h), &w)| if w { (l.ln(), h.ln()) } else { (l, h) })
            .collect::<Vec<_>>();
        let widths = bounds.iter().map(|&(l, h)| h - l).collect();
        Self {
            span: Span {
                bounds,
                widths,
                breaks: vec![],
            },
            log,
        }
    }

    pub fn forward(&self, x: &[f64]) -> Vec<f64> {
        x.iter()
            .zip(&self.log)
            .map(|(&s, &w)| if w { s.ln() } else { s })
            .collect()
    }

    // Work directly with packed metric entries. This is the pullback of a
    // first-order observation metric, not a change of the exact Hessian.
    pub fn transform(&self, x: &[f64], trial: &mut OdeMetric) {
        let jac = |k: usize| if self.log[k] { x[k] } else { 1.0 };
        let mut h = 0;
        for i in 0..x.len() {
            let l = jac(i);
            trial.gradient[i] *= l;
            for j in i..x.len() {
                trial.metric[h] *= l * jac(j);
                h += 1;
            }
        }
    }

    pub fn moved(&self, physical: &Span, x: &[f64], z: &[f64], step: &[f64]) -> Vec<f64> {
        let mut y = self.span.moved(z, step, 1.);
        for (j, a) in y.iter_mut().enumerate() {
            if self.log[j] {
                let (l, h) = physical.bounds[j];
                *a = if *a == z[j] {
                    x[j]
                } else if *a <= self.span.bounds[j].0 {
                    l
                } else if *a >= self.span.bounds[j].1 {
                    h
                } else {
                    a.exp().clamp(l, h)
                };
            }
        }
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn metric_cross_terms_boundary_and_fixed_axes() {
        let p = Span {
            bounds: vec![(0.001, 100.), (-1., 1.), (0.5, 50.)],
            widths: vec![99.999, 2., 49.5],
            breaks: vec![],
        };
        let c = Chart::new(&p);
        let x = [4., 0.25, 2.];
        let mut v = OdeMetric {
            log: -2.,
            gradient: vec![1.; 3],
            metric: vec![1.; 6],
            attempts: 1,
        };
        c.transform(&x, &mut v);
        assert_eq!(v.gradient, [4., 1., 2.]);
        assert_eq!(v.metric, [16., 4., 8., 1., 2., 4.]);
        let z = c.forward(&x);
        assert_eq!(c.moved(&p, &x, &z, &[1., 0., -1.]), [100., 0.25, 0.5]);
        assert_eq!(c.moved(&p, &x, &z, &[0.; 3]), x);
    }
}
