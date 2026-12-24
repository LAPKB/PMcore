//! Point-only backend for deterministic native equations. A finite difference
//! model proposes moves. Its coefficients never enter a likelihood or proof.
use super::*;
use pharmsol::{Censor, Data, Equation, Predictions};
use pmcore::algorithms::StopReason;
use pmcore::observation::ObservationModels;
use rayon::prelude::*;

struct Native<'a, E> {
    eq: &'a E,
    data: &'a Data,
    errors: &'a ObservationModels,
    limited: bool,
}
pub(crate) struct Numerical {
    core: Core<()>,
    pop: Population,
    initial: Option<Population>,
    stop: Option<StopReason>,
}
impl Numerical {
    pub(crate) fn new(t: &Theta, cfg: OdeFitOptions) -> Result<Self> {
        let bounds = t.parameters().finite_ranges();
        ensure!(
            !bounds.is_empty() && bounds.iter().all(|&(a, b)| a < b && (b - a).is_finite()),
            "invalid numerical parameter domain"
        );
        pmcore::experimental::support::validate_grid(t, &bounds)?;
        Ok(Self {
            core: Core::new((), Span::new(bounds, Vec::new()), cfg, true),
            pop: Population::empty(t.clone()),
            initial: None,
            stop: None,
        })
    }
    pub(crate) fn current(&self) -> CurrentFit<'_> {
        (&self.pop).into()
    }
    pub(crate) fn work(&self) -> &OdeFitWork {
        &self.core.work
    }
    pub(crate) fn stop(&self) -> Option<StopReason> {
        self.stop
    }
    pub(crate) fn advance<E: Equation>(
        mut self,
        eq: &E,
        data: &Data,
        errors: &ObservationModels,
        prior: &Theta,
        supplied: Option<&Weights>,
        pass: usize,
    ) -> Result<Self> {
        ensure!(self.stop.is_none(), "numerical search has stopped");
        let mut s = self.core.bind(Native {
            eq,
            data,
            errors,
            limited: false,
        });
        if pass == 0 {
            let mass = supplied
                .map(|w| cycle::prepare_mass(w, prior.nspp()))
                .transpose()?;
            let (sites, given) = cycle::initial_sites(&self.pop, mass.as_ref(), |x, optional| {
                Ok(s.column(x, true, !optional)?.cloned())
            })?;
            s.work.skipped_initial_offers = prior.nspp() - sites.len();
            self.pop = s.correct(given.as_ref().unwrap_or(&self.pop), sites)?;
            self.initial = given;
            s.trace_move("grid", &self.pop);
            s.work.warm_start = supplied.is_some() && s.span.widths.len() >= 4;
            if !s.work.warm_start {
                s.numerical_starts(&mut self.pop)?;
            }
        }
        let changed = s.exchange_pass(&mut self.pop, pass)?;
        if !changed {
            self.stop = Some(
                if s.model.limited || s.work.new_sites >= s.cfg.max_new_sites {
                    StopReason::EvaluationLimit
                } else if pass >= s.cfg.exchanges {
                    StopReason::MaxCycles
                } else {
                    StopReason::NoImprovement
                },
            );
            if s.cfg.prune_at_end {
                if let Some(smaller) = self.pop.pruned()? {
                    self.pop = smaller;
                    s.trace_move("pruning", &self.pop);
                }
            }
        }
        if let Some(smaller) = self.pop.compressed()? {
            self.pop = smaller;
            s.trace_move("compression", &self.pop);
        }
        // A controller can collect any cycle. Both alternatives must meet
        // the original floor after QR, even when rounded totals tie.
        if let Some(initial) = &self.initial {
            let retained = self.pop.retains(initial);
            if !retained || initial.better_by(&self.pop, 0.) {
                let fallback = match initial.compressed() {
                    Ok(None) => self.initial.take(),
                    Ok(Some(reduced)) => Some(reduced),
                    Err(_) if retained => None,
                    Err(e) => return Err(e),
                };
                if let Some(better) = fallback.filter(|p| p.better_by(&self.pop, 0.)) {
                    self.pop = better;
                    s.work.retained_initial = true;
                    self.stop.get_or_insert(StopReason::NoImprovement);
                    s.trace_move("retained", &self.pop);
                } else {
                    ensure!(
                        retained,
                        "no numerical reduction retained the starting score"
                    );
                }
            }
        }
        ensure!(
            (-2. * self.pop.ll).is_finite(),
            "nonfinite numerical reporting objective"
        );
        ensure!(
            self.pop.weights.len() <= data.len(),
            "numerical support exceeds cohort size"
        );
        self.core = s.bind(());
        Ok(self)
    }
}

impl<E: Equation> Native<'_, E> {
    fn logs(&self, x: &[f64]) -> Result<Vec<f64>> {
        let one = |patient| -> Result<f64> {
            let v = pmcore::experimental::support::evaluate(self.eq, patient, x, self.errors)?;
            ensure!(v.is_finite(), "non-finite subject likelihood");
            Ok(v)
        };
        if rayon::current_num_threads() == 1 {
            self.data.iter().map(one).collect()
        } else {
            self.data.iter().as_slice().par_iter().map(one).collect()
        }
    }
    // With observed-value sigma, each log density is constant - r²/2.
    // For censoring use r² = -2 log P(event). Missing rows are never zeros.
    fn residuals(&self, x: &[f64], patients: &[usize]) -> Result<Vec<Vec<f64>>> {
        patients
            .iter()
            .map(|&i| {
                let record = self.eq.predict(&self.data.iter().as_slice()[i], x)?;
                let mut rows = Vec::new();
                for y in record.prediction_rows().iter() {
                    let Some(obs) = y.observation() else { continue };
                    let model = self
                        .errors
                        .get(y.outeq().as_str())
                        .context("missing observation model")?;
                    let Some(sigma) = model.sigma(y)? else {
                        continue;
                    };
                    let z = if y.censoring() == Censor::None {
                        (y.prediction() - obs) / sigma
                    } else {
                        (-2. * model.log_likelihood(y)?).sqrt()
                    };
                    ensure!(z.is_finite(), "invalid differential residual");
                    rows.push(z);
                }
                Ok(rows)
            })
            .collect()
    }
}
impl<E: Equation> Core<Native<'_, E>> {
    fn column(&mut self, x: &[f64], initial: bool, required: bool) -> Result<Option<&Atom>> {
        let id = Self::cache_key(x);
        if !self.cache.contains_key(&id) {
            if initial {
                self.work.initial_sites += 1;
            } else if self.work.new_sites >= self.cfg.max_new_sites {
                return Ok(None);
            } else {
                self.work.new_sites += 1;
            }
            self.work.scalar_calls += 1;
            let col = match self.model.logs(x) {
                Ok(ll) => Some(Point {
                    atom: Atom {
                        point: x.to_vec(),
                        ll,
                    },
                    ad: None,
                    error: Vec::new(),
                    ad_tried: false,
                }),
                Err(e) if required => return Err(e),
                Err(_) => {
                    self.work.failed_calls += 1;
                    None
                }
            };
            self.cache.insert(id.clone(), col);
        }
        Ok(self.cache[&id].as_ref().map(|p| &p.atom))
    }

    fn finite(&mut self, x: &[f64], rows: &[usize]) -> Option<Vec<Derivatives>> {
        let d = x.len();
        if self.cfg.max_new_sites - self.work.new_sites < d {
            self.model.limited = true;
            return None;
        }
        let base = self.model.residuals(x, rows).ok()?;
        let mut deriv = Vec::with_capacity(d);
        self.work.approximate_calls += 1;
        for (j, &(a, b)) in self.span.bounds.iter().enumerate() {
            let width = b - a;
            let sign = if x[j] <= a.midpoint(b) { 1. } else { -1. };
            let mut y = x.to_vec();
            y[j] = (x[j] + sign * width / 8192.).clamp(a, b);
            let delta = (y[j] - x[j]) / width;
            if delta == 0. || !delta.is_finite() {
                return None;
            }
            self.work.new_sites += 1;
            self.work.sparse_calls += rows.len();
            let mut next = self.model.residuals(&y, rows).ok()?;
            for (shift, r) in next.iter_mut().zip(&base) {
                if shift.len() != r.len() {
                    return None;
                }
                for (v, u) in shift.iter_mut().zip(r) {
                    *v = (*v - u) / delta;
                }
            }
            deriv.push(next);
        }
        let dot = |u: &[f64], v: &[f64]| -u.iter().zip(v).map(|(a, b)| a * b).sum::<f64>();
        let mut updates = Vec::new();
        for (i, u) in base.iter().enumerate() {
            let mut gradient = Vec::with_capacity(d);
            let mut hessian = Vec::with_capacity(d * (d + 1) / 2);
            for (j, cols) in deriv.iter().enumerate() {
                gradient.push(dot(&cols[i], u));
                for other in &deriv[j..] {
                    hessian.push(dot(&cols[i], &other[i]));
                }
            }
            if !gradient.iter().chain(&hessian).all(|x| x.is_finite()) {
                return None;
            }
            updates.push(Derivatives { gradient, hessian });
        }
        Some(updates)
    }

    // Spend up to one third of the local allowance across subjects. Each
    // restart is costed as a centre plus d perturbations per model build.
    // Rejected damped steps cost real work too. Enforce the quota inside
    // the callback, reserving one final population offer per trajectory.
    fn numerical_starts(&mut self, pop: &mut Population) -> Result<()> {
        let n = pop.q.len();
        let quota = self.cfg.max_new_sites / 3 / n;
        let span = self.span.clone();
        let dim = span.widths.len();
        let limit = self.cfg.local_steps;
        if limit == 0
            || self.cfg.exchanges == 0
            || !(1..=64).contains(&dim)
            || quota < 2 * (dim + 1) + 1
        {
            return Ok(());
        }
        // Same ceiling as the verified engine: up to eleven grid anchors.
        let count =
            ((quota - 1) / (dim + 1) / limit.saturating_add(1)).clamp(1, 32_usize.div_ceil(3));
        let mut candidates = Vec::new();
        for i in 0..n {
            let starts = self.grid_starts(i, count);
            let mut best = starts.first().cloned().context("missing initial site")?;
            let first = best.1;
            let share = (quota - 1) / starts.len();
            for (x, ll) in starts {
                let start = self.work.new_sites;
                let fit = patients::damped_by::<false>(&span, x, ll, limit, None, |z| {
                    if self.work.new_sites - start + dim + 1 > share {
                        return None;
                    }
                    self.patient_metric(i, z)
                });
                if fit.value > best.1 {
                    best = (fit.x, fit.value);
                }
            }
            if best.1 > first {
                candidates.push((pop.q[i].ratio(best.1), best.0));
            }
        }
        self.patient_offers(pop, candidates)
    }

    fn patient_metric(
        &mut self,
        i: usize,
        z: &[f64],
    ) -> Option<pmcore::experimental::support::OdeMetric> {
        self.work.new_sites += 1;
        self.work.patient_calls += 1;
        let patient = &self.model.data.iter().as_slice()[i];
        let log =
            pmcore::experimental::support::evaluate(self.model.eq, patient, z, self.model.errors)
                .ok()?;
        if !log.is_finite() {
            return None;
        }
        let mut m = self.finite(z, &[i])?.pop()?;
        let mut pos = 0;
        for (j, &width) in self.span.widths.iter().enumerate() {
            m.gradient[j] /= width;
            for &rhs in &self.span.widths[j..] {
                m.hessian[pos] = -m.hessian[pos] / width / rhs;
                pos += 1;
            }
        }
        Some(pmcore::experimental::support::OdeMetric {
            log,
            gradient: m.gradient,
            metric: m.hessian,
            attempts: 0,
        })
    }

    fn slope(&mut self, x: &[f64], q: &[LogMarginal]) -> Option<()> {
        let p = self.get(x)?;
        if p.ad_tried && p.subset().is_none() {
            return Some(());
        }
        let selected = sparse::missing(&p.atom.ll, q, p.subset());
        let subset = selected.is_some();
        let rows = selected.unwrap_or_else(|| (0..q.len()).collect());
        if rows.is_empty() {
            return Some(());
        }
        let d = x.len();
        let updates = self.finite(x, &rows)?;
        let pt = self.cache.get_mut(&Self::cache_key(x))?.as_mut()?;
        if subset {
            let table = pt
                .ad
                .get_or_insert_with(|| DerivativeTable::partial(q.len(), d));
            for (i, v) in rows.into_iter().zip(updates) {
                table.set(i, v);
            }
        } else {
            pt.ad = Some(updates.into())
        }
        pt.ad_tried = true;
        Some(())
    }
}
impl<E: Equation> Trial for Core<Native<'_, E>> {
    // Opaque callbacks can inspect the sign bit of zero.
    fn cache_key(x: &[f64]) -> Key {
        x.iter().map(|z| z.to_bits()).collect()
    }

    fn offer(&mut self, x: &[f64]) -> Option<&Atom> {
        self.column(x, false, false).ok().flatten()
    }
    fn ensure_ad(&mut self, x: &[f64], q: &[LogMarginal]) -> bool {
        self.slope(x, q).is_some()
    }
    fn improves(&self, next: &Population, previous: &Population) -> Result<bool> {
        Ok(next.improves(previous))
    }
}
