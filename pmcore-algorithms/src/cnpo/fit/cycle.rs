//! One exchange pass per PMcore cycle.
use super::{
    terminal::{Checked, Completed},
    *,
};
use pmcore::experimental::support::trial;

pub(crate) enum OdeCycle {
    Active(Box<Running>),
    Done(Box<Completed>),
}

pub(crate) struct Running {
    search: Core<()>,
    initial: Initial,
    pop: Population,
    pass: usize,
    problem: [u8; 32],
}

enum Decision {
    Continue,
    Finish(Box<Checked>, OdeSearchStop),
    Selected(Option<Box<Checked>>, OdeSearchStop),
    Recover,
}

// Only ratios matter. Rescale by an exact power of two if summing
// or normalizing the input directly could overflow or lose a component.
pub(super) fn prepare_mass(w: &Weights, sites: usize) -> Result<Weights> {
    ensure!(
        w.len() == sites && w.iter().all(|v| v.is_finite() && v >= 0.),
        "invalid starting weights"
    );
    let total = w.iter().sum::<f64>();
    ensure!(total > 0., "empty starting law");
    const LARGE: f64 = f64::from_bits((1023 + 600) << 52);
    const FACTOR: f64 = f64::from_bits((1023 + 512) << 52);
    let factor = if total > LARGE {
        1. / FACTOR
    } else if total < 1. / LARGE {
        FACTOR
    } else {
        1.
    };
    let scaled = Weights::from_vec(w.iter().map(|x| x * factor).collect());
    let sum = scaled.iter().sum::<f64>();
    ensure!(
        sum > 0.
            && sum.is_finite()
            && scaled
                .iter()
                .zip(w.iter())
                .all(|(p, q)| p / factor == q && (q == 0. || p / sum > 0.)),
        "starting weight would underflow during normalization"
    );
    Ok(scaled)
}

// Assemble positive rows separately so a rejected extra location can
// neither shift subsequent weights nor alter the protected population.
pub(super) fn initial_sites(
    empty: &Population,
    mass: Option<&Weights>,
    mut evaluate: impl FnMut(&[f64], bool) -> Result<Option<Atom>>,
) -> Result<(Vec<Atom>, Option<Population>)> {
    let mut sites = Vec::with_capacity(empty.theta.nspp());
    let mut active = Vec::new();
    for (i, r) in empty.theta.matrix().row_iter().enumerate() {
        let x = r.iter().copied().collect::<Vec<_>>();
        let weight = mass.map(|w| w[i]);
        let optional = weight == Some(0.);
        let Some(site) = evaluate(&x, optional)? else {
            ensure!(optional, "unresolved initial ODE location");
            continue;
        };
        if weight.is_some_and(|w| w > 0.) {
            active.push(site.clone());
        }
        sites.push(site);
    }
    let given = if let Some(w) = mass {
        let psi = pmcore::experimental::support::table(&active)?;
        let positive = Weights::from_vec(w.iter().filter(|&v| v > 0.).collect());
        Some(empty.assemble(active, psi, positive)?)
    } else {
        None
    };
    Ok((sites, given))
}

impl OdeCycle {
    pub(crate) fn begin(
        model: &RegionalModel,
        t: &Theta,
        supplied: Option<&Weights>,
        cfg: OdeFitOptions,
        approximate: bool,
    ) -> Result<Self> {
        pmcore::experimental::support::check(&cfg.verification)?;
        let bounds = domain(model, t)?;
        let mass = supplied.map(|w| prepare_mass(w, t.nspp())).transpose()?;
        let responses = if approximate
            && cfg.verification.coordinates == super::super::OdeCoordinates::Responses
        {
            trial::response_pair(model, &bounds)?.map(responses::Bank::new)
        } else {
            None
        };
        let static_trial = approximate
            && !cfg.analytical
            && cfg.verification.coordinates == super::super::OdeCoordinates::Automatic;
        let rate = if static_trial
            || (cfg.analytical
                && pmcore::experimental::support::accepts_rate(cfg.verification.coordinates))
        {
            trial::responses(model).filter(|r| {
                r.patients().len() == trial::subject_count(model)
                    && r.ranges(&bounds).is_some_and(|p| {
                        if static_trial {
                            !p.is_empty()
                        } else {
                            p.len() == 1
                        }
                    })
            })
        } else {
            None
        };
        let breaks = trial::breaks(model, &bounds)?;
        let mut s = Search {
            responses,
            rate,
            ..Search::new(model, Span::new(bounds, breaks), cfg, approximate)
        };
        let empty = Population::empty(t.clone());
        let (sites, given) = initial_sites(&empty, mass.as_ref(), |x, _| {
            Ok(s.try_site(x, false, true)?.map(|pt| pt.atom.clone()))
        })?;
        s.work.skipped_initial_offers = t.nspp() - sites.len();
        let mut pop = s.correct(&empty, sites)?;
        // Score the supplied law before admitting any extra site. Numerical
        // ranking changes the search trajectory only, never this reference.
        let centered = given.as_ref().unwrap_or(&pop).centered;
        let mut evidence = None;
        let (theta, weights) = mass.as_ref().map_or((&pop.theta, &pop.weights), |w| (t, w));
        let interval = if approximate || supplied.is_some() {
            let mut raw = Vec::new();
            let before = s.history.previous.score(
                model,
                theta,
                supplied.unwrap_or(weights),
                centered.then_some(&mut raw),
                (&mut s.work.replay_sites, &mut s.work.replay_reuses),
            )?;
            if centered {
                evidence = Some(super::WideLaw::from_raw(theta, weights, &raw)?);
            }
            before.reference().ll
        } else {
            if pop.centered {
                evidence = Some(super::WideLaw::from_directed(
                    &pop.theta,
                    &s.directed_columns(&pop)?,
                ));
            }
            s.score(&pop)?
        };
        let mut initial = Initial::new(theta, weights, pop.q.len(), interval);
        initial.evidence = evidence;
        s.history.highest = Some(interval.0);
        if let Some(given) = given {
            if !s.improves(&pop, &given)? {
                pop = given;
            }
        }
        s.trace_move("grid", &pop);
        s.work.warm_start = approximate && supplied.is_some() && s.span.widths.len() >= 4;
        if !s.work.warm_start {
            s.patient_starts(&mut pop)?;
        }
        Ok(Self::Active(Box::new(Running {
            search: s.bind(()),
            initial,
            pop,
            pass: 0,
            problem: trial::fingerprint(model),
        })))
    }

    pub(crate) fn advance(self, model: &RegionalModel) -> Result<Self> {
        let Self::Active(run) = self else {
            return Ok(self);
        };
        let Running {
            search,
            initial,
            mut pop,
            pass,
            problem,
        } = *run;
        ensure!(
            trial::fingerprint(model) == problem,
            "changed ODE problem during a fit"
        );
        let mut s = search.bind(model);
        let Some(decision) = s.guard_trial(|s| s.pass(&mut pop, &initial, pass))? else {
            let end = s.recover(&initial, OdeSearchStop::WeightLimit)?;
            return Ok(Self::Done(Box::new(end)));
        };
        let result = match decision {
            Decision::Continue => {
                let Some(checkpoint) = s.guard_trial(|s| s.checkpoint(&mut pop, &initial))? else {
                    let end = s.recover(&initial, OdeSearchStop::WeightLimit)?;
                    return Ok(Self::Done(Box::new(end)));
                };
                if let Some(checked) = checkpoint {
                    let end = s.finish(pop, &initial, checked, OdeSearchStop::TargetReached)?;
                    return Ok(Self::Done(Box::new(end)));
                }
                if s.incumbent_meets_target()? {
                    let end = s.recover(&initial, OdeSearchStop::TargetReached)?;
                    return Ok(Self::Done(Box::new(end)));
                }
                let pass = pass.checked_add(1).context("CNPO cycle count overflow")?;
                return Ok(Self::Active(Box::new(Running {
                    search: s.bind(()),
                    initial,
                    pop,
                    pass,
                    problem,
                })));
            }
            Decision::Finish(bound, reason) => s.finish(pop, &initial, *bound, reason)?,
            Decision::Selected(Some(law), reason) => s.complete(&initial, *law, reason)?,
            Decision::Selected(None, reason) => s.recover(&initial, reason)?,
            Decision::Recover => s.recover(&initial, OdeSearchStop::ReplayFailed)?,
        };
        Ok(Self::Done(Box::new(result)))
    }

    pub(crate) fn current(&self) -> CurrentFit<'_> {
        match self {
            Self::Active(run) => match &run.search.history.incumbent {
                Some(x) => CurrentFit {
                    theta: &x.theta,
                    weights: &x.weights,
                    psi: &x.psi,
                    ll: x.ll,
                },
                None => (&run.pop).into(),
            },
            Self::Done(end) => CurrentFit {
                theta: end.theta(),
                weights: end.weights(),
                psi: &end.psi,
                ll: end.ll,
            },
        }
    }
}

impl Running {
    // Collecting a result between cycles must not start another exchange
    // or a new regional search. The returnable law has already been replayed.
    pub(crate) fn interrupted(&self, model: &RegionalModel) -> Result<Completed> {
        ensure!(
            trial::fingerprint(model) == self.problem,
            "changed ODE problem during a fit"
        );
        let s = &self.search;
        let mut history = s.history.clone();
        let verified = history
            .incumbent
            .take()
            .context("missing verified cycle result")?;
        let check = Search {
            history,
            work: s.work.clone(),
            ..Search::new(model, s.span.clone(), s.cfg, true)
        };
        check.complete(&self.initial, verified, OdeSearchStop::Interrupted)
    }
}

impl Search<'_> {
    fn pass(&mut self, pop: &mut Population, initial: &Initial, pass: usize) -> Result<Decision> {
        let cfg = self.cfg;
        let approximate = self.approximate;
        let quick = OdeOptions {
            max_patches: cfg.verification.max_patches.min(128),
            max_boxes: cfg.verification.max_boxes.min(2047),
            ..cfg.verification
        };
        let more = pass < cfg.exchanges && self.work.new_sites < cfg.max_new_sites;
        if self.exchange_pass(pop, pass)? {
            return Ok(Decision::Continue);
        }
        // A rate cover does algebraic pricing per box. Avoid rebuilding
        // its table and revisiting the same first 2,047 boxes on each
        // pass. An ordinary directed ODE screen can still save solves.
        if more && !approximate && self.rate.is_none() && quick != cfg.verification {
            let screen = self.check(pop, quick)?;
            if screen.stop == OdeStop::Certified {
                return Ok(Decision::Finish(
                    Box::new(screen),
                    OdeSearchStop::TargetReached,
                ));
            }
            let hint = self.history.proposal.take();
            self.chart_starts(pop, &screen);
            if self.propose(pop, hint, true)? {
                self.remember(screen, initial)?;
                return Ok(Decision::Continue);
            }
        }
        let bound = match self.check(pop, cfg.verification) {
            Ok(b) => b,
            Err(e)
                if approximate
                    && self.can_recover(initial)
                    && e.is::<super::super::SiteReplay>() =>
            {
                self.work.unresolved_replays += 1;
                return Ok(Decision::Recover);
            }
            Err(e) => return Err(e),
        };
        let hint = self.history.proposal.take();
        let reason = if bound.stop == OdeStop::Certified {
            OdeSearchStop::TargetReached
        } else if self.work.new_sites >= cfg.max_new_sites {
            OdeSearchStop::Sites
        } else if pass >= cfg.exchanges {
            OdeSearchStop::Exchanges
        } else {
            let lifted = self.chart_starts(pop, &bound);
            if (lifted || !approximate || hint.is_some())
                && self.propose(pop, hint, !approximate)?
            {
                self.remember(bound, initial)?;
                return Ok(Decision::Continue);
            }
            if self.work.new_sites >= cfg.max_new_sites {
                OdeSearchStop::Sites
            } else {
                OdeSearchStop::NoMove
            }
        };
        if reason == OdeSearchStop::NoMove
            && (cfg.adaptive || cfg.polish_seed.is_some())
            && (self.work.polish_baseline.is_none() || self.history.profile_budget.is_some())
            && approximate
            && self.span.widths.len() >= 4
            && trial::fixed_calendar(self.model)
            && self.cfg.local_steps > 0
        {
            // A tie can retain the current law at an intermediate plateau.
            // Never continue from a different, rejected working population.
            let selected = match self.terminal_candidate(pop, initial, bound)? {
                Some(checked) => checked,
                None => match &self.history.incumbent {
                    Some(old)
                        if self.history.profile_budget.is_some()
                            && super::law_key(&old.theta, &old.weights)
                                == super::law_key(&pop.theta, &pop.weights) =>
                    {
                        old.clone()
                    }
                    _ => return Ok(Decision::Selected(None, reason)),
                },
            };
            self.protect(&selected);
            if selected.stop == OdeStop::Certified || self.incumbent_meets_target()? {
                return Ok(Decision::Selected(
                    Some(Box::new(selected)),
                    OdeSearchStop::TargetReached,
                ));
            }
            if cfg.adaptive && self.profile_starts(pop)? {
                self.cfg.trust_region = true;
                return Ok(Decision::Continue);
            }
            if self.transfer_starts(pop)? {
                return Ok(Decision::Continue);
            }
            let reason = if self.work.new_sites >= cfg.max_new_sites {
                OdeSearchStop::Sites
            } else {
                reason
            };
            return Ok(Decision::Selected(Some(Box::new(selected)), reason));
        }
        Ok(Decision::Finish(Box::new(bound), reason))
    }
}
