//! One exchange pass per PMcore cycle.
use super::{
    terminal::{Checked, Completed},
    *,
};
use crate::estimation::nonparametric::Psi;
use std::borrow::Cow;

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

impl OdeCycle {
    pub(crate) fn begin(
        model: &RegionalModel,
        t: &Theta,
        cfg: OdeFitOptions,
        approximate: bool,
    ) -> Result<Self> {
        cfg.verification.check()?;
        let bounds = domain(model, t)?;
        let widths = bounds.iter().map(|(l, h)| h - l).collect();
        let responses = if approximate
            && cfg.verification.coordinates == super::super::OdeCoordinates::Responses
        {
            model.ode_response_pair(&bounds)?.map(responses::Bank::new)
        } else {
            None
        };
        let static_trial = approximate
            && !cfg.analytical
            && cfg.verification.coordinates == super::super::OdeCoordinates::Automatic;
        let rate =
            if static_trial || (cfg.analytical && cfg.verification.coordinates.accepts_rate()) {
                model.responses().filter(|r| {
                    r.patients().len() == model.subject_count()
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
        let mut s = Search {
            model,
            responses,
            rate,
            span: Span {
                breaks: model.ode_breaks(&bounds)?,
                bounds,
                widths,
            },
            cfg,
            approximate,
            profiles: Vec::new(),
            pair_cursor: 0,
            cache: BTreeMap::new(),
            work: OdeFitWork::default(),
            history: Default::default(),
        };
        let mut sites = Vec::with_capacity(t.nspp());
        for r in t.matrix().row_iter() {
            let x = r.iter().copied().collect::<Vec<_>>();
            ensure!(
                s.try_site(&x, false, true)?,
                "unresolved initial ODE location"
            );
            sites.push(s.get(&x).context("missing initial ODE site")?.atom.clone());
        }
        let empty = Population::empty(t.clone());
        let mut pop = s.correct(&empty, sites)?;
        let mut evidence = None;
        let interval = if approximate {
            let mut raw = Vec::new();
            let before = super::super::panel::replay_columns(
                model,
                &pop.theta,
                &pop.weights,
                pop.centered.then_some(&mut raw),
            )?;
            if pop.centered {
                evidence = Some(super::WideLaw::from_raw(&pop.theta, &pop.weights, &raw)?);
            }
            s.work.replay_sites += before.reference().sites;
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
        let mut initial = Initial::new(&pop.theta, &pop.weights, pop.q.len(), interval);
        initial.evidence = evidence;
        s.history.highest = Some(interval.0);
        s.patient_starts(&mut pop)?;
        Ok(Self::Active(Box::new(Running {
            search: s.bind(()),
            initial,
            pop,
            pass: 0,
            problem: model.replay_fingerprint(),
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
            model.replay_fingerprint() == problem,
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
                let pass = pass.checked_add(1).context("NPBB cycle count overflow")?;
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

    pub(crate) fn theta(&self) -> &Theta {
        match self {
            Self::Active(run) => run.incumbent().map_or(&run.pop.theta, |x| &x.theta),
            Self::Done(end) => end.theta(),
        }
    }
    pub(crate) fn weights(&self) -> &Weights {
        match self {
            Self::Active(run) => run.incumbent().map_or(&run.pop.weights, |x| &x.weights),
            Self::Done(end) => end.weights(),
        }
    }
    pub(crate) fn psi(&self) -> &Psi {
        match self {
            Self::Active(run) => run.incumbent().map_or(&run.pop.psi, |x| &x.psi),
            Self::Done(end) => &end.psi,
        }
    }
    pub(crate) fn likelihood(&self) -> f64 {
        match self {
            Self::Active(run) => run.incumbent().map_or(run.pop.ll, |x| x.ll),
            Self::Done(end) => end.ll,
        }
    }
    pub(crate) fn result(&self, model: &RegionalModel) -> Result<Cow<'_, Completed>> {
        match self {
            Self::Active(run) => Ok(Cow::Owned(run.interrupted(model)?)),
            Self::Done(done) => Ok(Cow::Borrowed(done.as_ref())),
        }
    }
}

impl Running {
    // At a cycle boundary PMcore reports the verified law even if the
    // internal proposal search still has a larger working population.
    fn incumbent(&self) -> Option<&Checked> {
        self.search.history.incumbent.as_ref()
    }

    // Collecting a result between cycles must not start another exchange
    // or a new regional search. The returnable law has already been replayed.
    fn interrupted(&self, model: &RegionalModel) -> Result<Completed> {
        ensure!(
            model.replay_fingerprint() == self.problem,
            "changed ODE problem during a fit"
        );
        let s = &self.search;
        let mut history = s.history.clone();
        let verified = history
            .incumbent
            .take()
            .context("missing verified cycle result")?;
        let check = Search {
            model,
            span: s.span.clone(),
            cfg: s.cfg,
            approximate: true,
            profiles: Vec::new(),
            responses: None,
            rate: None,
            pair_cursor: 0,
            cache: BTreeMap::new(),
            history,
            work: s.work.clone(),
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
        self.refine(pop)?;
        let more = pass < cfg.exchanges && self.work.new_sites < cfg.max_new_sites;
        if more && approximate && self.work.block_rounds < 2 && self.block_starts(pop)? {
            return Ok(Decision::Continue);
        }
        if more && approximate && self.tilt_starts(pop)? {
            return Ok(Decision::Continue);
        }
        if more && approximate && self.continuation(pop)? {
            return Ok(Decision::Continue);
        }
        if more && approximate && self.ridge_starts(pop)? {
            return Ok(Decision::Continue);
        }
        // Give the response search an opportunity before ordinary
        // small price exchanges can consume all the remaining passes.
        if more && approximate && self.response_starts(pop)? {
            return Ok(Decision::Continue);
        }
        // A promising cached column needs no new global solve. The
        // separate proof always uses the final, replayed population.
        if more
            && self
                .cache
                .values()
                .flatten()
                .any(|pt| pt.atom.price(&pop.q) > 1e-7)
            && self.propose(pop, None, false)?
        {
            return Ok(Decision::Continue);
        }
        if more && approximate && self.propose(pop, None, true)? {
            return Ok(Decision::Continue);
        }
        if more
            && approximate
            && self.work.polish_baseline.is_some()
            && self.transfer_starts(pop)?
        {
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
            if self.propose(pop, hint, true)? {
                self.remember(&screen, initial)?;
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
        } else if (approximate && hint.is_none()) || !self.propose(pop, hint, !approximate)? {
            if self.work.new_sites >= cfg.max_new_sites {
                OdeSearchStop::Sites
            } else {
                OdeSearchStop::NoMove
            }
        } else {
            self.remember(&bound, initial)?;
            return Ok(Decision::Continue);
        };
        if reason == OdeSearchStop::NoMove
            && cfg.polish_seed.is_some()
            && self.work.polish_baseline.is_none()
            && approximate
            && self.span.widths.len() >= 4
            && self.model.ode_fixed_calendar()
            && self.cfg.local_steps > 0
        {
            // The same terminal selection as the ordinary path, exactly
            // once. Any earlier fallback is kept and stops here.
            let Some(selected) = self.terminal_candidate(pop, initial, bound)? else {
                return Ok(Decision::Selected(None, reason));
            };
            self.protect(&selected);
            if selected.stop == OdeStop::Certified || self.incumbent_meets_target()? {
                return Ok(Decision::Selected(
                    Some(Box::new(selected)),
                    OdeSearchStop::TargetReached,
                ));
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
