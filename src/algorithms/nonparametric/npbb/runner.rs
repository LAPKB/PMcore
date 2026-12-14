//! NPBB uses PMcore's regular nonparametric controller. One call to
//! next_cycle advances one exchange pass, including its finite correction.
//! The numerical search and verification share a single source declaration.
use super::engine::{OdeCycle, OdeFitOptions};
use super::{Integration, OdeCoordinates, OdeOptions, OdeSearchStop, OdeStop, RegionalModel};
use crate::algorithms::{NonParametricRunner, Status, StopReason};
use crate::estimation::nonparametric::{CycleLog, NPCycle, NonParametricResult, Psi, Theta};
use anyhow::{ensure, Context, Result};
use pharmsol::{AssayErrorModels, Data, Equation};

/// Maximum-likelihood nonparametric ODE estimation with a fixed assay.
///
/// Declare the native equation once with [super::ode_with_source!] and
/// pass the native part to [crate::estimation::EstimationProblem::nonparametric].
/// The problem supplies the bounded prior, data and error models. A separate
/// copy of the equations cannot be supplied in the configuration.
///
/// The cycle count includes the first local refinement. The final permitted
/// cycle can refine sites and check the result, without starting a further
/// exchange. A resource limit by itself never establishes convergence.
#[derive(Clone, Copy, Debug)]
pub struct NpbbConfig {
    pub max_cycles: usize,
    pub local_steps: usize,
    pub max_new_sites: usize,
    pub contribution_starts: usize,
    pub prune_at_end: bool,
    pub integration: Integration,
    pub verification: OdeOptions,
    /// Use directed trial columns as well as a directed final replay.
    pub directed: bool,
}

impl Default for NpbbConfig {
    fn default() -> Self {
        Self {
            max_cycles: 17,
            local_steps: 26,
            max_new_sites: 6_000,
            contribution_starts: 0,
            prune_at_end: true,
            integration: Integration {
                order: 10,
                remainder_target: 1e-10,
                ..Default::default()
            },
            verification: OdeOptions {
                coordinates: OdeCoordinates::Responses,
                ..Default::default()
            },
            directed: false,
        }
    }
}

impl NpbbConfig {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn max_cycles(mut self, n: usize) -> Self {
        self.max_cycles = n;
        self
    }
    pub fn local_steps(mut self, n: usize) -> Self {
        self.local_steps = n;
        self
    }
    pub fn max_new_sites(mut self, n: usize) -> Self {
        self.max_new_sites = n;
        self
    }
    /// Number of additional patient contribution starts to try.
    pub fn contribution_starts(mut self, n: usize) -> Self {
        self.contribution_starts = n;
        self
    }
    pub fn prune_at_end(mut self, enabled: bool) -> Self {
        self.prune_at_end = enabled;
        self
    }
    pub fn directed(mut self, enabled: bool) -> Self {
        self.directed = enabled;
        self
    }
    pub fn integration(mut self, control: Integration) -> Self {
        self.integration = control;
        self
    }
    pub fn verification(mut self, control: OdeOptions) -> Self {
        self.verification = control;
        self
    }
    /// Disable regional verification while retaining the same trial
    /// coordinates and the directed replay of the returned population.
    pub fn replay_only(mut self) -> Self {
        self.verification.max_boxes = 0;
        self.verification.max_patches = 0;
        self
    }
    fn options(self) -> Result<OdeFitOptions> {
        ensure!(self.max_cycles > 0, "NPBB requires at least one cycle");
        self.verification.check()?;
        Ok(OdeFitOptions {
            verification: self.verification,
            exchanges: self.max_cycles - 1,
            local_steps: self.local_steps,
            max_new_sites: self.max_new_sites,
            contribution_starts: self.contribution_starts,
            prune_at_end: self.prune_at_end,
        })
    }
}

pub(in super::super) struct Runner<E> {
    equation: E,
    data: Data,
    errors: AssayErrorModels,
    prior: Theta,
    model: RegionalModel,
    options: OdeFitOptions,
    fast: bool,
    state: Option<OdeCycle>,
    cycle: usize,
    status: Status,
    empty: Psi,
    log: CycleLog,
}

impl<E: Equation> Runner<E> {
    pub(in super::super) fn from_parts(
        equation: E,
        data: Data,
        errors: AssayErrorModels,
        prior: Theta,
        cfg: NpbbConfig,
    ) -> Result<Self> {
        let options = cfg.options()?;
        let meta = equation
            .metadata()
            .context("NPBB requires equation metadata")?;
        ensure!(
            matches!(meta.kind(), pharmsol::ModelKind::Ode),
            "NPBB requires a deterministic ODE"
        );
        ensure!(
            meta.parameter_names() == prior.param_names(),
            "NPBB requires prior parameters in equation order"
        );
        equation.validate_error_models(&errors)?;
        ensure!(
            errors.iter().all(|(_, m)| !m.optimize()),
            "NPBB requires fixed assay factors"
        );
        let source = equation.regional_source().context(
            "NPBB needs an equation with source. Use ode_with_source! or a single DSL ODE",
        )?;
        let model = RegionalModel::new(source, &data, &errors, cfg.integration)?;
        ensure!(
            model.parameters() == prior.param_names(),
            "NPBB source and prior parameter order differ"
        );
        Ok(Self {
            equation,
            data,
            errors,
            prior,
            model,
            options,
            fast: !cfg.directed,
            state: None,
            cycle: 0,
            status: Status::Continue,
            empty: Psi::new(),
            log: CycleLog::new(),
        })
    }
    fn last_delta(&self, ll: f64) -> f64 {
        self.cycle
            .checked_sub(2)
            .and_then(|i| self.log.cycles().get(i))
            .map_or(0., |last| (ll + 0.5 * last.objf()).abs())
    }
    fn stop(&self) -> Result<Status> {
        let state = self.state.as_ref().context("missing NPBB cycle")?;
        if let OdeCycle::Done(done) = state {
            // Search termination and mathematical certification are distinct.
            let reason = if done.bound().stop == OdeStop::Certified {
                StopReason::Converged
            } else {
                match done.search_stop() {
                    OdeSearchStop::Exchanges => StopReason::MaxCycles,
                    OdeSearchStop::Sites => StopReason::EvaluationLimit,
                    OdeSearchStop::NoMove => StopReason::NoImprovement,
                    OdeSearchStop::ReplayFailed | OdeSearchStop::Retention => {
                        StopReason::VerificationLimit
                    }
                    OdeSearchStop::TargetReached | OdeSearchStop::Interrupted => {
                        anyhow::bail!("inconsistent NPBB stop")
                    }
                }
            };
            return Ok(Status::Stop(reason));
        }
        Ok(if std::path::Path::new("stop").exists() {
            Status::Stop(StopReason::StopFile)
        } else {
            Status::Continue
        })
    }
}

impl<E: Equation> NonParametricRunner<E> for Runner<E> {
    fn equation(&self) -> &E {
        &self.equation
    }
    fn data(&self) -> &Data {
        &self.data
    }
    fn error_models(&self) -> &AssayErrorModels {
        &self.errors
    }
    fn cycle(&self) -> usize {
        self.cycle
    }
    fn increment_cycle(&mut self) -> usize {
        // FitController::request_stop flags the next result. Only explicit
        // stepping can resume a flagged fit, and only before a terminal step.
        if self.status == Status::Stop(StopReason::Aborted) {
            self.status = Status::Continue;
        }
        if self.status.is_continue() {
            self.cycle += 1;
        }
        self.cycle
    }
    fn theta(&self) -> &Theta {
        self.state.as_ref().map_or(&self.prior, OdeCycle::theta)
    }
    fn psi(&self) -> &Psi {
        self.state.as_ref().map_or(&self.empty, OdeCycle::psi)
    }
    fn likelihood(&self) -> f64 {
        self.state
            .as_ref()
            .map_or(f64::NEG_INFINITY, OdeCycle::likelihood)
    }
    fn status(&self) -> &Status {
        &self.status
    }
    fn set_status(&mut self, s: Status) {
        if self.status.is_continue() || self.status == Status::Stop(StopReason::Aborted) {
            self.status = s;
        }
    }
    fn set_theta(&mut self, t: Theta) {
        self.prior = t;
        self.state = None;
        self.cycle = 0;
        self.log = CycleLog::new();
        self.status = Status::Continue;
    }
    // A proposed exchange is accepted only together with a corrected law.
    // Splitting that operation would expose an unweighted grid to observers.
    fn expansion(&mut self) -> Result<()> {
        Ok(())
    }
    fn estimation(&mut self) -> Result<()> {
        if self.status.is_stop() {
            return Ok(());
        }
        let active = match self.state.take() {
            None if self.cycle == 1 => {
                OdeCycle::begin(&self.model, &self.prior, self.options, self.fast)?
            }
            None => anyhow::bail!("cannot resume a failed NPBB cycle"),
            Some(current) => current,
        };
        self.state = Some(active.advance(&self.model)?);
        Ok(())
    }
    // The verified terminal correction applies the support limit. The
    // fixed assay must be identical throughout a single bound calculation.
    fn condensation(&mut self) -> Result<()> {
        Ok(())
    }
    fn optimizations(&mut self) -> Result<()> {
        Ok(())
    }
    fn evaluation(&mut self) -> Result<Status> {
        if self.status.is_continue() {
            self.status = self.stop()?;
            self.log_cycle_state();
        }
        Ok(self.status.clone())
    }
    fn log_cycle_state(&mut self) {
        if let Some(state) = &self.state {
            self.log.push(NPCycle::new(
                self.cycle,
                -2. * state.likelihood(),
                self.errors.clone(),
                state.theta().clone(),
                state.weights().clone(),
                state.theta().nspp(),
                self.last_delta(state.likelihood()),
                self.status.clone(),
            ));
        }
    }
    fn into_result(&self) -> Result<NonParametricResult<E>> {
        let state = self.state.as_ref().context("no completed NPBB cycle")?;
        let done = state.result(&self.model)?;
        let mut log = self.log.clone();
        // A stop request can change status after logging the last cycle.
        log.replace_last(NPCycle::new(
            self.cycle,
            -2. * done.ll,
            self.errors.clone(),
            done.theta().clone(),
            done.weights().clone(),
            done.theta().nspp(),
            self.last_delta(done.ll),
            self.status.clone(),
        ))?;
        let result = NonParametricResult::new(
            self.equation.clone(),
            self.data.clone(),
            self.errors.clone(),
            self.prior.clone(),
            done.theta().clone(),
            done.psi.clone(),
            done.weights().clone(),
            -2. * done.ll,
            self.cycle,
            self.status.clone(),
            log,
        )?;
        Ok(result.with_npbb(done.fit.clone()))
    }
}
