//! NPBB uses PMcore's regular nonparametric controller. One call to
//! next_cycle advances one exchange pass, including its finite correction.
//! The numerical search and verification share a single source declaration.
use super::engine::{OdeCycle, OdeFit, OdeFitOptions};
use super::{Integration, OdeCoordinates, OdeOptions, OdeSearchStop, OdeStop, RegionalModel};
use crate::algorithms::{NonParametricRunner, Status, StopReason};
use crate::estimation::nonparametric::{CycleLog, NPCycle, NonParametricResult, Psi, Theta};
use anyhow::{ensure, Context, Result};
use pharmsol::{AssayErrorModels, Data, Equation};

/// Maximum-likelihood nonparametric estimation with a fixed assay.
///
/// Declare the native equation once with [super::ode_with_source!] and
/// pass the native part to [crate::estimation::EstimationProblem::nonparametric].
/// A retained deterministic analytical DSL model also uses this controller.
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
    /// Optional Sobol seed for safeguarded restarts. See [Self::polish].
    pub polish_seed: Option<u32>,
}

impl Default for NpbbConfig {
    fn default() -> Self {
        Self {
            max_cycles: 256,
            local_steps: 26,
            max_new_sites: 60_000,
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
            polish_seed: None,
        }
    }
}

#[test]
fn cover_budgets_keep_the_trial_policy_and_tolerance() {
    let a = NpbbConfig::new();
    assert_eq!(
        (a.max_cycles, a.max_new_sites, a.local_steps),
        (256, 60_000, 26)
    );
    assert_eq!(a.verification.coordinates, OdeCoordinates::Responses);
    assert_eq!(
        (a.verification.max_patches, a.verification.max_boxes),
        (128, 32_767)
    );
    assert!(a.polish_seed.is_none());
    let mut b = a.verification(OdeOptions::default());
    b.verification.tolerance = 0.25;
    for cfg in [a, b] {
        let v = cfg.cover_budget(16, 2047);
        assert_eq!(
            v.verification,
            OdeOptions {
                max_patches: 16,
                max_boxes: 2047,
                ..cfg.verification
            }
        );
        assert_eq!(
            cfg.replay_only().verification,
            cfg.cover_budget(0, 0).verification
        );
        assert_eq!(
            cfg.replay_only().verification.coordinates,
            cfg.verification.coordinates
        );
        assert!(cfg.cover_budget(0, 1).options().is_err());
        assert!(cfg.cover_budget(1, 0).options().is_err());
        assert!(cfg.cover_budget(0, 0).options().is_ok());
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
    /// After the ordinary search stalls, protect its returnable law
    /// and try up to two extra batches of isolated patient restarts.
    ///
    /// The same cycle and full-cohort site limits apply. The optional
    /// probes add single-patient work. An accepted replacement must
    /// improve both the verified score interval and the reported LL.
    /// A small remaining gap alone never changes the fitted population.
    ///
    /// Disabled by default. Requires fast proposals. Batches are skipped
    /// for moving event calendars, fewer than four parameters, no local
    /// steps, no eligible donors or no remaining budget. A certified fit
    /// does not start a batch. For a reproducible fit, also seed the prior.
    pub fn polish(mut self, seed: u32) -> Self {
        self.polish_seed = Some(seed);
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
    /// Change the regional work limits without changing trial coordinates
    /// or the tolerance. Both limits must be positive, or both zero to
    /// disable regional verification. Budgets apply per cover.
    pub fn cover_budget(mut self, patches: usize, boxes: usize) -> Self {
        self.verification.max_patches = patches;
        self.verification.max_boxes = boxes;
        self
    }
    /// Replace all verification settings, including the coordinates used
    /// to propose sites. For budget changes alone, use [Self::cover_budget].
    pub fn verification(mut self, control: OdeOptions) -> Self {
        self.verification = control;
        self
    }
    /// Disable regional verification while retaining the same trial
    /// coordinates and the directed replay of the returned population.
    pub fn replay_only(self) -> Self {
        self.cover_budget(0, 0)
    }
    fn options(self) -> Result<OdeFitOptions> {
        ensure!(self.max_cycles > 0, "NPBB requires at least one cycle");
        ensure!(
            !self.directed || self.polish_seed.is_none(),
            "NPBB safeguarded restarts require fast proposals"
        );
        self.verification.check()?;
        Ok(OdeFitOptions {
            analytical: false,
            verification: self.verification,
            exchanges: self.max_cycles - 1,
            local_steps: self.local_steps,
            max_new_sites: self.max_new_sites,
            contribution_starts: self.contribution_starts,
            prune_at_end: self.prune_at_end,
            polish_seed: self.polish_seed,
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

// This check is a compatibility tolerance for two numerical evaluators.
// A proof always uses the directed interval, unchanged.
fn compatible(y: f64, b: pharmsol::regions::Interval) -> bool {
    let t = 1e-7 * (1. + y.abs());
    y.is_finite() && b.is_valid() && b.lower() - t <= y && y <= b.upper() + t
}

#[test]
fn tiny_normalized_likelihoods_do_not_hide_incompatible_log_scores() {
    use pharmsol::regions::Interval as I;
    assert!((-20_f64).exp() - (-2000_f64).exp() < 1e-7);
    assert!(!compatible(-2000., I::point(-20.)));
    assert!(!compatible(-20., I::point(-2000.)));
    assert!(compatible(-20., I::point((-20_f64).next_up())));
    assert!(!compatible(f64::NAN, I::point(-20.)));
}

impl<E: Equation> Runner<E> {
    pub(in super::super) fn from_parts(
        equation: E,
        data: Data,
        errors: AssayErrorModels,
        prior: Theta,
        cfg: NpbbConfig,
    ) -> Result<Self> {
        let mut options = cfg.options()?;
        let meta = equation
            .metadata()
            .context("NPBB requires equation metadata")?;
        ensure!(
            matches!(
                meta.kind(),
                pharmsol::ModelKind::Ode | pharmsol::ModelKind::Analytical
            ),
            "NPBB requires a deterministic ODE or analytical structure"
        );
        options.analytical = matches!(meta.kind(), pharmsol::ModelKind::Analytical);
        ensure!(
            !options.analytical || cfg.polish_seed.is_none(),
            "NPBB safeguarded restarts require ODE trial sensitivities"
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
            "NPBB needs an equation with source. Use ode_with_source! or a single deterministic DSL model",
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
            fast: !cfg.directed && !options.analytical,
            state: None,
            cycle: 0,
            status: Status::Continue,
            empty: Psi::new(),
            log: CycleLog::new(),
        })
    }
    // The verified matrix exponential has removable limits at singular
    // rates. A nominal formula used for later predictions may have none.
    // Check every requested output, including missing sampling times. Use
    // the same equation and prediction traits as PMcore's regular Psi.
    // This compatibility test never enters a bound or a ranking.
    fn check_analytical(
        &self,
        fit: OdeFit,
        expected: &Psi,
        logs: Option<&[Vec<pharmsol::regions::Interval>]>,
    ) -> Result<OdeFit> {
        use pharmsol::Predictions;
        use rayon::prelude::*;
        let theta = fit.theta();
        let logs = logs.context("missing nominal score enclosure")?;
        let n = self.data.len();
        let k = theta.nspp();
        let matrix = expected.matrix();
        ensure!(
            (matrix.nrows(), matrix.ncols()) == (n, k)
                && expected.row_log_scales().len() == n
                && logs.len() == k
                && logs.iter().all(|row| row.len() == n),
            "unexpected analytical likelihood dimensions"
        );
        let rows = self.data.iter().collect::<Vec<_>>();
        let sites = (0..k)
            .map(|j| {
                (0..theta.matrix().ncols())
                    .map(|r| theta.matrix()[(j, r)])
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        rows.par_iter()
            .enumerate()
            .try_for_each(|(i, subject)| -> Result<()> {
                let scale = expected.row_log_scales()[i];
                let mut maximum = f64::NEG_INFINITY;
                let mut raw = Vec::with_capacity(k);
                for (j, site) in sites.iter().enumerate() {
                    let score = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                        || -> Result<f64> {
                            let predictions = self.equation.predict(subject, site)?;
                            ensure!(
                                predictions
                                    .get_predictions()
                                    .iter()
                                    .all(|p| p.prediction().is_finite()
                                        && p.state().iter().all(|v| v.is_finite())),
                                "nonfinite analytical output or state"
                            );
                            Ok(predictions.log_likelihood(&self.errors)?)
                        },
                    ))
                    .map_err(|_| {
                        anyhow::anyhow!(
                            "analytical prediction failed at subject row {i}, support {j}"
                        )
                    })?
                    .with_context(|| {
                        format!("analytical prediction failed at subject row {i}, support {j}")
                    })?;
                    ensure!(
                        score.is_finite(),
                        "nonfinite analytical log likelihood at subject row {i}, support {j}"
                    );
                    ensure!(
                        compatible(score, logs[j][i]),
                        "analytical log score mismatch at subject row {i}, support {j}"
                    );
                    maximum = maximum.max(score);
                    raw.push(score);
                }
                ensure!(
                    scale.is_finite() && (maximum - scale).abs() <= 1e-7 * (1. + scale.abs()),
                    "analytical prediction and regional score disagree for subject row {i}"
                );
                for (j, score) in raw.into_iter().enumerate() {
                    let v = matrix[(i, j)];
                    ensure!(
                        ((score - maximum).exp() - v).abs() <= 1e-7,
                        "analytical likelihood mismatch at subject row {i}, support {j}"
                    );
                }
                Ok(())
            })?;
        Ok(fit.checked_analytical(n.checked_mul(k).context("analytical work overflow")?))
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
                    OdeSearchStop::ReplayFailed
                    | OdeSearchStop::Retention
                    | OdeSearchStop::WeightLimit => StopReason::VerificationLimit,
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
            let status = self.stop()?;
            if self.options.analytical && status.is_stop() {
                // Validate the returnable law before logging or notifying observers.
                // A stop file can end a cycle at an intermediate checkpoint.
                let mut done = match self.state.take().context("missing NPBB cycle")? {
                    OdeCycle::Done(done) => done,
                    active => Box::new(active.result(&self.model)?.into_owned()),
                };
                done.fit = self.check_analytical(done.fit, &done.psi, done.nominal.as_deref())?;
                self.state = Some(OdeCycle::Done(done));
            }
            self.status = status;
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
        let mut fit = done.fit.clone();
        // Between cycles, collection itself is the first terminal operation.
        if self.options.analytical && matches!(state, OdeCycle::Active(_)) {
            fit = self.check_analytical(fit, &done.psi, done.nominal.as_deref())?;
        }
        Ok(result.with_npbb(fit))
    }
}
