//! CNPO uses PMcore's regular nonparametric controller. One call to
//! step advances one exchange pass, including its finite correction.
//! Only a model with a retained declaration can enter regional verification.
use super::super::{
    fit::Fit,
    runner::{sealed::Start, DynRunner},
    CycleAlgorithm, FitState, NonParametricAlgorithm, Solution,
};
use super::engine::{Completed, CurrentFit, Numerical, OdeCycle, OdeFitOptions};
use super::Report;
use super::{Integration, OdeCoordinates, OdeOptions, OdeSearchStop, RegionalModel};
use crate::algorithms::StopReason;
use crate::estimation::nonparametric::{NonParametricResult, Theta, Weights};
use crate::estimation::{EstimationProblem, NonParametric};
use crate::observation::AssayErrorModels;
use crate::observation::ObservationModels;
use anyhow::{ensure, Context, Result};
use pharmsol::{Data, Equation};

/// Maximum-likelihood nonparametric estimation with a fixed assay.
///
/// Declare the native equation once with [super::ode_with_source!] and
/// pass the native part to [crate::estimation::EstimationProblem::nonparametric].
/// A retained deterministic analytical DSL model also uses this controller.
/// The problem supplies the bounded prior, data and error models. A separate
/// copy of the equations cannot be supplied in the configuration.
///
/// The default fits and checks the population without subdividing the
/// parameter domain. Enable [Self::branching] to search for additional
/// support points. After either fit, [NonParametricResult::certify] can
/// bound the remaining improvement without changing the population.
///
/// ```no_run
/// use pmcore::prelude::*;
/// # fn run(problem: EstimationProblem<ODE, NonParametric>) -> Result<()> {
/// let fit = problem.fit_with(CNPO::new())?;
/// let proof = fit.certify()?; // optional
/// # Ok(()) }
/// ```
///
/// The cycle count includes the first local refinement. The final permitted
/// cycle can refine sites and check the result, without starting a further
/// exchange. A resource limit by itself never establishes convergence.
#[derive(Clone, Copy, Debug)]
pub struct CNPO {
    /// Evaluate with the native equation and its configured solver. See [Self::numerical].
    pub numerical: bool,
    /// Maximum PMcore cycles, including initialization and the terminal pass.
    pub max_cycles: usize,
    /// Maximum local iterations per position or pricing search.
    pub local_steps: usize,
    /// Try bounded, partially accepted relocations. See [Self::trust_region].
    pub trust_region: bool,
    /// Trial budget beyond the supplied prior. See [super::OdeFitWork::new_sites].
    pub max_new_sites: usize,
    /// Additional starts from distinct patient contributions, zero by default.
    pub contribution_starts: usize,
    /// Attempt a final support reduction with reoptimized weights.
    pub prune_at_end: bool,
    /// Regional time integration controls. Native solvers use their own settings.
    pub integration: Integration,
    /// Per-pass search budget during fitting. Zero budgets disable subdivision.
    /// The separate [NonParametricResult::certify] call has its own budget.
    pub verification: OdeOptions,
    /// Use directed trial columns as well as a directed final replay.
    pub directed: bool,
    /// Explore alternative occupied locations at a plateau. See [Self::adaptive].
    pub adaptive: bool,
    /// Optional Sobol seed for safeguarded restarts. See [Self::polish].
    pub polish_seed: Option<u32>,
}

impl Default for CNPO {
    fn default() -> Self {
        Self {
            numerical: false,
            max_cycles: 256,
            local_steps: 26,
            trust_region: false,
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
                ..OdeOptions::replay_only()
            },
            directed: false,
            adaptive: false,
            polish_seed: None,
        }
    }
}

#[test]
fn cover_budgets_keep_the_trial_policy_and_tolerance() {
    let fast = CNPO::new();
    assert_eq!(fast.verification.max_boxes, 0);
    assert_eq!(fast.verification.max_patches, 0);
    assert_eq!(fast.verification.coordinates, OdeCoordinates::Responses);
    let a = fast.branching(true);
    assert_eq!(a.branching(false).verification, fast.verification);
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
        assert_eq!(v.branching(true).verification, v.verification);
        let reset = v.branching(false).branching(true);
        assert_eq!(reset.verification, cfg.verification);
        assert_eq!(
            cfg.branching(false).verification,
            cfg.replay_only().verification
        );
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

impl CNPO {
    /// Fit with the defaults and no branch-and-bound search.
    pub fn new() -> Self {
        Self::default()
    }
    /// Search for better locations when ordinary exchanges stall. Off by default.
    ///
    /// The current support determines which patients to simulate together.
    /// Full patient columns and the original weight solver decide acceptance.
    /// An accepted batch resumes trust-region refinement. At the next plateau
    /// try a wider set of starts, retaining the best verified population.
    ///
    /// Requires fast regional ODE proposals. Skips moving event calendars,
    /// dimensions outside 4..=64, fewer than two sites and exhausted budgets.
    /// All adaptive rounds share at most 64 × d² single-patient calls per
    /// subject on average. Full columns use the existing site budget.
    /// With [Self::polish], seeded trials can use slots left in the first
    /// two rounds. Adaptive trials take the first opportunity.
    pub fn adaptive(mut self, enabled: bool) -> Self {
        self.adaptive = enabled;
        self
    }
    /// Continue from the problem's prior with one mass per row. Positive
    /// masses define the protected population. Zero masses offer additional sites.
    /// Successful fits retain the starting score within 1e-8 total log
    /// likelihood. Regional fits verify this with directed replay.
    /// [Self::numerical] compares only native likelihoods.
    /// To resume a fit, use its fitted support as the new prior and pass
    /// `fit.weights().clone()`.
    pub fn with_weights(self, weights: Weights) -> NonParametricAlgorithm {
        NonParametricAlgorithm::CnpoWarm(self, weights)
    }
    /// Use the native deterministic equation to score every candidate.
    /// This opt-in path supports opaque callbacks with fixed assay factors.
    /// The search uses finite differences and returns a numerical plateau or
    /// limit. It does not carry a verified point or population bound. The
    /// result's [NonParametricResult::cnpo_work] method exposes the work counters.
    /// A separate certificate is possible only for a supported source model.
    pub fn numerical(mut self, enabled: bool) -> Self {
        self.numerical = enabled;
        self
    }
    /// Stop after at most `n` cycles. At least one cycle is required. Default 256.
    pub fn max_cycles(mut self, n: usize) -> Self {
        self.max_cycles = n;
        self
    }
    /// Allow up to `n` local steps at each start. Default 26.
    pub fn local_steps(mut self, n: usize) -> Self {
        self.local_steps = n;
        self
    }
    /// Use a box trust region for joint ODE refinement. Off by default.
    ///
    /// The search can retain a subset of proposed locations while shortening
    /// the other moves. It refits the population weights before accepting a
    /// step. This uses the same site and cycle limits and can require extra
    /// weight solves. Requires fast ODE proposals. Independent of branching.
    pub fn trust_region(mut self, enabled: bool) -> Self {
        self.trust_region = enabled;
        self
    }
    /// Limit trial locations beyond the starting grid. Default 60,000.
    pub fn max_new_sites(mut self, n: usize) -> Self {
        self.max_new_sites = n;
        self
    }
    /// Number of additional patient contribution starts to try.
    pub fn contribution_starts(mut self, n: usize) -> Self {
        self.contribution_starts = n;
        self
    }
    /// Attempt end-only pruning and refit the weights. Enabled by default.
    /// Rank compression still applies when this option is disabled.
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
    /// Use directed intervals even for trial columns. Requires a regional model.
    pub fn directed(mut self, enabled: bool) -> Self {
        self.directed = enabled;
        self
    }
    /// Set regional integration limits. Use the equation to configure native solvers.
    pub fn integration(mut self, control: Integration) -> Self {
        self.integration = control;
        self
    }
    /// Allow branch-and-bound to propose additional support points during fitting.
    ///
    /// Off by default. Turn it on when the search might have missed a narrow
    /// peak. This can change the fitted population and take appreciably longer.
    /// Both modes check the returned log likelihood. To bound the remaining
    /// improvement on a fixed fit, call [NonParametricResult::certify].
    ///
    /// Enabling starts with the usual regional budget if both limits are zero.
    /// An existing nonzero [Self::cover_budget] is kept. Disabling clears both
    /// limits. Neither setting changes the coordinates or tolerance.
    ///
    /// ```no_run
    /// use pmcore::prelude::*;
    /// # fn run(problem: EstimationProblem<ODE, NonParametric>) -> Result<()> {
    /// let fit = problem.fit_with(CNPO::new().branching(true))?;
    /// # Ok(()) }
    /// ```
    pub fn branching(self, enabled: bool) -> Self {
        if !enabled {
            return self.cover_budget(0, 0);
        }
        if self.verification.max_patches == 0 && self.verification.max_boxes == 0 {
            let defaults = OdeOptions::default();
            self.cover_budget(defaults.max_patches, defaults.max_boxes)
        } else {
            self
        }
    }

    /// Change the regional search limits during fitting. This may change
    /// proposed points and the final population. For a check on an unchanged
    /// population, use [NonParametricResult::certify_with] after fitting.
    /// This preserves the trial coordinates and tolerance. Both limits apply
    /// per cover. Set both to zero to disable regional search.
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
    /// Equivalent to calling [Self::branching] with `false`. The estimator
    /// still runs and evaluates its fitted population.
    pub fn replay_only(self) -> Self {
        self.branching(false)
    }
    fn options(self) -> Result<OdeFitOptions> {
        ensure!(self.max_cycles > 0, "CNPO requires at least one cycle");
        ensure!(
            !self.directed || (!self.adaptive && self.polish_seed.is_none()),
            "CNPO adaptive exploration and seeded restarts require fast proposals"
        );
        ensure!(
            !self.trust_region || !(self.directed || self.numerical),
            "CNPO trust regions require fast ODE proposals"
        );
        if self.numerical {
            let defaults = Self::default();
            ensure!(
                !self.directed && self.verification == defaults.verification
                    && self.integration == defaults.integration,
                "numerical CNPO uses the native equation and cannot use regional settings or branching"
            );
            ensure!(
                self.contribution_starts == 0 && !self.adaptive && self.polish_seed.is_none(),
                "numerical CNPO cannot use contribution starts, adaptive exploration or seeded restarts"
            );
        }
        self.verification.check()?;
        Ok(OdeFitOptions {
            analytical: false,
            verification: self.verification,
            exchanges: self.max_cycles - 1,
            local_steps: self.local_steps,
            trust_region: self.trust_region,
            max_new_sites: self.max_new_sites,
            contribution_starts: self.contribution_starts,
            prune_at_end: self.prune_at_end,
            adaptive: self.adaptive,
            polish_seed: self.polish_seed,
        })
    }
}

// Only a regional cycle can own proof state. Both evaluators expose the
// same population to the PMcore controller and advance one exchange per pass.
enum Backend {
    Regional {
        model: Box<RegionalModel>,
        state: Option<OdeCycle>,
        fast: bool,
    },
    Numerical(Option<Box<Numerical>>),
}

impl Backend {
    fn current(&self) -> Option<CurrentFit<'_>> {
        match self {
            Self::Regional { state, .. } => state.as_ref().map(OdeCycle::current),
            Self::Numerical(state) => state.as_deref().map(Numerical::current),
        }
    }
}

struct Runner {
    weights: Option<Weights>,
    backend: Backend,
    options: OdeFitOptions,
}

// This check is a compatibility tolerance for two numerical evaluators.
// A proof always uses the directed interval, unchanged.
fn compatible(y: f64, b: crate::regions::Interval) -> bool {
    let t = 1e-7 * (1. + y.abs());
    y.is_finite() && b.is_valid() && b.lower() - t <= y && y <= b.upper() + t
}

#[test]
fn tiny_normalized_likelihoods_do_not_hide_incompatible_log_scores() {
    use crate::regions::Interval as I;
    assert!((-20_f64).exp() - (-2000_f64).exp() < 1e-7);
    assert!(!compatible(-2000., I::point(-20.)));
    assert!(!compatible(-20., I::point(-2000.)));
    assert!(compatible(-20., I::point((-20_f64).next_up())));
    assert!(!compatible(f64::NAN, I::point(-20.)));
}

#[test]
fn repeated_collection_preserves_the_checkpoint_and_allows_resume() -> Result<()> {
    use crate::prelude::*;
    let (ode, _) = super::ode_with_source! {
        name: "location",
        params: [u],
        states: [central],
        outputs: [cp],
        diffeq: |_x, _t, dx| { dx[central] = 0.; },
        out: |_x, _t, y| { y[cp] = u; },
    };
    let data = Data::new(vec![
        Subject::builder("A").observation(0., 0.5, "cp").build(),
        Subject::builder("B").observation(0., 1., "cp").build(),
    ]);
    let prior = Theta::from_parts(
        faer::Mat::zeros(1, 1),
        ParameterSpace::bounded().add("u", 0., 1.),
    )?;
    let errors = AssayErrorModels::new().add(
        "cp",
        AssayErrorModel::additive_fixed(ErrorPoly::new(0.1, 0., 0., 0.), 0.),
    )?;
    let cfg = CNPO::new()
        .max_cycles(2)
        .max_new_sites(3)
        .local_steps(0)
        .cover_budget(128, 2047);
    let problem = EstimationProblem::nonparametric(ode, data, prior, errors)?;
    let mut controller = problem.fit_controller(cfg)?;
    let mut recorded = Vec::new();
    for terminal in [false, true] {
        let cycle = controller.step()?.unwrap();
        assert_eq!(cycle.status().is_stop(), terminal);
        recorded.push(serde_json::to_vec(cycle)?);
        for _ in 0..2 {
            let last = controller.last_cycle().unwrap();
            assert_eq!(serde_json::to_vec(last)?, *recorded.last().unwrap());
            assert_eq!(last.status().stop_reason(), controller.stop_reason());
            assert_eq!(last.theta().nspp(), controller.psi().unwrap().nspp());
        }
    }
    let fit = controller.into_result()?;
    for (cycle, expected) in fit.cycle_log().cycles().iter().zip(recorded) {
        assert_eq!(serde_json::to_vec(cycle)?, expected);
    }
    let last = fit.cycle_log().cycles().last().unwrap();
    assert_eq!(fit.stop_reason(), last.status().stop_reason());
    assert_eq!(fit.objf().to_bits(), last.objf().to_bits());
    assert_eq!(fit.theta().matrix(), last.theta().matrix());
    assert_eq!(fit.weights().to_vec(), last.weights().to_vec());
    Ok(())
}

fn inputs<E: Equation>(equation: &E, errors: &AssayErrorModels, prior: &Theta) -> Result<bool> {
    let meta = equation
        .metadata()
        .context("CNPO requires equation metadata")?;
    let analytical = match meta.kind() {
        pharmsol::ModelKind::Ode => false,
        pharmsol::ModelKind::Analytical => true,
        _ => anyhow::bail!("CNPO requires a deterministic ODE or analytical structure"),
    };
    ensure!(
        meta.parameter_names() == prior.param_names(),
        "CNPO requires prior parameters in equation order"
    );
    crate::observation::validate_output_labels(equation, errors.labels())?;
    ensure!(
        errors.iter().all(|(_, m)| !m.optimize()),
        "CNPO requires fixed assay factors"
    );
    Ok(analytical)
}

// A certificate uses exactly the equation, domain and assay checked for estimation.
fn regional_model<E: Equation>(
    equation: &E,
    data: &Data,
    errors: &AssayErrorModels,
    prior: &Theta,
    integration: Integration,
) -> Result<(RegionalModel, bool)> {
    let analytical = inputs(equation, errors, prior)?;
    let model = RegionalModel::from_equation(equation, data, errors, integration)
        .map_err(|error| {
            if equation.regional_source().is_none() {
                anyhow::Error::from(error).context(
                    "CNPO needs ode_with_source! or a supported DSL equation. For native callbacks use CNPO::new().numerical(true)",
                )
            } else {
                error.into()
            }
        })?;
    Ok((model, analytical))
}

impl<E: Equation> NonParametricResult<E> {
    /// Combine this CNPO fit with other completed CNPO fits of the same problem.
    ///
    /// Refit the weights on their existing locations. No new search runs.
    /// All fits need regional evidence, the same data, model, bounded
    /// domain, fixed assay and integration settings. The finite upper
    /// bound applies only to the supplied locations.
    ///
    /// ```no_run
    /// use pmcore::prelude::*;
    /// # fn combine(a: NonParametricResult<ODE>, b: NonParametricResult<ODE>, c: NonParametricResult<ODE>) -> Result<()> {
    /// let pooled = a.pool(&[&b, &c])?;
    /// println!("{:?}", pooled.likelihood_interval);
    /// # Ok(()) }
    /// ```
    pub fn pool(&self, others: &[&Self]) -> Result<super::OdePool> {
        ensure!(!others.is_empty(), "pool needs at least two completed fits");
        let starts = std::iter::once(self)
            .chain(others.iter().copied())
            .map(|r| {
                r.cnpo()
                    .context("pool requires regional CNPO fits")?
                    .snapshot()
            })
            .collect::<Result<Vec<_>>>()?;
        let model = self.verification_model()?;
        super::SavedOdeFit::pool(&model, self.theta().parameters(), &starts)
    }

    /// Bound the possible gain in total log likelihood for this fixed population.
    ///
    /// The reported gap is an upper bound. Only `is_certified()` means
    /// that the gap is at most 0.001. An incomplete check is a normal result.
    /// This optional calculation never changes the estimate or its stop status.
    /// It requires a supported deterministic equation with source and fixed
    /// assay factors. The likelihood interval is for the verified model
    /// source. It may differ from a different solver's numerical estimate.
    ///
    /// Reuse an existing CNPO certificate if it meets the target. Otherwise
    /// try automatic verification and return the stronger of the two bounds.
    /// The witness and work describe the selected proof. For an independent
    /// check with a fresh budget, use [Self::certify_with].
    ///
    /// ```no_run
    /// use pmcore::prelude::*;
    /// # fn run(problem: EstimationProblem<ODE, NonParametric>) -> Result<()> {
    /// let fit = problem.fit_with(CNPO::new())?;
    /// let proof = fit.certify()?;
    /// println!("Verified LL interval {:?}", proof.likelihood_interval);
    /// println!("Certified? {}", proof.is_certified());
    /// # Ok(()) }
    /// ```
    pub fn certify(&self) -> Result<super::OdeBound> {
        let options = OdeOptions::default();
        let prior = self.cnpo().map(|fit| fit.bound());
        if let Some(b) = prior.filter(|b| b.gap_upper.is_some_and(|g| g <= options.tolerance)) {
            return Ok(b.at_tolerance(options.tolerance));
        }
        let fresh = self.certify_with(options)?;
        if let Some(b) = prior.filter(|b| {
            b.global_upper
                .is_some_and(|u| fresh.global_upper.is_none_or(|v| u < v))
        }) {
            return Ok(b.at_tolerance(options.tolerance));
        }
        Ok(fresh)
    }

    /// Check the same population under a separate tolerance and work budget.
    ///
    /// Runs a fresh calculation. Keep any earlier bound, since this one
    /// need not be tighter. Other estimators are scored on the same fixed
    /// domain and assay using CNPO's directed solver. Compare against the
    /// returned likelihood interval when numerical solvers differ.
    pub fn certify_with(&self, options: OdeOptions) -> Result<super::OdeBound> {
        options.check()?;
        let model = self.verification_model()?;
        if let Some(fit) = self.cnpo() {
            let (proof, _) = fit.snapshot()?.with_new_verification(
                &model,
                self.theta().parameters(),
                options,
            )?;
            return Ok(proof);
        }
        super::certify_ode(&model, self.theta(), self.weights(), options)
    }

    fn verification_model(&self) -> Result<RegionalModel> {
        ensure!(
            self.theta().parameters() == self.prior().parameters(),
            "estimation changed the parameter domain"
        );
        let integration = self
            .cnpo()
            .map_or_else(|| CNPO::new().integration, |fit| fit.integration);
        let (model, _) = regional_model(
            self.equation(),
            self.data(),
            self.observation_models().require_assays()?,
            self.prior(),
            integration,
        )?;
        Ok(model)
    }
}

impl Completed {
    // A search limit and a certificate have distinct meanings.
    fn stop_reason(&self) -> Result<StopReason> {
        if self.bound().is_certified() {
            return Ok(StopReason::Converged);
        }
        Ok(match self.search_stop() {
            OdeSearchStop::Exchanges => StopReason::MaxCycles,
            OdeSearchStop::Sites => StopReason::EvaluationLimit,
            OdeSearchStop::NoMove => StopReason::NoImprovement,
            OdeSearchStop::ReplayFailed | OdeSearchStop::Retention | OdeSearchStop::WeightLimit => {
                StopReason::VerificationLimit
            }
            OdeSearchStop::TargetReached | OdeSearchStop::Interrupted => {
                anyhow::bail!("inconsistent CNPO stop")
            }
        })
    }

    // The verified matrix exponential has removable limits at singular
    // rates. A nominal formula used for later predictions may have none.
    // Check every requested output, including missing sampling times. Use
    // the same equation and prediction traits as PMcore's regular Psi.
    // This compatibility test never enters a bound or a ranking.
    fn check_analytical<E: Equation>(
        mut self,
        equation: &E,
        data: &Data,
        errors: &ObservationModels,
    ) -> Result<Self> {
        use pharmsol::Predictions;
        use rayon::prelude::*;
        use std::panic::{catch_unwind, AssertUnwindSafe};
        let theta = self.theta();
        let expected = &self.psi;
        let logs = self
            .nominal
            .as_deref()
            .context("missing nominal score enclosure")?;
        let n = data.len();
        let k = theta.nspp();
        let matrix = expected.matrix();
        ensure!(
            (matrix.nrows(), matrix.ncols()) == (n, k)
                && expected.row_log_scales().len() == n
                && logs.len() == k
                && logs.iter().all(|row| row.len() == n),
            "unexpected analytical likelihood dimensions"
        );
        let rows = data.iter().as_slice();
        let sites = theta
            .matrix()
            .row_iter()
            .map(|r| r.iter().copied().collect::<Vec<_>>())
            .collect::<Vec<_>>();
        rows.par_iter()
            .enumerate()
            .try_for_each(|(i, subject)| -> Result<()> {
                let scale = expected.row_log_scales()[i];
                let mut maximum = f64::NEG_INFINITY;
                let mut raw = Vec::with_capacity(k);
                for (j, site) in sites.iter().enumerate() {
                    let predict = || -> Result<f64> {
                        let predictions = equation.predict(subject, site)?.get_predictions();
                        ensure!(
                            predictions.iter().all(|p| p.prediction().is_finite()
                                && p.state().iter().all(|v| v.is_finite())),
                            "nonfinite analytical output or state"
                        );
                        Ok(errors.score_trajectory(&predictions)?)
                    };
                    let failed =
                        || format!("analytical prediction failed at subject row {i}, support {j}");
                    let score = catch_unwind(AssertUnwindSafe(predict))
                        .map_err(|_| anyhow::Error::msg(failed()))?
                        .with_context(failed)?;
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
        let count = n.checked_mul(k).context("analytical work overflow")?;
        self.fit = self.fit.checked_analytical(count);
        Ok(self)
    }
}

impl CycleAlgorithm for CNPO {}

impl Start for CNPO {
    fn start<E: Equation>(self, problem: EstimationProblem<E, NonParametric>) -> Result<Fit<E>> {
        self.start_with(problem, None)
    }
}

impl CNPO {
    pub(in super::super) fn start_with<E: Equation>(
        self,
        problem: EstimationProblem<E, NonParametric>,
        weights: Option<Weights>,
    ) -> Result<Fit<E>> {
        let state = FitState::new(problem);
        let equation = state.equation();
        let data = state.data();
        let prior = state.prior();
        // The regional and numerical proposal machinery both require an
        // observed-value assay. Never silently omit a residual output.
        let assays = state.observation_models().require_assays()?;
        let mut options = self.options()?;
        let backend = if self.numerical {
            inputs(equation, assays, prior)?;
            ensure!(!data.is_empty(), "numerical CNPO needs observations");
            Backend::Numerical(None)
        } else {
            let (model, analytical) =
                regional_model(equation, data, assays, prior, self.integration)?;
            ensure!(
                !analytical || (!self.adaptive && self.polish_seed.is_none()),
                "CNPO adaptive exploration and seeded restarts require ODE trial sensitivities"
            );
            ensure!(
                !(analytical && self.trust_region),
                "CNPO trust regions require fast ODE proposals"
            );
            options.analytical = analytical;
            Backend::Regional {
                model: Box::new(model),
                state: None,
                fast: !self.directed && !analytical,
            }
        };
        Fit::start(
            state,
            Runner {
                weights,
                backend,
                options,
            },
        )
    }
}

impl<E: Equation> DynRunner<E> for Runner {
    fn cycle_limit(&self) -> usize {
        self.options.exchanges + 1
    }

    fn step(&mut self, fit: &mut FitState<E>) -> Result<Solution> {
        let pass = fit.cycle() - 1;
        match &mut self.backend {
            Backend::Numerical(state) => {
                let active = match state.take() {
                    Some(current) => *current,
                    None if pass == 0 => Numerical::new(fit.prior(), self.options)?,
                    None => anyhow::bail!("cannot resume a failed CNPO cycle"),
                };
                *state = Some(Box::new(active.advance(
                    fit.equation(),
                    fit.data(),
                    fit.observation_models(),
                    fit.prior(),
                    self.weights.as_ref(),
                    pass,
                )?));
            }
            Backend::Regional { model, state, fast } => {
                let active = match state.take() {
                    Some(current) => current,
                    None if pass == 0 => OdeCycle::begin(
                        model,
                        fit.prior(),
                        self.weights.as_ref(),
                        self.options,
                        *fast,
                    )?,
                    None => anyhow::bail!("cannot resume a failed CNPO cycle"),
                };
                *state = Some(match active.advance(model)? {
                    OdeCycle::Done(done) if self.options.analytical => {
                        // Check the returned law before it reaches the cycle log.
                        let checked = done.check_analytical(
                            fit.equation(),
                            fit.data(),
                            fit.observation_models(),
                        )?;
                        OdeCycle::Done(Box::new(checked))
                    }
                    next => next,
                });
            }
        }
        let current = self.backend.current().context("missing CNPO cycle")?;
        Ok(Solution::from_checkpoint(current))
    }

    fn stop_reason(&mut self, _: &FitState<E>, _: &Solution) -> Result<Option<StopReason>> {
        let reason = match &self.backend {
            Backend::Numerical(Some(state)) => state.stop(),
            Backend::Regional {
                state: Some(state), ..
            } => match state {
                OdeCycle::Active(_) => None,
                OdeCycle::Done(done) => Some(done.stop_reason()?),
            },
            _ => anyhow::bail!("missing CNPO cycle"),
        };
        Ok(reason)
    }

    fn finish(self: Box<Self>, result: NonParametricResult<E>) -> Result<NonParametricResult<E>> {
        let report = match self.backend {
            Backend::Numerical(Some(state)) => Report::Numerical(Box::new(state.work().clone())),
            Backend::Regional {
                model,
                state: Some(state),
                ..
            } => {
                let done = match state {
                    OdeCycle::Done(done) => *done,
                    OdeCycle::Active(run) => {
                        let done = run.interrupted(&model)?;
                        if self.options.analytical {
                            done.check_analytical(
                                result.equation(),
                                result.data(),
                                result.observation_models(),
                            )?
                        } else {
                            done
                        }
                    }
                };
                Report::Regional(Box::new(done.fit))
            }
            _ => anyhow::bail!("no completed CNPO cycle"),
        };
        Ok(result.with_cnpo(report))
    }
}
