//! Replay smoothing and phase transitions through the SAEM runner. The companion
//! R script generates the checked-in reference. Ordinary tests only read CSV.

use super::*;
use std::cell::RefCell;
use std::collections::BTreeMap;

macro_rules! fixture {
    ($file:literal) => {
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/saem_replay/",
            $file
        ))
    };
}

// R visits subjects within chains, Rust visits chains within subjects. The
// order of CSV rows must never determine which draw belongs to a proposal.
type Key = [usize; 6]; // subject, chain, component (0 for joint), sweep, cycle, kernel

fn keyed_rows<const N: usize>(csv: &str) -> BTreeMap<Key, [f64; N]> {
    let mut rows = BTreeMap::new();
    for row in csv::Reader::from_reader(csv.as_bytes()).records() {
        let row = row.unwrap();
        assert_eq!(row.len(), 6 + N);
        let key = std::array::from_fn(|i| row[i].parse().unwrap());
        let values = std::array::from_fn(|i| row[i + 6].parse().unwrap());
        assert!(rows.insert(key, values).is_none(), "duplicate key {key:?}");
    }
    assert_eq!(rows.len(), 144);
    rows
}

struct Proposal {
    key: Key,
    draws: [f64; 3],
    normals_used: usize,
}

struct Tape {
    draws: BTreeMap<Key, [f64; 3]>,
    expected: BTreeMap<Key, [f64; 6]>,
    current: Option<Proposal>,
}

// Other tests, including concurrent fits, always use the usual RNG.
thread_local! {
    static TAPE: RefCell<Option<Tape>> = const { RefCell::new(None) };
}

struct ReplayGuard;

impl Drop for ReplayGuard {
    fn drop(&mut self) {
        TAPE.set(None);
    }
}

pub(crate) fn active() -> bool {
    TAPE.with_borrow(Option::is_some)
}

pub(crate) fn select(
    cycle: usize,
    kernel: usize,
    sweep: usize,
    subject: usize,
    chain: usize,
    component: usize,
) {
    TAPE.with_borrow_mut(|slot| {
        let tape = slot.as_mut().unwrap();
        assert!(tape.current.is_none(), "unrecorded proposal");
        let key = [subject + 1, chain + 1, component, sweep + 1, cycle, kernel];
        let draws = tape
            .draws
            .remove(&key)
            .unwrap_or_else(|| panic!("missing or reused draw {key:?}"));
        assert!(draws[2] > 0.0 && draws[2] < 1.0);
        tape.current = Some(Proposal {
            key,
            draws,
            normals_used: 0,
        });
    });
}

pub(crate) fn normal() -> f64 {
    TAPE.with_borrow_mut(|slot| {
        let p = slot.as_mut().unwrap().current.as_mut().unwrap();
        assert!(p.normals_used < 2, "extra normal for {:?}", p.key);
        p.normals_used += 1;
        p.draws[p.normals_used - 1]
    })
}

pub(crate) fn uniform() -> f64 {
    TAPE.with_borrow(|slot| slot.as_ref().unwrap().current.as_ref().unwrap().draws[2])
}

fn check(actual: f64, expected: f64, field: &str, key: impl std::fmt::Debug) {
    assert!(
        expected.is_finite() && (actual - expected).abs() <= 1e-10 * (1.0 + expected.abs()),
        "{field} at {key:?}: PMcore {actual}, saemix {expected}"
    );
}

pub(crate) fn record(before: &[f64], proposed: &[f64], lr: f64, accepted: bool, n: usize) {
    TAPE.with_borrow_mut(|slot| {
        let tape = slot.as_mut().unwrap();
        let p = tape.current.take().unwrap();
        let key = p.key;
        assert_eq!(p.normals_used, n, "normal count at {key:?}");
        let [b1, b2, p1, p2, log_ratio, decision] = tape.expected.remove(&key).unwrap();
        check(before[0], b1, "current eta 1", key);
        check(before[1], b2, "current eta 2", key);
        check(proposed[0], p1, "proposed eta 1", key);
        check(proposed[1], p2, "proposed eta 2", key);
        check(lr, log_ratio, "log acceptance ratio", key);
        assert_eq!(
            f64::from(u8::from(accepted)),
            decision,
            "decision at {key:?}"
        );
        assert_eq!(
            accepted,
            p.draws[2].ln() < lr,
            "uniform threshold at {key:?}"
        );
    });
}

#[test]
fn saemix_keyed_replay() {
    // Isolate centering with saemix's unmodified smoothing updates.
    run_replay(
        5,
        fixture!("draws.csv"),
        fixture!("R_proposals.csv"),
        fixture!("R_updates.csv"),
    );
}

#[test]
fn saemix_keyed_replay_phase_transitions() {
    // Here R reproduces PMcore's zero start, covariance warm-up and damping
    // using its own sampled effects. The Rust estimator uses its usual policy.
    run_replay(
        1,
        fixture!("phase_draws.csv"),
        fixture!("phase_R_proposals.csv"),
        fixture!("phase_R_updates.csv"),
    );
}

fn run_replay(first: usize, draws: &str, proposals: &str, updates: &str) {
    // The test output is ke + v*t. The compartment is only a way to exercise
    // the same observation and likelihood path as a pharmacokinetic model.
    let equation = analytical! {
        name: "draw_replay",
        params: [ke, v], states: [central], outputs: [cp],
        routes: [bolus(iv) -> central],
        structure: one_compartment,
        out: |_x, _p, t, _cov, y| { y[cp] = ke + v * t; },
    };
    let data = Data::new(vec![
        Subject::builder("s1")
            .bolus(0.0, 1.0, "iv")
            .observation(1.0, 1.0, "cp")
            .observation(2.0, 2.0, "cp")
            .build(),
        Subject::builder("s2")
            .bolus(0.0, 1.0, "iv")
            .observation(1.0, 3.0, "cp")
            .observation(2.0, 4.0, "cp")
            .build(),
    ]);
    let model = EstimationProblem::parametric(equation, data)
        .parameter(Parameter::log("ke").with_initial(1.0))
        .parameter(Parameter::log("v").with_initial(1.0))
        .error_model("cp", ResidualErrorModel::constant(1.0))
        .build()
        .unwrap();
    let config = SaemConfig::new()
        .n_chains(2)
        .burn_in(1)
        .k1_iterations(4)
        .k2_iterations(6)
        .saemix_mcmc([2, 2, 0, 0]);
    let mut state = SaemState::from_problem(model, &config).unwrap();
    state.cycle = first - 1;
    assert_eq!(state.proposal_step_sizes, [0.5, 0.5]);
    TAPE.set(Some(Tape {
        draws: keyed_rows(draws),
        expected: keyed_rows(proposals),
        current: None,
    }));
    let _guard = ReplayGuard;
    let mut updates = csv::Reader::from_reader(updates.as_bytes());
    let mut rows = updates.deserialize::<(usize, f64, f64, f64, f64, f64, f64, f64)>();
    for cycle in first..first + 6 {
        let (k, mu1, mu2, var1, var2, sigma, step1, step2) = rows.next().unwrap().unwrap();
        assert_eq!(k, cycle);
        state.step().unwrap();
        assert_eq!(state.cycle, cycle);
        let diagnostics = &state
            .cycle_diagnostics
            .last()
            .unwrap()
            .mcmc_kernel_diagnostics;
        assert_eq!(diagnostics[0].proposals, 8);
        assert_eq!(diagnostics[1].proposals, 16);
        check(state.population_parameters[0].ln(), mu1, "log mean 1", k);
        check(state.population_parameters[1].ln(), mu2, "log mean 2", k);
        check(state.omega[[0, 0]], var1, "variance 1", k);
        check(state.omega[[1, 1]], var2, "variance 2", k);
        check(state.residual_sigmas[0], sigma, "residual SD", k);
        check(state.proposal_step_sizes[0], step1, "proposal SD 1", k);
        check(state.proposal_step_sizes[1], step2, "proposal SD 2", k);
    }
    assert!(rows.next().is_none());
    TAPE.with_borrow(|slot| {
        let tape = slot.as_ref().unwrap();
        assert!(tape.current.is_none());
        assert!(tape.draws.is_empty());
        assert!(tape.expected.is_empty());
    });
}
