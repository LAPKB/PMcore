# Certifiable Nonparametric Optimization

CNPO maximizes total log likelihood over distributions on a bounded parameter space. Use the ordinary PMcore fitting API.

```sh
cargo run --release --example cnpo
cargo test --features dsl --test cnpo
```

## Fit a population

Declare the model once with [`ode!`](../examples/cnpo.rs), `analytical!` or the pharmsol DSL. PMcore retains the equations needed for [regional bounds](regions.md) on supported models. Enable `dsl` to compile text at runtime. Supply fixed assay factors and a bounded starting grid with the equation’s parameter names in declaration order. The grid bounds define the search domain.

```rust
use pmcore::prelude::*;

let problem = EstimationProblem::nonparametric(equation, data, grid, assays)?;
let fit = problem.fit_with(CNPO::new())?;
println!("Total LL {}", -0.5 * fit.objf());
println!("Support points {}", fit.theta().nspp());
println!("Stopped after {} cycles with {:?}", fit.cycles(), fit.stop_reason());
```

The default search refines support points, refits population weights and checks the returned likelihood. It skips subdivision. Use `problem.fit_controller(CNPO::new())?` to inspect each cycle with `step()` or stop at a condition with `run_until()`.

| Goal | API | Effect |
| --- | --- | --- |
| Fit with defaults | `CNPO::new()` | Check the fitted likelihood |
| Explore after a plateau | `problem.fit_with(CNPO::new().adaptive(true))?` | Use groups of patients to find new starting locations |
| Combine existing CNPO fits | `a.pool(&[&b, &c])?` | Reweight their support points without running another search |
| Use regional proposals | `problem.fit_with(CNPO::new().branching(true))?` | Spend extra work during search, potentially changing the fit |
| Bound the remaining gain | `fit.certify()?` | Check the fixed population without changing it |
| Use a native callback | `problem.fit_with(CNPO::new().numerical(true))?` | Fit with the equation’s configured solver and numerical derivatives |

Choose one fitting call per problem. `fit.cnpo_work()` gives simulation and search counters for either evaluator. `fit.cnpo()` gives the regional fit and its evidence when available.

Branching is off by default. To set a smaller search budget, use `let mut config = CNPO::new().branching(true);` and set `config.verification.max_boxes` and `config.verification.max_patches` before calling `fit_with(config)`. These limits apply during fitting. The optional `fit.certify()` uses its own limits.

### Adaptive exploration

When ordinary exchanges stall, each occupied point identifies a group of patients it helps explain. The solver tries other starting locations for that group. It evaluates a candidate on the whole cohort and refits the population weights before accepting a change.

The adaptive step uses derivatives calculated from the ODE. Different subjects can have different, irregular schedules. Dose and observation times must stay fixed as the parameters change. A constant lag is allowed. A fitted lag can move a dose, so CNPO skips the adaptive step in that case.

The current implementation attempts this step only for 4–64 fitted parameters, at least two occupied points and enough remaining cycles, local steps and trial locations. Otherwise the ordinary fit can finish without an adaptive trial. With seeded restarts off, `fit.cnpo_work().unwrap().restart_calls` counts the extra single-patient evaluations.

Analytical models, native callbacks fitted with `.numerical(true)` and directed-only fits reject `.adaptive(true)`. Both adaptive exploration and branching are off by default.

### Reuse completed fits

If you already fitted the same problem from several grids, you can refit the weights on the combined support points. For three completed CNPO results named `a`, `b` and `c`, use

```rust
let pool = a.pool(&[&b, &c])?;
println!("Pooled log likelihood interval {:?}", pool.likelihood_interval);
let theta = pool.theta().clone();
let weights = pool.weights().clone();
```

Each input needs regional CNPO evidence for the same model, observations, domain, fixed assay and integration settings. Pooling replays occupied locations, leaves all inputs unchanged and adds no locations. `pool.reweighted` requires a verified gain over every input. Otherwise the result retains the input with the highest verified lower endpoint. `pool.finite_upper` bounds mixtures on this finite union only.

To continue searching from a fitted population, use its rows and weights together. A zero weight offers an additional location. Use `with_weights` last. Regional fits check the starting likelihood by replay. Native fits protect only their numerical score.

```rust
let problem = EstimationProblem::nonparametric(equation, data, theta, assays)?;
let continued = problem.fit_with(CNPO::new().with_weights(weights))?;
```

For fast ODE proposals, `trust_region(true)` also tests partial joint moves. The separate `polish(seed)` option tries extra patient restarts after a plateau. Both use the configured location allowance. Neither requires subdivision.

### Native callbacks

For models such as [Drusano](../examples/cnpo_drusano.rs), use the native option with fixed error factors. Configure the solver and tolerances on the equation. This mode cannot branch or supply a validated likelihood interval. A separate certificate needs an equation with supported source, which opaque callbacks lack.

```sh
cargo run --release --example cnpo_drusano
```

## Read a bound

You can check the final population from NPAG, NPOD or CNPO with the same call. The equation must retain a supported model declaration and the assay must be fixed. The lower endpoint comes from evaluating the returned support points with their fitted weights. The check leaves the fit unchanged.

```rust
let proof = fit.certify()?;
println!("Log likelihood interval {:?}", proof.likelihood_interval);
println!("Global upper bound {:?}", proof.global_upper);
println!("Possible gain at most {:?}", proof.gap_upper);
println!("Tolerance proved {}", proof.is_certified());
```

`NoImprovement` means the search stopped at a plateau. A plateau or an evaluation limit does not establish a global optimum. `certify()` targets 0.001 total natural log-likelihood units. A finite `global_upper` is an upper bound and may be unattainable. `gap_upper = None` means no finite global gap was established. Use `certify_with(cnpo::OdeOptions { tolerance: 0.01, ..Default::default() })` to run a fresh check with another tolerance.

For private replay, `fit.cnpo().unwrap().snapshot()?` on a regional fit records its original population and witness. Keep any later `proof.witness()` separately. Replay needs the same model, observations, domain and assay. Snapshots and witnesses can contain subject-level quantities.

Exact replay also requires the same arithmetic. After a software change, recover the original sites and weights with `saved.population(&domain)?` and make a fresh check with `cnpo::certify_ode(&model, &theta, &weights, options)?`. Keep the original snapshot to reproduce the earlier result.

Exact replay also checks the bits of the original upper bound. Keep the original software versions to reproduce it. After a verifier update, use `saved.with_new_verification(&model, domain, options)?` for a fresh bound on the same population. Keep both records if you need to compare them.
