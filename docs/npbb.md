# Nonparametric Branch and Bound

NPBB maximizes total log likelihood over distributions on a bounded parameter space. Enable the `npbb` feature to use it through the ordinary PMcore fitting API. Install the [pharmsol arithmetic dependencies](https://github.com/LAPKB/pharmsol/blob/5b7bffaa9f8e1660a96da0b9cbf66fcb58c87e3a/REGIONS.md#build) first.

```sh
cargo run --release --features npbb --example npbb
cargo test --features npbb,dsl --test npbb
```

## Fit a population

Use [`npbb::ode_with_source!`](../examples/npbb.rs) or a supported deterministic ODE or analytical DSL model. Enable `dsl` to compile text at runtime. Supply fixed assay factors and a bounded starting grid with the equation’s parameter names in declaration order. The grid bounds define the search domain.

```rust
use pmcore::prelude::*;

let problem = EstimationProblem::nonparametric(equation, data, grid, assays)?;
let fit = problem.fit_with(NonParametricAlgorithm::npbb())?;
println!("Total LL {}", -0.5 * fit.objf());
println!("Support points {}", fit.get_theta().nspp());
println!("Stopped after {} cycles with {:?}", fit.cycles(), fit.status());
```

The default search refines support points, refits population weights and checks the returned likelihood. It skips subdivision. The same configuration works with `fit_controller` and `fit_with_observer`.

| Goal | API | Effect |
| --- | --- | --- |
| Fit with defaults | `NonParametricAlgorithm::npbb()` | Check the fitted likelihood |
| Explore after a plateau | `problem.fit_with(NpbbConfig::new().adaptive(true))?` | Use groups of patients to find new starting locations |
| Combine existing NPBB fits | `a.pool(&[&b, &c])?` | Reweight their support points without running another search |
| Use regional proposals | `problem.fit_with(NpbbConfig::new().branching(true))?` | Spend extra work during search, potentially changing the fit |
| Bound the remaining gain | `fit.certify()?` | Check the fixed population without changing it |
| Use a native callback | `problem.fit_with(NpbbConfig::new().numerical(true))?` | Fit with the equation’s configured solver and numerical derivatives |

Choose one fitting call per problem. `fit.npbb_work()` gives simulation and search counters for either evaluator. `fit.npbb()` gives the regional fit and its evidence when available.

### Adaptive exploration

When ordinary exchanges stall, each occupied point identifies a group of patients it helps explain. The solver tries other starting locations for that group. It evaluates a candidate on the whole cohort and refits the population weights before accepting a change.

This option uses fast ODE sensitivities. It skips moving event calendars, fewer than two occupied points and models outside 4–64 parameters. Analytical, directed-only and numerical fits reject this option. Adaptive exploration and branching are independent and both default to off.

### Reuse completed fits

If you already fitted the same problem from several grids, you can refit the weights on the combined support points. For three completed NPBB results named `a`, `b` and `c`, use

```rust
let pool = a.pool(&[&b, &c])?;
println!("Pooled log likelihood interval {:?}", pool.likelihood_interval);
let theta = pool.get_theta().clone();
let weights = pool.weights().clone();
```

Each input needs regional NPBB evidence for the same model, observations, domain, fixed assay and integration settings. Pooling replays occupied locations, leaves all inputs unchanged and adds no locations. `pool.reweighted` requires a verified gain over every input. Otherwise the result retains the input with the highest verified lower endpoint. `pool.finite_upper` bounds mixtures on this finite union only.

To continue searching from a fitted population, use its rows and weights together. A zero weight offers an additional location. Use `with_weights` last. Regional fits check the starting likelihood by replay. Native fits protect only their numerical score.

```rust
let problem = EstimationProblem::nonparametric(equation, data, theta, assays)?;
let continued = problem.fit_with(NpbbConfig::new().with_weights(weights))?;
```

For fast ODE proposals, `trust_region(true)` also tests partial joint moves. The separate `polish(seed)` option tries extra patient restarts after a plateau. Both use the configured location allowance. Neither requires subdivision.

### Native callbacks

For models such as [Drusano](../examples/npbb_drusano.rs), use the native option with fixed error factors. Configure the solver and tolerances on the equation. This mode cannot branch or supply a validated likelihood interval. A separate certificate needs an equation with supported source, which opaque callbacks lack.

```sh
cargo run --release --features npbb --example npbb_drusano
```

## Read a bound

You can check the final population from NPAG, NPOD or NPBB with the same call. The equation must retain a supported model declaration and the assay must be fixed. The lower endpoint comes from evaluating the returned support points with their fitted weights. The check leaves the fit unchanged.

```rust
let proof = fit.certify()?;
println!("Log likelihood interval {:?}", proof.likelihood_interval);
println!("Global upper bound {:?}", proof.global_upper);
println!("Possible gain at most {:?}", proof.gap_upper);
println!("Tolerance proved {}", proof.is_certified());
```

`NoImprovement` means the search stopped at a plateau. A plateau or an evaluation limit does not establish a global optimum. `certify()` targets 0.001 total natural log-likelihood units. A finite `global_upper` is an upper bound and may be unattainable. `gap_upper = None` means no finite global gap was established. Use `certify_with(npbb::OdeOptions { tolerance: 0.01, ..Default::default() })` to run a fresh check with another tolerance.

For private replay, `fit.npbb().unwrap().snapshot()?` on a regional fit records its original population and witness. Keep any later `proof.witness()` separately. Replay needs the same model, observations, domain and assay. Snapshots and witnesses can contain subject-level quantities.

Exact replay also checks the bits of the original upper bound. Keep the original software versions to reproduce it. After a verifier update, use `saved.with_new_verification(&model, domain, options)?` for a fresh bound on the same population. Keep both records if you need to compare them.
