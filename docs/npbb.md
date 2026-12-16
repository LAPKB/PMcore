# Nonparametric Branch and Bound

NPBB maximizes total log likelihood over distributions on a bounded parameter space. Enable the `npbb` feature to use it through the ordinary PMcore fitting API. Install the [pharmsol arithmetic dependencies](https://github.com/LAPKB/pharmsol/blob/2fceb656c91952e788062f6125bed3dd77b9648a/REGIONS.md#build) first.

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
| Use regional proposals | `problem.fit_with(NpbbConfig::new().branching(true))?` | Spend extra work during search, potentially changing the fit |
| Bound the remaining gain | `fit.certify()?` | Check the fixed population without changing it |
| Use a native callback | `problem.fit_with(NpbbConfig::new().numerical(true))?` | Fit with the equation’s configured solver and numerical derivatives |

Choose one fitting call per problem. `fit.npbb_work()` gives simulation and search counters for either evaluator. `fit.npbb()` gives the regional fit and its evidence when available.

### Native callbacks

For models such as [Drusano](../examples/npbb_drusano.rs), use the native option with fixed error factors. Configure the solver and tolerances on the equation. This mode cannot branch or supply a validated likelihood interval. A separate certificate needs an equation with supported source, which opaque callbacks lack.

```sh
cargo run --release --features npbb --example npbb_drusano
```

## Read a bound

```rust
let proof = fit.certify()?;
println!("Log likelihood interval {:?}", proof.likelihood_interval);
println!("Possible gain at most {:?}", proof.gap_upper);
println!("Tolerance proved {}", proof.is_certified());
```

`NoImprovement` means the search stopped at a plateau. A plateau or an evaluation limit does not establish a global optimum. `certify()` targets 0.001 total natural log-likelihood units. A finite `global_upper` is an upper bound and may be unattainable. `gap_upper = None` means no finite global gap was established. Use `certify_with(npbb::OdeOptions { tolerance: 0.01, ..Default::default() })` to run a fresh check with another tolerance.

For private replay, `fit.npbb().unwrap().snapshot()?` on a regional fit records its original population and witness. Keep any later `proof.witness()` separately. Replay needs the same model, observations, domain and assay. Snapshots and witnesses can contain subject-level quantities.
