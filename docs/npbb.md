# Trying NPBB

Nonparametric Branch and Bound (NPBB) maximizes total natural log likelihood over distributions on a bounded parameter space. This experimental feature uses PMcore’s ordinary nonparametric controller. It currently accepts deterministic ODEs with a fixed assay and a source that pharmsol can enclose. A fit can finish with the optimality question still open.

## Run the synthetic example

Use stable Rust, a C compiler, pkg-config, GMP and MPFR ≥ 4.1 built with thread-local storage. The draft pins [pharmsol’s regional evaluator](https://github.com/LAPKB/pharmsol/blob/8062f8b802e5e7f0bd4a2f9060eafe40b28bb4ab/REGIONS.md) to a Git commit. Cargo needs network access on the first build. This pin affects all features in the draft. If importing pharmsol directly, use the same Git revision to avoid duplicate types. A published pharmsol release is required before publishing PMcore.

- macOS with Homebrew — `brew install pkg-config gmp mpfr`
- Ubuntu — `sudo apt-get install build-essential pkg-config libgmp-dev libmpfr-dev`
- Windows with MSVC — install `mpfr:x64-windows` with vcpkg and put pkg-config on PATH. Set `PKG_CONFIG_PATH` to the triplet’s `lib\pkgconfig` directory and add its `bin` directory to PATH.

From the PMcore checkout, run

```sh
cargo run --release --features npbb --example npbb
cargo test --features npbb --test npbb_pmcore
```

The [example](../examples/npbb.rs) fits clearance and volume to eight synthetic subjects after an IV dose. It starts with 64 Sobol locations, seed 42, then rechecks the fitted distribution and the upper bound. No external data are required.

## Fit another model

Use `npbb::ode_with_source!` as in the example, or compile a single ODE from DSL text with `--features npbb,dsl`. Pass the equation, data, bounded grid and fixed error models to the existing API.

```rust
use pmcore::prelude::*;

let problem = EstimationProblem::nonparametric(equation, data, grid, assays)?;
let result = problem.fit_with(NpbbConfig::new())?;
let fit = result.npbb().unwrap();
let ll = -0.5 * result.objf();
println!("LL {ll}, remaining gain at most {:?}", fit.bound().gap_upper);
```

The grid’s parameter names and order must match the equation. The parameter bounds define the entire search domain. Opaque closures, plain `ode!` without retained source, SDEs, analytical equations, freely estimated assay factors and unsupported model operations are outside this runner’s scope. A custom equation must supply a faithful source. The check applies to that source, its event semantics and the selected error model.

## Interpret the result

- `result.objf()` is −2 times the numerical log likelihood. Lower is better. The log likelihood itself is higher for a better fit.
- `fit.bound().likelihood_interval` encloses the returned distribution’s log likelihood. `global_upper` bounds the best possible log likelihood for this model and domain. That upper bound can be unattainable.
- `gap_upper` bounds the gain still possible. `None` means there is no finite global bound from this run. Only `OdeStop::Certified` establishes the requested tolerance. Check `fit.search_stop()` for why the search ended.
- Defaults allow 17 cycles, 6,000 new whole-cohort locations and 26 local steps. A verification attempt can use 128 regional integrations and 32,767 boxes. These are separate budgets. The target is 0.001 total log-likelihood units. `replay_only()` disables the global search and retains directed evaluation of the returned population.

### Comparing optimizers

PMcore predictions and chained algorithms use the ordinary pharmsol simulator. Rounding, integration error or nearly simultaneous lagged doses can change a raw score. To compare NPAG, NPOD and NPBB, evaluate every returned population with the **same** regional model, parameter box, cohort and assay. Use `npbb::certify_ode(&model, result.get_theta(), result.weights(), npbb::OdeOptions::replay_only())?` for each fit. Compare the resulting log-likelihood intervals. Overlapping intervals leave the ordering unresolved at that precision.

When chaining into NPBB, PMcore passes the previous locations. NPBB first refits their weights. Its `improvement_interval()` uses this reweighted starting distribution. To measure improvement over the original fit, replay that fit with its original weights.

## What happens in a cycle

1. Refine occupied locations and try new ones. Patient-specific searches can propose a location. Its contribution is assessed across the entire cohort and mixture weights are corrected together.
2. When local proposals stall or a limit is reached, attempt to cover the parameter domain. For subject $i$, let $k_i(\theta)$ denote the likelihood of their complete trajectory at one location. For positive references $r_i$, bound $B \ge \sup_\theta \sum_i k_i(\theta)/r_i$ by splitting regions. All subjects in this sum share the candidate location.
3. For any population $G$, the sum of its marginal likelihoods divided by their references is at most $B$, by integration. The arithmetic–geometric mean inequality therefore gives $\ell(G)\le \sum_i \log r_i+n\log(B/n)$. Assay peak limits can tighten the result. A promising location found during verification may seed another cycle.
4. Keep a verified feasible distribution at each cycle boundary. The best complete upper bound can come from a different cycle of the same fit. Recompute the gap for the returned law after any final compression.

Use `fit_controller` or `fit_with_observer` to inspect each cycle. The usual `write_json` and `write_outputs` reports omit the verification recipe. To keep it, call `serde_json::to_writer(writer, &fit.snapshot()?)?` with a private destination and restore it as `npbb::SavedOdeFit`. `fit.snapshot()?.recheck(...)` repeats the saved calculation using the original inputs. `with_new_verification(...)` changes the verification budget while holding the population fixed. Treat snapshots as sensitive because the verification recipe contains subject-level quantities.
