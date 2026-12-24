# Regional likelihoods

To check a fit, call `let bound = fit.certify()?;` on the result of NPAG, NPOD or CNPO. When available, `bound.gap_upper` gives the most the total log likelihood could still improve over the fitted population. The check leaves the fit unchanged.

Use `pmcore::regions` directly to inspect individual log likelihoods over a parameter range. The [example](../examples/regions.rs) shows both operations for two subjects after a single IV dose.

```sh
cargo run --example regions
```

## One model, one operation

Declare the model with the usual `ode!` or `analytical!` macro. For a model with parameters `[ke, v]`, pass one closed interval per parameter in declaration order. Equal endpoints fix a parameter.

```rust
use pmcore::regions::{Integration, RegionalModel};

let model = RegionalModel::from_equation(&equation, &data, &assays, Integration::default())?;
let region = model.enclose(&[(0.20, 0.30), (9., 11.)])?;
let point = model.enclose(&[(0.25, 0.25), (10., 10.)])?;

for (subject, (lower, upper)) in data.iter().zip(region.log_likelihoods()) {
    println!("{} [{lower}, {upper}]", subject.id());
}
```

Each interval covers the subject’s entire record, including censored observations. All observations share the same parameter vector. At a single point the interval still accounts for numerical error. To bound the possible gain over a fitted population, use [`fit.certify()`](cnpo.md).

## Inputs and defaults

- `model.parameters()` gives the required order. Use fixed assay errors.
- `Integration::default()` uses Taylor order 8, a local remainder target of `1e-12` and at most 8,192 step attempts per subject. To change one value, pass `Integration { max_attempts: 16_384, ..Default::default() }`. The target controls the time step. Parameter variation can give much wider intervals.
- With DSL text, use `RegionalModel::new(source, &data, &assays, config)`. Pass a compiled ODE or analytical equation to `from_equation`.
- Supported declarations include arithmetic on named inputs, immutable ODE locals and dose lags. A Rust helper can still run in the native simulator even if its equations cannot be recovered for regional evaluation.

## Interpreting errors

`RegionError::Invalid` indicates an input or arithmetic problem. `Unsupported` means the evaluator cannot represent the model. `Unresolved` means it could not establish a bound for this region. A fitted lag that changes the order of events can cause this. Try smaller regions or keep the uncertainty. Omitting an unresolved region can invalidate a global bound.

The bounds apply to the real equations with the supplied binary64 inputs. A native solver can round differently. Use one recorded time for coincident events. A sample at the time of a bolus precedes delivery.

## Arithmetic

The default build includes the evaluator. It uses binary64 interval arithmetic and the Rust port of CORE-MATH. Keep IEEE round-to-nearest and gradual underflow enabled on each worker. Avoid fast-math.
