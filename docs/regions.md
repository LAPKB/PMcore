# Regional likelihoods

Use `pmcore::regions` to bound each subject’s log likelihood over a range of parameter values. The [runnable example](../examples/regions.rs) uses a single IV dose and two subjects.

```sh
cargo run --features cnpo --example regions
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

## Build

This feature needs a C11 compiler, GMP and thread-safe MPFR 4.1 or later with thread-local storage. Default builds and `dsl` alone have no such requirement.

- On Debian or Ubuntu, install `build-essential pkg-config libmpfr-dev libgmp-dev`.
- On macOS, install the Command Line Tools and run `brew install pkgconf mpfr gmp`.
- On Windows x64 with MSVC, set `VCPKG_ROOT` to your vcpkg installation and run `vcpkg install mpfr:x64-windows-static-md` with the default Rust C runtime. Set `VCPKGRS_TRIPLET=x64-windows-static-md` if needed.

Outside MSVC, set `PKG_CONFIG_PATH` if MPFR or GMP is outside the `pkg-config` search path. Keep IEEE round-to-nearest and gradual underflow enabled on each worker. Avoid fast-math.
