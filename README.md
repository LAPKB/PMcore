# PMcore

[![Build](https://github.com/LAPKB/PMcore/actions/workflows/rust.yml/badge.svg)](https://github.com/LAPKB/PMcore/actions/workflows/rust.yml)
[![Documentation](https://github.com/LAPKB/PMcore/actions/workflows/docs.yml/badge.svg)](https://lapkb.github.io/PMcore/pmcore/)
[![Security Audit](https://github.com/LAPKB/PMcore/actions/workflows/security_audit.yml/badge.svg)](https://github.com/LAPKB/PMcore/actions/workflows/security_audit.yml)
[![crates.io](https://img.shields.io/crates/v/pmcore.svg)](https://crates.io/crates/pmcore)

Rust library with the building blocks to create and implement new non-parametric algorithms for population pharmacokinetic modelling and their integration with [Pmetrics](https://github.com/LAPKB/Pmetrics).

## Implemented functionality

- Solver for ODE-based population pharmacokinetic models
- Supports the Pmetrics data format for seamless integration
- Covariate support, carry-forward or linear interpolation
- Option to cache results for improved speed
- Powerful simulation engine
- Bestdose module for dose optimization

## Available algorithms

This project aims to implement several algorithms for non-parametric population pharmacokinetic modelling.

- [x] Non Parametric Adaptive Grid (NPAG)
  - [Yamada et al (2021)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7823953/)
  - [Neely et al (2012)](https://pubmed.ncbi.nlm.nih.gov/22722776/)
- [x] Non Parametric Optimal Design (NPOD)
  - [Otalvaro et al (2023)](https://pubmed.ncbi.nlm.nih.gov/36478350/)
  - [Leary et al (2003)](https://www.page-meeting.org/default.asp?abstract=421)
- [x] Maximum a posteriori reweighting (NPMAP)
- [x] Non-collapsing NPAG (NCNPAG)
- [ ] Non Parametric Simulated Annealing (NPSA)
  - [Chen et al (2023)](https://arxiv.org/abs/2301.12656)

With fixed assays and a supported model, `fit.certify()?` bounds the possible gain in log likelihood after NPAG or NPOD. See [regional likelihoods](docs/regions.md) and the [runnable example](examples/regions.rs).

In the future we also aim to support parametric algorithms, such as the Iterative 2-Stage Bayesian (IT2B)

You can also write your own algorithm in Rust and use it like the built-in ones. See [`examples/custom_algorithm.rs`](examples/custom_algorithm.rs).


## Observation models

pharmsol simulates the model. PMcore uses `ObservationModels` to score the
predictions, including censored measurements. The same declaration works for
a single subject, a parameter grid and a population fit. See the [complete
example](src/observation/mod.rs) and [migration guide](docs/observations.md).

## Examples

Look at the examples in the `examples` folder to see how to use this library. The examples cover a variety of scenarios.

You may run them with the following command, e.g.

```
cargo run --example bimodal_ke --release
```

## Numerical workspace

[pmcore-numerics](crates/pmcore-numerics) contains the interval, integration
and quadratic bound kernels. Applications continue to depend on `pmcore`.
Cargo resolves the companion from the same checkout for path and Git builds.
Run `cargo test --workspace` and `cargo test --workspace --all-features`
to exercise both crates.

For a registry release, make the required pharmsol APIs and the matching
version of the numerical crate available first. The regional API currently
uses an exact Git revision.

## Documentation

For more information on how to use this crate, please review the [documentation](https://lapkb.github.io/PMcore/)
