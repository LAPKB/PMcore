# Deterministic SAEM transition checks

Run `cargo test --lib saemix_keyed_replay` from the crate root. Rust includes two sets of three CSV files at compile time. CI needs no R installation, extra dependencies or network service for the reference calculation.

## What this covers

The two subjects have observations (1, 2) and (3, 4), each at times 1 and 2. The model predicts `exp(phi1) + time * exp(phi2)` with constant Gaussian error. Both population log means start at zero, Ω starts as the identity, the initial residual SD is 1 and both proposal SDs start at 0.5. Both engines start with zero latent offsets for two chains per subject.

The smoothing replay starts directly at cycle 5, with six smoothing gains from 1 through 1/6. A second smoothing update with a changing mean distinguishes centering the smoothed raw second moment from smoothing the within-cycle variances. Every cycle includes two prior-independence proposals and two coordinate sweeps per subject and chain. The explicit kernel counts are `[2, 2, 0, 0]`.

The second replay (files prefixed with `phase_`) starts at cycle 1. During pure burn-in R retains a running second moment with gain 0.1 and leaves the population unchanged. In cycles 2 to 4, R derives the centered moment from its own chains and applies the same gain as PMcore. The residual update still uses the saemix cooling rule at cycle 2. At cycles 5 and 6 the reference uses the unmodified saemix M-step with gains 1 and 1/2. This tests PMcore’s policy against an independent R calculation. Stock saemix randomizes the initial effects and constrains variance shrinkage during early iterations.

Each set uses the same columns.

- **draws.csv** provides the innovations keyed by subject, chain, component, sweep, cycle and kernel. The prior proposal uses component 0 and two standard normals. A coordinate proposal uses component 1 or 2 and a single normal. Each row has an independent uniform draw.
- **R_proposals.csv** records both latent vectors, the log acceptance ratio and the decision for each of the 144 proposals. Keys remove the dependence on evaluation order between subjects and chains.
- **R_updates.csv** records population log means, diagonal variances, residual SD and adaptive proposal SDs after each cycle.

Each Rust test uses the real SAEM runner, with test-only random draws scoped to the current thread. It checks every decision exactly and compares floating-point values within `1e-10 * (1 + abs(reference))`. The tests exclude random initialization, other kernels, covariates, repeated occasions, correlated random effects and other residual models.

## Reference provenance

[reference.R](reference.R) generated these files under R 4.5.1 and saemix 3.4 with seeds 72041 and 72042 and the default Mersenne-Twister, Inversion and Rejection settings. It supplies keyed normal and uniform draws to a local copy of the installed E-step and calls the installed M-step. It resets the automatic small-sample chain count to two and checks that there are four subject-chain rows. It leaves the installed package unchanged.

To regenerate in a fresh directory, run the following from the crate root. Only regeneration requires R and saemix 3.4.

```sh
dir=$(mktemp -d)
Rscript --vanilla tests/fixtures/saem_replay/reference.R "$dir"
for file in draws.csv R_proposals.csv R_updates.csv phase_draws.csv phase_R_proposals.csv phase_R_updates.csv
do
  diff -u "tests/fixtures/saem_replay/$file" "$dir/$file"
done
```

On another platform, inspect any differences for floating-point rounding before replacing reference data. To reuse a fixed set of innovations across R versions, place the existing `draws.csv` and `phase_draws.csv` in the output directory before running the script.
