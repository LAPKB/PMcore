# Likelihood bounds for nonparametric population models

This branch is a frozen research archive. It contains the source, fitted population distributions and aggregate comparisons needed to inspect the calculations. Individual patient records must be obtained separately. Both crates in this archive have publication disabled.

## Where to look

| Calculation | Entry point |
| --- | --- |
| Log likelihood of a fixed population | [Subject likelihoods and interval endpoints](src/lib.rs) |
| One- and two-parameter examples with known maxima | [One parameter](src/bin/one.rs), [two parameters](src/bin/two.rs), [reference calculation](src/bin/check.rs) |
| Six-parameter infusion example | [Synthetic control](src/bin/infusion.rs) |
| Neonatal phenobarbital | [Model and calculations](src/bin/phenobarbital.rs) |
| Sparse and full remifentanil | [Remifentanil driver](src/bin/remi.rs), [joint calculation](engine/pmcore/src/algorithms/nonparametric/npbb/engine/physical), [pairwise calculation](engine/pmcore/src/algorithms/nonparametric/npbb/engine/ode/cone.rs) |
| Phenytoin and warfarin | [Clinical driver](src/bin/clinical.rs), [linked projection](engine/pmcore/src/algorithms/nonparametric/npbb/engine/ode/relax.rs) |

## Run the checks

Use a POSIX shell, stable Rust, a C11 compiler, pkg-config, GMP and thread-safe MPFR 4.1 or later. The reference environment used Rust 1.97.1, GMP 6.3.0 and MPFR 4.2.2. To build all drivers and run the synthetic and aggregate checks without patient records, run

```sh
sh reproduce.sh controls
```

For neonatal phenobarbital and remifentanil, install R with nlme 3.1-168. These commands read the source records from that package. The neonatal calculation divides the original dose amount by birth weight once.

```sh
sh reproduce.sh neonatal
sh reproduce.sh remifentanil
```

The two remaining calculations require the exact analysis CSV files identified by the hashes in [designs.json](evidence/designs.json). The [data sources](evidence/provenance.csv) describe their origins. For phenytoin, the TIME column holds steady-state concentration and OUT holds daily dose. For warfarin, [warfarin.R](warfarin.R) converts the source R data file. Both drivers recompute the upper bound. The warfarin projection can take substantial time.

```sh
cargo build --release --locked --bins
target/release/clinical phenytoin /path/to/phenytoin.csv
Rscript --vanilla warfarin.R /path/to/warfarin.rda > /path/to/warfarin.csv
target/release/clinical warfarin /path/to/warfarin.csv
```

The table checks use archived aggregate quantities. Only the clinical drivers reevaluate fitted populations against the original records. An archived population specifies support points and weights, with no individual assignments.

## Source versions

The [PMcore source](engine/pmcore/src) is based on revision `5fb83400df26a781c5f67935e9d71232cb121af7` with [the verification changes](verification.patch) already applied. The study pins [pharmsol at 8062f8b8](https://github.com/LAPKB/pharmsol/tree/8062f8b802e5e7f0bd4a2f9060eafe40b28bb4ab). Cargo resolves the dependency from that commit. [SHA256SUMS](SHA256SUMS) lists the files in this archive. The [main branch](https://github.com/LAPKB/PMcore/tree/main) contains the library for general use.
