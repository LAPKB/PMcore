# pmcore-algorithms

Experimental estimators use PMcore’s models, observation errors and fitting interface. The crate currently provides [CNPO](../docs/cnpo.md).

Use both packages from the same Git revision. For a local checkout named `PMcore` next to your application, add these dependencies.

```toml
[dependencies]
pmcore = { path = "../PMcore" }
pmcore-algorithms = { path = "../PMcore/pmcore-algorithms" }
```

```rust
use pmcore::prelude::*;
use pmcore_algorithms::CNPO;

let fit = problem.fit_with(CNPO::new())?;
```

The dependency enables PMcore’s `experimental` integration code automatically. Leave out `pmcore-algorithms` to use only PMcore. [Post-fit likelihood bounds](../docs/regions.md) work in either case.

Run the [example](examples/cnpo.rs) from the workspace root with `cargo run -p pmcore-algorithms --release --example cnpo`.
