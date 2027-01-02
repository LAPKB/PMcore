# pmcore-numerics

This internal companion crate implements closed binary64 intervals, affine
and second-order enclosures, validated Taylor integration, collocation
error transport and upper bounds for quadratic forms on boxes. It depends
only on the pinned Rust port of CORE-MATH.

The caller checks `rounding_supported()` on each worker and keeps the
floating-point environment fixed. Pass well-formed coefficient arrays,
topologically ordered tapes and valid smooth segments. A Taylor field must
enclose the right-hand side and all requested normalized time coefficients.
For a parameter box, the caller also encloses the nonlinear remainder of
each accepted collocation step. A failed enclosure leaves work unresolved.

PMcore supplies the model, event ordering, observation and error semantics,
shared work budgets and retry policy. It combines enclosures into likelihood
and price bounds and determines whether the full domain is certified.

From the workspace root, run `cargo test -p pmcore-numerics` for the
standalone kernels and `cargo test --workspace --all-features` for both
crates and the PMcore integration tests.
