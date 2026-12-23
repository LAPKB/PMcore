# Observation models in PMcore

pharmsol computes trajectories. PMcore uses a statistical model for each observed output to evaluate a likelihood. The same `ObservationModels` value works for a single subject, a parameter grid and a population fit.

```rust
use pmcore::{likelihood, prelude::*};
use Coefficient::Fixed;

fn main() -> anyhow::Result<()> {
    let eq = analytical! {
        name: "decay", params: [ke, v], states: [central], outputs: [cp],
        routes: [bolus(iv) -> central],
        structure: one_compartment,
        out: |x, _t, y| { y[cp] = x[central] / v; },
    };
    let subject = Subject::builder("p1")
        .bolus(0., 100., "iv")
        .observation(1., 4.5, "cp")
        .build();
    let models = ObservationModels::new().add("cp", ObservationModel::AssayAdditive {
        poly: ErrorPoly::new(0.1, 0.02, 0., 0.),
        lambda: Fixed(0.2),
    })?;
    let (predictions, ll) = likelihood::predict_and_score(&eq, &subject, &[0.1, 20.], &models)?;
    assert!(ll.is_finite());
    assert_eq!(predictions.predictions().len(), 1);
    let bounds = ParameterSpace::bounded().add("ke", 0.05, 0.5).add("v", 10., 30.);
    let prior = Theta::sobol_with_seed(&bounds, 16, 42)?;
    let problem = EstimationProblem::nonparametric(eq, Data::new(vec![subject]), prior, models)?;
    let fit = problem.fit_with(NpagConfig::new().progress(false).max_cycles(3))?;
    assert!(fit.observation_models().get("cp").is_some());
    Ok(())
}
```

## Choosing the calculation

| Former pharmsol call | Current call |
| --- | --- |
| `eq.simulate(&subject, &p, None)` | `eq.predict(&subject, &p)` returns just the predictions |
| `eq.simulate(&subject, &p, Some(&errors))` | `likelihood::predict_and_score(&eq, &subject, &p, &models)` returns predictions and a **log** likelihood |
| `eq.log_likelihood(...)` | `likelihood::log_likelihood_subject(&eq, &subject, &p, &models)` |
| `predictions.log_likelihood(&errors)` | `models.log_likelihood(predictions.predictions())` for a deterministic trajectory |
| `log_likelihood_batch` | `likelihood::log_likelihood_batch(&eq, &data, &rows, &models)` uses one row per subject |
| `log_likelihood_matrix`, `log_psi`, `psi` | `likelihood::log_likelihood_matrix(&eq, &data, &sites, &models, progress)` returns logs with one column per site. The last argument still controls terminal progress |
| `ParameterOptimizer::optimize_point` | `pmcore::algorithms::nonparametric::npod::refine_point(&eq, &data, &models, &log_marginals, &point)` takes one **log** marginal likelihood per subject |
| `pharmsol::regions` | [`pmcore::regions`](regions.md) with PMcore’s `npbb` feature |

PMcore returns a `Result`. Invalid labels and simulation errors propagate to the caller. A valid observation with probability zero gives a log likelihood of negative infinity. Exponentiate only if a probability or density is needed.

For stochastic equations use the subject, batch, matrix or combined prediction and scoring functions. PMcore scores each particle cloud and supplies the weights for resampling. The returned columns record the particles before resampling. Averaging the particles before scoring changes the calculation. A custom pharmsol simulator that propagates particles must implement both `visit_predictions` and `predict_with`.

## Existing declarations

Import `AssayErrorModel`, `AssayErrorModels`, `ResidualErrorModel`, `ResidualErrorModels` and `Factor` from `pmcore::prelude`. `ObservationModels::try_from(&errors)?` converts either collection. Existing assay declarations still pass directly to nonparametric estimation. Read `fit.observation_models()` for all outputs. The legacy `fit.error_models()` accessor returns only the assay-compatible entries.

- Record-specific Pmetrics C0–C3 coefficients override the output polynomial. pharmsol preserves them as `ErrorPoly` together with the censoring flag. PMcore evaluates the polynomial at the recorded concentration or quantification limit.
- Residual models use the predicted value. `ResidualErrorModel::exponential` assumes the measurements and predictions are already log transformed. Use `ObservationModel::LogNormal` for untransformed concentrations.
- A missing measurement contributes zero to the log likelihood. Mark an output `ObservationModel::PredictOnly` to retain its predictions while excluding its measurements. An observed output with no declaration is an error.
- NPAG and NPOD can estimate assay factors. Nonparametric residual coefficients must be fixed. The regional NPBB calculation requires fixed assays.
