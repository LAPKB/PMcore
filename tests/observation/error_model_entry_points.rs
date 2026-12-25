//! Every way of scoring a subject against assay error models applies the same
//! up-front label check and gives the same likelihood.
//!
//! PMcore looks error models up by output label. An error model for a
//! label the equation does not declare is rejected before simulating, on every
//! entry point and for every backend, so a typo cannot silently drop an
//! output's error model.

use ndarray::Array2;
use pharmsol::prelude::*;
use pmcore::{
    likelihood::{log_likelihood_matrix, log_likelihood_subject, predict_and_score},
    observation::{Coefficient, ObservationError, ObservationModel, ObservationModels},
};

/// One-compartment IV model data: an infusion on `iv`, two `cp` observations.
fn subject() -> Subject {
    Subject::builder("1")
        .infusion(0.0, 100.0, "iv", 1.0)
        .observation(1.0, 4.0, "cp")
        .observation(2.0, 3.5, "cp")
        .build()
}

const PARAMETERS: [(&str, f64); 2] = [("ke", 0.2), ("v", 20.0)];

fn cp_error_models() -> ObservationModels {
    ObservationModels::new()
        .add(
            "cp",
            ObservationModel::AssayAdditive {
                poly: ErrorPoly::new(1.0, 0.1, 0.0, 0.0),
                lambda: Coefficient::Estimate(0.5),
            },
        )
        .expect("cp error model")
}

fn undeclared_error_models() -> ObservationModels {
    ObservationModels::new()
        .add(
            "concentration",
            ObservationModel::AssayAdditive {
                poly: ErrorPoly::new(1.0, 0.1, 0.0, 0.0),
                lambda: Coefficient::Estimate(0.5),
            },
        )
        .expect("concentration error model")
}

fn assert_unknown_label<T: std::fmt::Debug>(
    entry_point: &str,
    result: Result<T, ObservationError>,
    label: &str,
) {
    match result {
        Err(ObservationError::Simulation(PharmsolError::UnknownOutputLabel {
            label: found,
            ..
        })) if found == label => {}
        other => panic!("{entry_point}: expected UnknownOutputLabel(`{label}`), got {other:?}"),
    }
}

/// Score the same subject through each public entry point and check that they
/// agree, then check that each one rejects an undeclared label.
fn assert_entry_points_agree(
    name: &str,
    equation: &impl Equation,
    parameters: Parameters,
) -> anyhow::Result<()> {
    let subject = subject();
    let data = Data::new(vec![subject.clone()]);
    let support_points =
        Array2::from_shape_vec((1, 2), parameters.as_slice().to_vec()).expect("one support point");
    let models = cp_error_models();
    let ll = log_likelihood_subject(equation, &subject, &parameters, &models)?;
    assert!(ll.is_finite(), "{name}: {ll}");
    let (_, retained) = predict_and_score(equation, &subject, &parameters, &models)?;
    assert_eq!(retained, ll);
    let matrix = log_likelihood_matrix(equation, &data, &support_points, &models, false)?;
    assert_eq!(matrix[[0, 0]], ll);
    let undeclared = undeclared_error_models();
    assert_unknown_label(
        name,
        log_likelihood_subject(equation, &subject, &parameters, &undeclared),
        "concentration",
    );
    assert_unknown_label(
        name,
        predict_and_score(equation, &subject, &parameters, &undeclared).map(|(_, ll)| ll),
        "concentration",
    );
    assert_unknown_label(
        name,
        log_likelihood_matrix(equation, &data, &support_points, &undeclared, false),
        "concentration",
    );
    equation.predict(&subject, &parameters)?;
    Ok(())
}

fn one_cpt_ode() -> equation::ODE {
    ode! {
        name: "one_cpt_ode",
        params: [ke, v],
        states: [central],
        outputs: [cp],
        diffeq: |x, _t, dx| {
            dx[central] = infusion[iv] - ke * x[central];
        },
        out: |x, _t, y| {
            y[cp] = x[central] / v;
        },
    }
}

fn one_cpt_analytical() -> equation::Analytical {
    analytical! {
        name: "one_cpt_analytical",
        params: [ke, v],
        states: [central],
        outputs: [cp],
        routes: [
            infusion(iv) -> central,
        ],
        structure: one_compartment,
        out: |x, _t, y| {
            y[cp] = x[central] / v;
        },
    }
}

#[test]
fn handwritten_ode_entry_points_agree_and_check_labels() -> anyhow::Result<()> {
    {
        let model = one_cpt_ode();
        let parameters = Parameters::with_model(&model, PARAMETERS).expect("valid parameters");
        assert_entry_points_agree("ODE", &model, parameters)
    }
}

#[test]
fn analytical_entry_points_agree_and_check_labels() -> anyhow::Result<()> {
    {
        let model = one_cpt_analytical();
        let parameters = Parameters::with_model(&model, PARAMETERS).expect("valid parameters");
        assert_entry_points_agree("Analytical", &model, parameters)
    }
}

/// A handwritten equation without metadata declares no output names. Its
/// outputs are labeled by position number, and only labels for outputs the
/// equation has are accepted.
#[test]
fn equations_without_metadata_accept_only_existing_output_numbers() -> anyhow::Result<()> {
    let ode = equation::ODE::new(
        |x, p, _t, dx, _b, rateiv, _cov| {
            dx[0] = rateiv[0] - p[0] * x[0];
        },
        |_p, _t, _cov| lag! {},
        |_p, _t, _cov| fa! {},
        |_p, _t, _cov, _x| {},
        |x, p, _t, _cov, y| {
            y[0] = x[0] / p[1];
        },
    )
    .with_nstates(1)
    .with_ndrugs(1)
    .with_nout(1);
    let subject = Subject::builder("1")
        .infusion(0.0, 100.0, 0, 1.0)
        .observation(1.0, 4.0, 0)
        .build();
    let parameters = [0.2, 20.0];
    let error_model = ObservationModel::AssayAdditive {
        poly: ErrorPoly::new(1.0, 0.1, 0.0, 0.0),
        lambda: Coefficient::Estimate(0.5),
    };

    let by_position = ObservationModels::new().add(0, error_model)?;
    assert!(log_likelihood_subject(&ode, &subject, &parameters, &by_position)?.is_finite());

    // There is no second output, and an equation without metadata has no names.
    for label in ["1", "cp"] {
        let observation_models = ObservationModels::new().add(label, error_model)?;
        assert_unknown_label(
            &format!("label `{label}`"),
            log_likelihood_subject(&ode, &subject, &parameters, &observation_models),
            label,
        );
    }
    Ok(())
}

#[cfg(feature = "dsl")]
mod dsl {
    use super::*;
    use pharmsol::dsl::{compile_module_source_to_runtime, CompiledRuntimeModel};

    fn compile(source: &str, name: &str) -> CompiledRuntimeModel {
        compile_module_source_to_runtime(source, Some(name), |_, _| {})
            .unwrap_or_else(|error| panic!("{name} compiles: {error}"))
    }

    const ODE_SOURCE: &str = r#"
name = one_cpt_ode
kind = ode

params = ke, v
states = central
outputs = cp

dx(central) = infusion(iv) - ke * central
out(cp) = central / v ~ continuous()
"#;

    const ANALYTICAL_SOURCE: &str = r#"
name = one_cpt_analytical
kind = analytical

params = ke, v
states = central
outputs = cp

infusion(iv) -> central

structure = one_compartment

out(cp) = central / v ~ continuous()
"#;

    #[test]
    fn dsl_ode_entry_points_agree_and_check_labels() -> anyhow::Result<()> {
        let CompiledRuntimeModel::Ode(model) = compile(ODE_SOURCE, "one_cpt_ode") else {
            panic!("expected an ODE model");
        };
        let parameters = Parameters::with_model(&model, PARAMETERS).expect("valid parameters");
        assert_entry_points_agree("DSL ODE", &model, parameters)
    }

    #[test]
    fn dsl_analytical_entry_points_agree_and_check_labels() -> anyhow::Result<()> {
        let CompiledRuntimeModel::Analytical(model) =
            compile(ANALYTICAL_SOURCE, "one_cpt_analytical")
        else {
            panic!("expected an analytical model");
        };
        let parameters = Parameters::with_model(&model, PARAMETERS).expect("valid parameters");
        assert_entry_points_agree("DSL analytical", &model, parameters)
    }
}
