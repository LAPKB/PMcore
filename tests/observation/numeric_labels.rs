//! Numeric route and output labels are plain names.
//!
//! A model that declares output `1` is matched by data `OUTEQ=1`, by
//! `AssayErrorModels::new().add("1", ...)` and by
//! `ResidualErrorModels::new().add("1", ...)`, all by exact string match.
//! Numeric labels have no relationship to declaration order and are never
//! aliased to `input_<n>` / `outeq_<n>` or resolved by position.

use approx::assert_relative_eq;
use ndarray::Array2;
use pharmsol::prelude::*;
use pharmsol::PharmsolError;
use pmcore::{
    likelihood::{log_likelihood_batch, log_likelihood_subject},
    observation::{
        AssayErrorModel, AssayErrorModels, ObservationError, ObservationModels, ResidualErrorModel,
        ResidualErrorModels,
    },
};

const PMETRICS_HEADER: &str = "ID,EVID,TIME,DUR,DOSE,ADDL,II,INPUT,OUT,OUTEQ,CENS,C0,C1,C2,C3";

/// One subject: an infusion on `input`, three observations on `outeq`.
fn pmetrics_data(input: &str, outeq: &str) -> Data {
    let csv = format!(
        "{PMETRICS_HEADER}\n\
         pt1,1,0,1,100,.,.,{input},.,.,.,.,.,.,.\n\
         pt1,0,1,.,.,.,.,.,8.1,{outeq},0,.,.,.,.\n\
         pt1,0,2,.,.,.,.,.,6.9,{outeq},0,.,.,.,.\n\
         pt1,0,4,.,.,.,.,.,5.2,{outeq},0,.,.,.,.\n"
    );
    Data::from_pmetrics_csv_bytes(csv.as_bytes()).expect("Pmetrics data parses")
}

fn pmetrics_subject(input: &str, outeq: &str) -> Subject {
    pmetrics_data(input, outeq).subjects()[0].clone()
}

fn numeric_one_cpt() -> equation::ODE {
    ode! {
        name: "numeric_one_cpt",
        params: [ke, v],
        states: [central],
        outputs: [1],
        diffeq: |x, _t, dx| {
            dx[central] = infusion[1] - ke * x[central];
        },
        out: |x, _t, y| {
            y[1] = x[central] / v;
        },
    }
}

fn named_one_cpt() -> equation::ODE {
    ode! {
        name: "named_one_cpt",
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

fn assay_error_models(label: &str) -> AssayErrorModels {
    AssayErrorModels::new()
        .add(
            label,
            AssayErrorModel::additive(ErrorPoly::new(0.1, 0.1, 0.0, 0.0), 0.0),
        )
        .expect("label-first assay error model")
}

fn residual_error_models(label: &str) -> ResidualErrorModels {
    ResidualErrorModels::new().add(label, ResidualErrorModel::combined(0.2, 0.1))
}

fn one_cpt_parameters(model: &equation::ODE) -> Parameters {
    Parameters::with_model(model, [("ke", 0.2), ("v", 10.0)]).expect("valid parameters")
}

#[test]
fn numeric_output_binds_error_models_from_pmetrics_data_like_a_named_output() {
    let numeric = numeric_one_cpt();
    let named = named_one_cpt();
    // `1.0` is how many tools export the numeric Pmetrics column; it is
    // normalized to the label `1` at parse time.
    let numeric_data = pmetrics_data("1", "1.0");
    let named_data = pmetrics_data("iv", "cp");

    let numeric_subject = &numeric_data.subjects()[0];
    let named_subject = &named_data.subjects()[0];

    let numeric_ll = log_likelihood_subject(
        &numeric,
        numeric_subject,
        &one_cpt_parameters(&numeric),
        &ObservationModels::try_from(&assay_error_models("1")).unwrap(),
    )
    .expect("assay error model for output `1` binds");
    let named_ll = log_likelihood_subject(
        &named,
        named_subject,
        &one_cpt_parameters(&named),
        &ObservationModels::try_from(&assay_error_models("cp")).unwrap(),
    )
    .expect("assay error model for output `cp` binds");
    assert!(numeric_ll.is_finite());
    assert_relative_eq!(numeric_ll, named_ll, max_relative = 1e-12);

    let parameters = Array2::from_shape_vec((1, 2), vec![0.2, 10.0]).unwrap();
    let numeric_residual = log_likelihood_batch(
        &numeric,
        &numeric_data,
        &parameters,
        &ObservationModels::try_from(&residual_error_models("1")).unwrap(),
    )
    .expect("residual error model for output `1` binds");
    let named_residual = log_likelihood_batch(
        &named,
        &named_data,
        &parameters,
        &ObservationModels::try_from(&residual_error_models("cp")).unwrap(),
    )
    .expect("residual error model for output `cp` binds");
    assert!(numeric_residual[0].is_finite());
    assert_relative_eq!(numeric_residual[0], named_residual[0], max_relative = 1e-12);
}

#[test]
fn error_models_for_undeclared_labels_fail_to_bind() {
    let model = numeric_one_cpt();
    let data = pmetrics_data("1", "1");
    let subject = data.subjects()[0];
    let parameters = one_cpt_parameters(&model);

    // `0` is not a position, and `outeq_1` / `01` are not aliases of `1`.
    for label in ["0", "2", "01", "outeq_1", "cp"] {
        let error = log_likelihood_subject(
            &model,
            subject,
            &parameters,
            &ObservationModels::try_from(&assay_error_models(label)).unwrap(),
        )
        .expect_err("undeclared assay error-model label must not bind");
        assert!(
            matches!(
                &error,
                ObservationError::Simulation(PharmsolError::UnknownOutputLabel{label:found,..}) if found == label
            ),
            "unexpected error for `{label}`: {error:?}"
        );

        let parameters = Array2::from_shape_vec((1, 2), vec![0.2, 10.0]).unwrap();
        assert!(
            log_likelihood_batch(
                &model,
                &data,
                &parameters,
                &ObservationModels::try_from(&residual_error_models(label)).unwrap()
            )
            .is_err(),
            "undeclared residual error-model label `{label}` must not bind"
        );
    }
}
fn output_two_only() -> equation::ODE {
    ode! {
        name: "output_two_only",
        params: [ke, v],
        states: [central],
        outputs: [2],
        diffeq: |x, _t, dx| {
            dx[central] = infusion[iv] - ke * x[central];
        },
        out: |x, _t, y| {
            y[2] = x[central] / v;
        },
    }
}

#[test]
fn non_contiguous_numeric_output_is_a_single_named_slot() {
    let model = output_two_only();
    let metadata = model.metadata().expect("macro attaches metadata");
    assert_eq!(model.nouteqs(), 1);
    assert_eq!(metadata.output_labels(), vec!["2".to_string()]);
    assert_eq!(metadata.output_for_label("2"), Some(0));

    let parameters = one_cpt_parameters(&model);
    let error_models = assay_error_models("2");
    log_likelihood_subject(
        &model,
        &pmetrics_subject("iv", "2"),
        &parameters,
        &error_models.into(),
    )
    .expect("assay error model for output `2` binds to the only slot");
}
#[test]
fn prefixed_looking_names_are_ordinary_labels() {
    // `input_1` and `outeq_1` are just names; the output may even be called
    // `input_1`. They do not answer to `1`.
    let model = ode! {
        name: "prefixed_looking",
        params: [ke, v],
        states: [central],
        outputs: [input_1],
        diffeq: |x, _t, dx| {
            dx[central] = infusion[outeq_1] - ke * x[central];
        },
        out: |x, _t, y| {
            y[input_1] = x[central] / v;
        },
    };
    let parameters = Parameters::with_model(&model, [("ke", 0.2), ("v", 10.0)]).unwrap();

    model
        .predict(&pmetrics_subject("outeq_1", "input_1"), &parameters)
        .expect("prefixed-looking names resolve exactly");
    log_likelihood_subject(
        &model,
        &pmetrics_subject("outeq_1", "input_1"),
        &parameters,
        &ObservationModels::try_from(&assay_error_models("input_1")).unwrap(),
    )
    .expect("error model binds to the output named `input_1`");

    for (input, outeq) in [("1", "input_1"), ("outeq_1", "1")] {
        assert!(model
            .predict(&pmetrics_subject(input, outeq), &parameters)
            .is_err());
    }
}

#[cfg(feature = "dsl")]
mod dsl {
    use super::*;
    use pharmsol::dsl::{compile_module_source_to_runtime, CompiledRuntimeModel};

    fn runtime_ode(source: &str, name: &str) -> pharmsol::dsl::RuntimeOdeModel {
        match compile_module_source_to_runtime(source, Some(name), |_, _| {})
            .expect("DSL model compiles")
        {
            CompiledRuntimeModel::Ode(model) => model,
            _ => panic!("expected an ODE model"),
        }
    }

    const NUMERIC_DSL: &str = r#"
name = numeric_dsl
kind = ode
params = ke, v
states = central
outputs = 1
ddt(central) = infusion(1) - ke * central
out(1) = central / v
"#;

    const NAMED_DSL: &str = r#"
name = named_dsl
kind = ode
params = ke, v
states = central
outputs = cp
ddt(central) = infusion(iv) - ke * central
out(cp) = central / v
"#;

    #[test]
    fn dsl_numeric_output_binds_error_models_from_pmetrics_data() {
        let numeric = runtime_ode(NUMERIC_DSL, "numeric_dsl");
        let named = runtime_ode(NAMED_DSL, "named_dsl");
        let values = [("ke", 0.2), ("v", 10.0)];

        let numeric_ll = log_likelihood_subject(
            &numeric,
            &pmetrics_subject("1", "1"),
            &Parameters::with_model(&numeric, values).unwrap(),
            &ObservationModels::try_from(&assay_error_models("1")).unwrap(),
        )
        .expect("assay error model for DSL output `1` binds");
        let named_ll = log_likelihood_subject(
            &named,
            &pmetrics_subject("iv", "cp"),
            &Parameters::with_model(&named, values).unwrap(),
            &ObservationModels::try_from(&assay_error_models("cp")).unwrap(),
        )
        .expect("assay error model for DSL output `cp` binds");
        assert!(numeric_ll.is_finite());
        assert_relative_eq!(numeric_ll, named_ll, max_relative = 1e-12);

        assert!(log_likelihood_subject(
            &numeric,
            &pmetrics_subject("1", "1"),
            &Parameters::with_model(&numeric, values).unwrap(),
            &ObservationModels::try_from(&assay_error_models("outeq_1")).unwrap(),
        )
        .is_err());
        assert!(numeric
            .predict(
                &pmetrics_subject("input_1", "1"),
                &Parameters::with_model(&numeric, values).unwrap(),
            )
            .is_err());
    }
}
