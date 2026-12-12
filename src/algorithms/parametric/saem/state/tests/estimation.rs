use super::*;
#[test]
fn exploration_covariance_cap_prevents_one_draw_rank_one_collapse() {
    fn correlation(omega: &Array2<f64>) -> f64 {
        omega[[0, 1]] / (omega[[0, 0]] * omega[[1, 1]]).sqrt()
    }

    let make_state = |omega_sa_max_step| {
        SaemState::from_problem(
            correlated_omega_problem(),
            &SaemConfig::new()
                .n_chains(1)
                .burn_in(0)
                .omega_sa_max_step(omega_sa_max_step),
        )
        .unwrap()
    };
    let mut guarded = make_state(0.1);
    let mut uncapped = make_state(1.0);
    for state in [&mut guarded, &mut uncapped] {
        state.cycle = 1;
        state.etas[0][0] = vec![2.0, 2.0];
        state.etas[1][0] = vec![-2.0, -2.0];
        state.m_step().unwrap();
        assert!(state.omega[[0, 0]] >= state.initialization.schedule.minimum_variance);
        assert!(state.omega[[1, 1]] >= state.initialization.schedule.minimum_variance);
        assert!(
            state.omega[[0, 0]] * state.omega[[1, 1]] - state.omega[[0, 1]].powi(2) > 0.0,
            "omega: {:?}",
            state.omega
        );
    }

    let guarded_correlation = correlation(&guarded.omega);
    let uncapped_correlation = correlation(&uncapped.omega);
    assert!(guarded_correlation < 0.85);
    assert!(uncapped_correlation > 0.85);
    assert!(uncapped_correlation - guarded_correlation > 0.05);
}

#[test]
fn m_step_preserves_fixed_omega_and_structural_zeros() {
    let mut state = SaemState::from_problem(
        configured_omega_problem(),
        &SaemConfig::new()
            .n_chains(2)
            .burn_in(0)
            .omega_sa_max_step(1.0),
    )
    .unwrap();
    state.cycle = 1;
    for (subject_index, subject_chains) in state.etas.iter_mut().enumerate() {
        let sign = if subject_index == 0 { 1.0 } else { -1.0 };
        for eta in subject_chains {
            eta[0] = sign;
            eta[1] = 2.0 * sign;
        }
    }

    state.m_step().unwrap();

    assert!((state.omega[[0, 0]] - 1.0).abs() < 1e-12);
    assert!((state.omega[[1, 1]] - 0.5).abs() < 1e-12);
    assert_eq!(state.omega[[0, 1]], 0.0);
    assert_eq!(state.omega[[1, 0]], 0.0);
}

#[test]
fn fixed_population_effect_is_not_updated_and_omega_uses_fixed_center() {
    let mut state = SaemState::from_problem(
        fixed_population_iiv_problem(),
        &SaemConfig::new()
            .n_chains(2)
            .burn_in(0)
            .omega_sa_max_step(1.0),
    )
    .unwrap();
    state.cycle = 1;
    for subject_chains in &mut state.etas {
        for eta in subject_chains {
            eta[0] = 2.0_f64.ln();
        }
    }

    state.m_step().unwrap();

    assert!((state.population_parameters[0] - 0.2).abs() < 1e-12);
    assert!(state
        .etas
        .iter()
        .flat_map(|subject_chains| subject_chains.iter())
        .all(|eta| (eta[0] - 2.0_f64.ln()).abs() < 1e-12));
    assert!((state.omega[[0, 0]] - 2.0_f64.ln().powi(2)).abs() < 1e-12);
    let individual = state.individual_parameters(0, 0);
    assert!((individual[0] - 0.4).abs() < 1e-12);
}

#[test]
fn m_step_updates_simple_residual_sigma_from_statrese() {
    let mut state = SaemState::from_problem(
        constant_error_problem(),
        &SaemConfig::new().n_chains(1).burn_in(0),
    )
    .unwrap();
    state.cycle = 1;
    let candidate_sigma = state
        .current_residual_statistics()
        .unwrap()
        .output(0)
        .and_then(|statistic| statistic.sigma())
        .unwrap();
    let expected_sigma = state.initialization.schedule.guarded_residual_sigma(
        state.cycle,
        state.residual_sigmas[0],
        candidate_sigma,
    );

    state.m_step().unwrap();

    assert!((state.residual_sigmas[0] - expected_sigma).abs() < 1e-12);
    assert_eq!(
        state.error_models.get(0),
        Some(&ResidualErrorModel::constant(expected_sigma))
    );
}

#[test]
fn sparse_second_output_reports_only_declared_residual_model() {
    let result = sparse_second_output_problem()
        .fit_with(
            SaemConfig::new()
                .n_chains(1)
                .k1_iterations(1)
                .k2_iterations(0)
                .burn_in(0)
                .compute_map(false),
        )
        .unwrap();

    assert_eq!(result.residual_sigmas().len(), 1);
    assert_eq!(result.residual_error_estimates().len(), 1);
    assert_eq!(result.residual_error_estimates()[0].output, "measured");
    assert_eq!(result.residual_error_estimates()[0].output_index, 1);
    assert_eq!(result.cycle_diagnostics().len(), 1);
    assert_eq!(result.cycle_diagnostics()[0].residual_diagnostics.len(), 1);
    assert_eq!(
        result.cycle_diagnostics()[0].residual_diagnostics[0].output,
        "measured"
    );
    assert_eq!(
        result.cycle_diagnostics()[0].residual_diagnostics[0].output_index,
        1
    );
}

#[test]
fn averaged_sparse_second_output_preserves_index_name_and_arithmetic_mean() {
    let result = sparse_second_output_problem()
        .fit_with(
            SaemConfig::new()
                .n_chains(1)
                .k1_iterations(1)
                .k2_iterations(3)
                .burn_in(0)
                .averaged_iterates(0.75)
                .compute_map(false)
                .seed(71_002),
        )
        .expect("averaged sparse-output fit should complete");

    let metadata = result.estimator_metadata();
    assert!(metadata.average_applied);
    assert_eq!(metadata.averaging_start_cycle, Some(2));
    assert_eq!(metadata.averaged_iterations, 3);
    let estimate = result
        .residual_error_estimates()
        .first()
        .expect("sparse residual estimate");
    assert_eq!(
        (estimate.output_index, estimate.output.as_str()),
        (1, "measured")
    );
    let smoothing = &result.cycle_diagnostics()[1..];
    let expected = smoothing
        .iter()
        .map(|cycle| {
            let residual = cycle
                .residual_error_estimates
                .first()
                .expect("sparse cycle residual");
            assert_eq!(
                (residual.output_index, residual.output.as_str()),
                (1, "measured")
            );
            primary_sigma_parameter(&residual.model)
        })
        .sum::<f64>()
        / smoothing.len() as f64;
    assert!((primary_sigma_parameter(&estimate.model) - expected).abs() < 1e-12);
}

#[test]
fn averaged_multi_output_residuals_preserve_fixed_and_fixed_zero_components() {
    let result = mixed_residual_output_problem()
        .fit_with(
            SaemConfig::new()
                .n_chains(1)
                .k1_iterations(1)
                .k2_iterations(3)
                .burn_in(0)
                .averaged_iterates(0.75)
                .compute_map(false)
                .seed(71_003),
        )
        .expect("averaged mixed-output fit should complete");
    let estimates = result.residual_error_estimates();
    assert_eq!(estimates.len(), 2);
    assert_eq!(
        (estimates[0].output_index, estimates[0].output.as_str()),
        (0, "fixed")
    );
    assert_eq!(estimates[0].model, ResidualErrorModel::constant(0.5));
    assert!(!estimates[0].estimated);
    assert_eq!(
        (estimates[1].output_index, estimates[1].output.as_str()),
        (1, "mixed")
    );
    assert_eq!(estimates[1].combined_additive_estimated, Some(false));
    assert_eq!(estimates[1].combined_proportional_estimated, Some(true));
    let ResidualErrorModel::Combined { a, b } = estimates[1].model else {
        panic!("expected combined residual model");
    };
    assert_eq!(a, 0.0);
    let smoothing = &result.cycle_diagnostics()[1..];
    let expected_b = smoothing
        .iter()
        .map(|cycle| match cycle.residual_error_estimates[1].model {
            ResidualErrorModel::Combined { a, b } => {
                assert_eq!(a, 0.0);
                b
            }
            _ => panic!("expected combined cycle residual model"),
        })
        .sum::<f64>()
        / smoothing.len() as f64;
    assert!((b - expected_b).abs() < 1e-12);
    assert!(result.cycle_diagnostics().iter().all(|cycle| {
        cycle.residual_error_estimates[0].model == ResidualErrorModel::constant(0.5)
    }));
}

#[test]
fn correlated_residual_averaging_preserves_fixed_components_and_rejects_family_changes() {
    let averaged = average_residual_model(
        ResidualErrorModel::correlated_combined(0.3, 0.1, 0.2),
        ResidualErrorModel::correlated_combined(0.5, 0.2, -0.4),
        true,
        [true, true],
        [false, true, true],
        2,
    )
    .unwrap();
    let ResidualErrorModel::CorrelatedCombined { a, b, rho } = averaged else {
        panic!("expected correlated-combined average")
    };
    assert_eq!(a, 0.3);
    assert!((b - 0.15).abs() < 1e-15);
    assert!((rho + 0.1).abs() < 1e-15);
    assert!(average_residual_model(
        averaged,
        ResidualErrorModel::combined(0.3, 0.15),
        true,
        [true, true],
        [true, true, true],
        3,
    )
    .is_err());
}

#[test]
fn population_predictions_match_direct_execution_and_metadata() {
    let result = problem()
        .fit_with(
            SaemConfig::new()
                .n_chains(1)
                .k1_iterations(1)
                .k2_iterations(0)
                .burn_in(1),
        )
        .unwrap();
    let predictions = result.population_predictions(0.25, 0.0).unwrap();
    let expanded = result.data().clone().expand(0.25, 0.0);

    assert_eq!(predictions.len(), expanded.subjects().len());
    assert_eq!(expanded.subjects()[0].id(), "s1");
    assert_eq!(expanded.subjects()[1].id(), "s2");
    for (subject, actual) in expanded.subjects().iter().zip(&predictions) {
        let expected = result
            .equation()
            .predict(subject, result.population_parameters())
            .unwrap();
        assert_prediction_points_equal(actual, &expected);
    }
}

#[test]
fn sparse_output_prediction_expansion_preserves_observed_outputs_only() {
    let result = sparse_second_output_problem()
        .fit_with(
            SaemConfig::new()
                .n_chains(1)
                .k1_iterations(1)
                .k2_iterations(0)
                .burn_in(1),
        )
        .unwrap();

    let population = result.population_predictions(0.25, 0.0).unwrap();
    let conditional = result.conditional_predictions(0.25, 0.0).unwrap();
    for predictions in population.iter().chain(&conditional) {
        assert!(predictions
            .predictions()
            .iter()
            .all(|prediction| prediction.outeq().as_str() == "measured"));
    }
    let tables = result.tables(0.25, 0.0).unwrap();
    assert!(tables
        .predictions
        .iter()
        .all(|prediction| prediction.output_index == 1));
}

#[test]
fn fixed_zero_latent_conditional_predictions_equal_population_predictions() {
    let result = fixed_no_iiv_problem()
        .fit_with(
            SaemConfig::new()
                .n_chains(1)
                .k1_iterations(1)
                .k2_iterations(0)
                .burn_in(1),
        )
        .unwrap();

    assert!(result.conditional_modes().is_empty());
    let population = result.population_predictions(0.25, 0.0).unwrap();
    let conditional = result.conditional_predictions(0.25, 0.0).unwrap();
    assert_eq!(conditional.len(), population.len());
    for (conditional, population) in conditional.iter().zip(&population) {
        assert_prediction_points_equal(conditional, population);
    }
}

#[test]
fn iov_conditional_predictions_use_each_occasion_kappa_in_order() {
    let mut result = iov_problem()
        .fit_with(
            SaemConfig::new()
                .n_chains(1)
                .k1_iterations(1)
                .k2_iterations(0)
                .burn_in(1),
        )
        .unwrap();
    result.conditional_modes[0].eta.fill(0.0);
    result.conditional_modes[0].kappas[0].values[0] = -0.2;
    result.conditional_modes[0].kappas[1].values[0] = 0.3;

    let actual = result.conditional_predictions(0.25, 0.0).unwrap();
    assert_eq!(actual.len(), 1);
    let expanded = result.data().clone().expand(0.25, 0.0);
    let subject = &expanded.subjects()[0];
    let mode = &result.conditional_modes()[0];
    let mut expected = pharmsol::prelude::simulator::SubjectPredictions::default();
    for (occasion, kappa) in subject.occasions().iter().zip(&mode.kappas) {
        let parameters = occasion_psi(
            result.population_parameters(),
            &result.parameter_scales,
            &result.random_effect_indices,
            &mode.eta,
            &result.iov_effect_indices,
            &kappa.values,
        )
        .unwrap();
        let occasion_subject =
            Subject::from_occasions(subject.id().clone(), vec![occasion.clone()]);
        for prediction in result
            .equation()
            .predict(&occasion_subject, &parameters)
            .unwrap()
            .predictions()
            .iter()
            .cloned()
        {
            let mut prediction = prediction;
            *prediction.mut_occasion() = occasion.index();
            expected.add_prediction(prediction);
        }
    }
    assert_prediction_points_equal(&actual[0], &expected);
    assert!(actual[0]
        .predictions()
        .windows(2)
        .any(|pair| pair[0].occasion() != pair[1].occasion()));
    let occasion_predictions = subject
        .occasions()
        .iter()
        .map(|occasion| {
            actual[0]
                .predictions()
                .iter()
                .find(|prediction| {
                    prediction.occasion() == occasion.index() && prediction.observation().is_some()
                })
                .unwrap()
                .prediction()
        })
        .collect::<Vec<_>>();
    assert_ne!(occasion_predictions[0], occasion_predictions[1]);
}

#[test]
fn smoothing_covariance_centers_the_accumulated_draws() {
    // At gains 1 and 1/2, each draw has weight 1/4. The first
    // coordinate has offsets [-1, 1, 1, 3] from its initial log mean.
    let mut state = SaemState::from_problem(
        constant_error_problem(),
        &SaemConfig::new()
            .n_chains(2)
            .burn_in(0)
            .k1_iterations(4)
            .k2_iterations(2),
    )
    .unwrap();
    for (cycle, x) in [(5, [-1.0, 1.0]), (6, [1.0, 3.0])] {
        state.cycle = cycle;
        state.etas[0].fill(vec![x[0], -1.0]);
        state.etas[1].fill(vec![x[1], 1.0]);
        state.m_step().unwrap();
    }
    let mean = state.population_parameters[0].ln() - 0.2_f64.ln();
    let variance = state.omega[[0, 0]];
    assert!((mean - 1.0).abs() < 1e-10);
    assert!((variance - 2.0).abs() < 1e-10, "variance = {variance}");
    assert!((state.omega[[1, 1]] - 1.0).abs() < 1e-10);
}

#[test]
fn smoothing_covariance_respects_fixed_population_means() {
    // The second log mean is fixed. Its accumulated residuals need not average to zero.
    let model = EstimationProblem::parametric(one_compartment(), data())
        .parameter(Parameter::log("ke").with_initial(0.2))
        .parameter(Parameter::log("v").with_initial(10.0).fixed())
        .omega(Omega::diagonal([("ke", 1.0), ("v", 1.0)]).covariance("ke", "v", 0.1))
        .error_model("0", ResidualErrorModel::constant(1.0))
        .build()
        .unwrap();
    let mut state = SaemState::from_problem(
        model,
        &SaemConfig::new()
            .n_chains(2)
            .burn_in(0)
            .k1_iterations(4)
            .k2_iterations(2),
    )
    .unwrap();
    for (cycle, a, b) in [(5, [-1.0, 0.0], [1.0, 2.0]), (6, [1.0, 1.0], [3.0, 3.0])] {
        state.cycle = cycle;
        state.etas[0].fill(a.to_vec());
        state.etas[1].fill(b.to_vec());
        state.m_step().unwrap();
    }
    // Final residuals (-2,0), (0,2), (0,1), (2,3).
    let expected = ndarray::array![[2.0, 1.5], [1.5, 3.5]];
    assert!(state
        .omega
        .iter()
        .zip(expected.iter())
        .all(|(a, b)| (a - b).abs() < 1e-10));
}

#[test]
fn smoothing_covariance_matches_raw_moments_after_exploration() {
    // Use a non-harmonic gain and correlated effects. Damped exploration
    // statistics must drop out at the first smoothing step.
    let mut state = SaemState::from_problem(
        correlated_omega_problem(),
        &SaemConfig::new()
            .n_chains(2)
            .burn_in(1)
            .k1_iterations(4)
            .k2_iterations(6)
            .averaged_iterates(0.75),
    )
    .unwrap();
    for cycle in 1..=10 {
        state.cycle = cycle;
        let x = cycle as f64 / 12.0;
        state.etas[0] = vec![vec![x, 0.4], vec![-0.3, -x]];
        state.etas[1] = vec![vec![0.1, x], vec![0.2, -0.5]];
        state.m_step().unwrap();
        if cycle > 4 {
            let expected = state
                .sufficient_statistics
                .covariance_around_mean(&[0, 1], &state.sufficient_statistics.mean_phi)
                .unwrap();
            for ((row, col), value) in expected.indexed_iter() {
                assert!(
                    (state.omega[[row, col]] - value).abs() < 1e-10,
                    "cycle {cycle}, entry ({row}, {col})"
                );
            }
        }
    }
}

#[test]
fn samplers_recover_gaussian_conditional_moments_with_native_random_draws() {
    // eta ~ N(0,1), log(v) = eta, y_j | eta ~ N(eta,1). Two observations
    // give posterior N((y1+y2)/3, 1/3), independently of saemix.
    for compatibility in [false, true] {
        let equation = analytical! {
            name: "gaussian_conditional",
            params: [ke, v], states: [central], outputs: [cp],
            routes: [bolus(iv) -> central],
            structure: one_compartment,
            out: |_x, _p, _t, _cov, y| { y[cp] = v.ln(); },
        };
        let data = Data::new(vec![
            Subject::builder("s1")
                .bolus(0.0, 1.0, "iv")
                .observation(1.0, 1.0, "cp")
                .observation(2.0, 2.0, "cp")
                .build(),
            Subject::builder("s2")
                .bolus(0.0, 1.0, "iv")
                .observation(1.0, -0.5, "cp")
                .observation(2.0, -1.0, "cp")
                .build(),
        ]);
        let model = EstimationProblem::parametric(equation, data)
            .parameter(
                Parameter::log("ke")
                    .with_initial(0.2)
                    .fixed()
                    .without_random_effect(),
            )
            .parameter(Parameter::log("v").with_initial(1.0))
            .omega(Omega::diagonal([("v", 1.0)]))
            .error_model("cp", ResidualErrorModel::constant(1.0))
            .build()
            .unwrap();
        let config = SaemConfig::new()
            .seed(72041)
            .n_chains(64)
            .mcmc_iterations(4)
            .burn_in(10)
            .k1_iterations(100)
            .k2_iterations(200);
        let config = if compatibility {
            config.saemix_mcmc([2, 2, 0, 0])
        } else {
            config
        };
        let mut state = SaemState::from_problem(model, &config).unwrap();
        let mut sums = [(0.0, 0.0); 2];
        // Freeze the population model and keep 200 rounds of 64 chains per subject.
        for cycle in 1..=300 {
            state.cycle = cycle;
            state.e_step().unwrap();
            if cycle > 100 {
                for (sum, chains) in sums.iter_mut().zip(&state.etas) {
                    for eta in chains {
                        sum.0 += eta[0];
                        sum.1 += eta[0].powi(2);
                    }
                }
            }
        }
        let count = 200.0 * 64.0;
        for ((sum, sum_sq), target) in sums.into_iter().zip([1.0, -0.5]) {
            let mean = sum / count;
            let variance = sum_sq / count - mean * mean;
            assert!(
                (mean - target).abs() < 0.04,
                "compatibility={compatibility}, mean={mean}"
            );
            assert!(
                (variance - 1.0 / 3.0).abs() < 0.04,
                "compatibility={compatibility}, variance={variance}"
            );
        }
    }
}
