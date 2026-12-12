//! Run SAEM on the bimodal_ke dataset
//!
//! This example demonstrates using the SAEM algorithm for a simple
//! one-compartment model with elimination rate constant (ke) and volume (v).
//!
//! Run with: cargo run --example bimodal_ke_saem --release
//!
//! run 128 times, pop truth mean/standard deviation, individual truths

use anyhow::{ensure, Result};
use pmcore::prelude::*;
use rand::SeedableRng;
use std::fs;

use csv::Writer;
use std::fs::{create_dir, metadata, read_dir, remove_dir_all, OpenOptions};

use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};

use std::time::Instant;

const SEED: u64 = 17;
const TRIALS_PER_DATASET: u64 = 2;

#[derive(serde::Serialize)]
struct Entry<'a> {
    dataset_file_name: &'a str,
    trial: u64,
    subject: &'a str,
    ka: f64,
    ke: f64,
    v: f64,
}

// arguments (ka: f64, ke: f64, v: f64, trial_id: u64)
fn main() -> Result<()> {
    let start = Instant::now();

    let mut rng = StdRng::seed_from_u64(SEED);
    let ka_dist: Normal<f64> = Normal::new(0.8, 3.0 * (0.0064_f64.sqrt())).unwrap();
    let ke_dist: Normal<f64> = Normal::new(0.18, 3.0 * (0.000324_f64.sqrt())).unwrap();
    let v_dist: Normal<f64> = Normal::new(63.0, 3.0 * (39.69_f64.sqrt())).unwrap();

    let output_path = "examples/analytical_saem_test/outputs";
    if metadata(output_path).is_ok() {
        remove_dir_all(output_path)?;
    }
    create_dir(output_path)?;

    let paths = read_dir("examples/analytical_saem_test/test_data/pmcore_data");

    let trace_file = OpenOptions::new()
        .write(true)
        .append(true)
        .create(true)
        .open("examples/analytical_saem_test/outputs/pmcore_final_estimates.csv")
        .unwrap();

    let mut trace_writer = Writer::from_writer(trace_file);

    // trace_writer.write_record(["dataset_file_name", "subject", "ka", "ke", "v", "trial"])?;

    for entry in paths.unwrap() {
        let path = entry?.path();

        if !path.is_file() {
            continue;
        }

        let file_name = path
            .to_str()
            .unwrap_or("failed to read file name")
            .strip_prefix("examples/analytical_saem_test/test_data/pmcore_data/")
            .unwrap();

        for i in 0..TRIALS_PER_DATASET {
            println!("Starting trial {} for dataset {}", i + 1, file_name);

            let output_parameters = pmcore_loop(
                path.to_str().unwrap(),
                ka_dist.sample(&mut rng).max(0.000001),
                ke_dist.sample(&mut rng).max(0.000001),
                v_dist.sample(&mut rng).max(0.000001),
            )?;

            trace_writer.serialize(Entry {
                dataset_file_name: file_name,
                subject: "population",
                ka: output_parameters.0[0],
                ke: output_parameters.0[1],
                v: output_parameters.0[2],
                trial: i + 1,
            })?;

            for parameter in output_parameters.1 {
                trace_writer.serialize(Entry {
                    dataset_file_name: file_name,
                    subject: &parameter.id,
                    ka: parameter.estimates[0],
                    ke: parameter.estimates[1],
                    v: parameter.estimates[2],
                    trial: i + 1,
                })?;
            }
        }
    }

    println!("Time elapsed: {:?}", start.elapsed());

    Ok(())
}

// The archived R write.csv files include an unnamed first column of row
// numbers. Check it before dropping it in memory. Keep the fixtures unchanged.
fn read_events(path: &str) -> Result<Data> {
    let bytes = fs::read(path)?;
    let mut reader = csv::Reader::from_reader(bytes.as_slice());
    let headers = reader.headers()?.clone();
    if headers.get(0) != Some("") {
        return Ok(Data::from_pmetrics_csv_bytes(&bytes)?);
    }
    ensure!(
        headers.get(1).is_some_and(|s| s.eq_ignore_ascii_case("id")),
        "Expected ID after row names"
    );
    let mut clean = csv::Writer::from_writer(Vec::new());
    clean.write_record(headers.iter().skip(1))?;
    for (i, row) in reader.records().enumerate() {
        let row = row?;
        ensure!(row[0].parse::<usize>()? == i + 1, "Unexpected R row name");
        clean.write_record(row.iter().skip(1))?;
    }
    Ok(Data::from_pmetrics_csv_bytes(&clean.into_inner()?)?)
}

fn pmcore_loop(
    data: impl Into<String>,
    ka: f64,
    ke: f64,
    v: f64,
) -> Result<(Vec<f64>, Vec<IndividualSummary>)> {
    // let data = data::read_pmetrics("examples/analytical_saem_test/converted_data_theo.csv")?;
    let data = read_events(&data.into())?;
    // println!("Loaded {} subjects", data.len());

    // Create model
    let equation = analytical! {
        name: "theophylline",
        params: [ka, ke, v],
        states: [depot, central],
        outputs: [outeq_0],
        routes: [
            bolus(input_0) -> depot,
        ],
        structure: one_compartment_with_absorption,
        out: |x, _t, y| {
            y[outeq_0] = x[central] / v;
        },
    };

    let config = SaemConfig::new()
        .seed(632545)
        .n_chains(25)
        .mcmc_iterations(2)
        .eta_block_iterations(0)
        .burn_in(100)
        .k1_iterations(300)
        .k2_iterations(150);

    let problem = EstimationProblem::parametric(equation, data)
        // Must currently follow the model metadata order: ka 0.8 3*0.0064, ke 0.18 3*.000324, v 63.0 3*39.69 mean/variance
        .parameter(Parameter::log("ka").with_initial(ka))
        .parameter(Parameter::log("ke").with_initial(ke))
        .parameter(Parameter::log("v").with_initial(v))
        .error_model("outeq_0", ResidualErrorModel::constant(1.0))
        .build()?;

    let result = problem.fit_with(config)?;

    // Write all output files
    // let output_dir = "examples/analytical_saem_test/outputs/pmcore_output/";
    // result.write_outputs(output, 0.0, 0.0)?;

    let final_parameters = result.population_parameters().to_vec();
    let individual_summaries = result.individual_summaries();

    // let pop_predictions = result.population_predictions(64.0, 24.0);
    // let cond_predictions = result.conditional_predictions(64.0, 24.0);

    Ok((final_parameters, individual_summaries))
}
