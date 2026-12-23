use crate::observation::ObservationModels;
use anyhow::bail;
use anyhow::Result;
use faer::Mat;
use ndarray::Array2;
use pharmsol::Data;
use pharmsol::Equation;
use serde::{Deserialize, Serialize};

use super::theta::Theta;

/// [Psi] is a structure that holds the likelihood for each subject (row), for each support point (column)
///
/// In a [Psi] computed by a fit, each row is divided by its largest likelihood, as the
/// likelihoods themselves can be too small to represent. The scale of each row is kept
/// separately. [`matrix`](Self::matrix) therefore holds relative likelihoods, which are enough
/// to solve for the weights but not to compute the log-likelihood.
///
/// A [Psi] made from a matrix with `From` is taken as unscaled.
#[derive(Debug, Clone, PartialEq)]
pub struct Psi {
    matrix: Mat<f64>,
    /// Per-subject log-likelihood offsets removed before exponentiation.
    /// Row scaling leaves the optimal weights unchanged; these offsets restore
    /// the original likelihood scale where required by an algorithm.
    row_log_scales: Vec<f64>,
}

impl Psi {
    pub fn new() -> Self {
        Psi {
            matrix: Mat::new(),
            row_log_scales: Vec::new(),
        }
    }

    /// The likelihoods, relative to the largest in each row if this was computed by a fit.
    pub fn matrix(&self) -> &Mat<f64> {
        &self.matrix
    }

    pub(crate) fn log_scale(&self) -> f64 {
        self.row_log_scales.iter().sum()
    }

    pub(crate) fn row_log_scales(&self) -> &[f64] {
        &self.row_log_scales
    }

    #[cfg(any(test, feature = "cnpo"))]
    pub(crate) fn from_log_likelihoods(logs: Array2<f64>) -> Result<Self> {
        Self::from_logs(Mat::from_fn(logs.nrows(), logs.ncols(), |i, j| {
            logs[(i, j)]
        }))
    }

    fn from_logs(mut matrix: Mat<f64>) -> Result<Self> {
        let mut row_log_scales = Vec::with_capacity(matrix.nrows());
        for row in matrix.row_iter_mut() {
            let row_max = row
                .as_ref()
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            if !row_max.is_finite() {
                bail!("Each subject must have at least one finite log-likelihood");
            }
            row_log_scales.push(row_max);
            for v in row.iter_mut() {
                *v = (*v - row_max).exp();
            }
        }
        Ok(Self {
            matrix,
            row_log_scales,
        })
    }

    /// The number of support points: the columns of the matrix.
    pub fn nspp(&self) -> usize {
        self.matrix.ncols()
    }

    /// The number of subjects: the rows of the matrix.
    pub fn nsub(&self) -> usize {
        self.matrix.nrows()
    }

    pub fn to_ndarray(&self) -> Array2<f64> {
        let m = &self.matrix;
        Array2::from_shape_fn((m.nrows(), m.ncols()), |(i, j)| m[(i, j)])
    }

    fn gather_columns(&self, indices: &[usize]) -> Mat<f64> {
        Mat::from_fn(self.matrix.nrows(), indices.len(), |r, c| {
            *self.matrix.get(r, indices[c])
        })
    }

    pub(crate) fn filter_column_indices(&mut self, indices: &[usize]) {
        self.matrix = self.gather_columns(indices);
    }

    /// Keep the original patient scales even if their maximizing columns
    /// are absent from this selection.
    #[cfg(any(feature = "cnpo", test))]
    pub(crate) fn selected_columns(&self, indices: &[usize]) -> Self {
        Self {
            matrix: self.gather_columns(indices),
            row_log_scales: self.row_log_scales.clone(),
        }
    }

    pub fn write(&self, path: &str) {
        let mut writer = csv::Writer::from_path(path).unwrap();
        for row in self.matrix.row_iter() {
            writer
                .write_record(row.iter().map(|x| x.to_string()))
                .unwrap();
        }
    }

    pub fn to_csv<W: std::io::Write>(&self, writer: W) -> Result<()> {
        let mut csv_writer = csv::Writer::from_writer(writer);

        for i in 0..self.matrix.nrows() {
            let row: Vec<f64> = (0..self.matrix.ncols())
                .map(|j| *self.matrix.get(i, j))
                .collect();
            csv_writer.serialize(row)?;
        }

        csv_writer.flush()?;
        Ok(())
    }

    pub fn from_csv<R: std::io::Read>(reader: R) -> Result<Self> {
        let mut csv_reader = csv::Reader::from_reader(reader);
        let mut rows: Vec<Vec<f64>> = Vec::new();

        for result in csv_reader.deserialize() {
            let row: Vec<f64> = result?;
            rows.push(row);
        }

        if rows.is_empty() {
            bail!("CSV file is empty");
        }

        let nrows = rows.len();
        let ncols = rows[0].len();

        for (i, row) in rows.iter().enumerate() {
            if row.len() != ncols {
                bail!("Row {} has {} columns, expected {}", i, row.len(), ncols);
            }
        }

        let mat = Mat::from_fn(nrows, ncols, |i, j| rows[i][j]);

        Ok(Psi {
            matrix: mat,
            row_log_scales: vec![0.0; nrows],
        })
    }
}

impl Default for Psi {
    fn default() -> Self {
        Psi::new()
    }
}

impl From<Array2<f64>> for Psi {
    fn from(array: Array2<f64>) -> Self {
        let nrows = array.nrows();
        let matrix = Mat::from_fn(nrows, array.ncols(), |i, j| array[(i, j)]);
        Psi {
            matrix,
            row_log_scales: vec![0.0; nrows],
        }
    }
}

impl From<Mat<f64>> for Psi {
    fn from(matrix: Mat<f64>) -> Self {
        let nrows = matrix.nrows();
        Psi {
            matrix,
            row_log_scales: vec![0.0; nrows],
        }
    }
}

impl From<&Array2<f64>> for Psi {
    fn from(array: &Array2<f64>) -> Self {
        let nrows = array.nrows();
        let matrix = Mat::from_fn(nrows, array.ncols(), |i, j| array[(i, j)]);
        Psi {
            matrix,
            row_log_scales: vec![0.0; nrows],
        }
    }
}

impl Serialize for Psi {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeSeq;

        let mut seq = serializer.serialize_seq(Some(self.matrix.nrows()))?;

        for i in 0..self.matrix.nrows() {
            let row: Vec<f64> = (0..self.matrix.ncols())
                .map(|j| *self.matrix.get(i, j))
                .collect();
            seq.serialize_element(&row)?;
        }

        seq.end()
    }
}

impl<'de> Deserialize<'de> for Psi {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        use serde::de::{SeqAccess, Visitor};
        use std::fmt;

        struct PsiVisitor;

        impl<'de> Visitor<'de> for PsiVisitor {
            type Value = Psi;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str("a sequence of rows (vectors of f64)")
            }

            fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut rows: Vec<Vec<f64>> = Vec::new();

                while let Some(row) = seq.next_element::<Vec<f64>>()? {
                    rows.push(row);
                }

                if rows.is_empty() {
                    return Err(serde::de::Error::custom("Empty matrix not allowed"));
                }

                let nrows = rows.len();
                let ncols = rows[0].len();

                for (i, row) in rows.iter().enumerate() {
                    if row.len() != ncols {
                        return Err(serde::de::Error::custom(format!(
                            "Row {} has {} columns, expected {}",
                            i,
                            row.len(),
                            ncols
                        )));
                    }
                }

                let mat = Mat::from_fn(nrows, ncols, |i, j| rows[i][j]);

                Ok(Psi {
                    matrix: mat,
                    row_log_scales: vec![0.0; nrows],
                })
            }
        }

        deserializer.deserialize_seq(PsiVisitor)
    }
}

/// Some subjects have zero or non-finite probability given the model: their likelihood is zero
/// at every support point, or not a number at some support point, so no weighting of the
/// support points can explain their data.
///
/// Fits return this inside an [`anyhow::Error`]; recover it with
/// [`downcast_ref`](anyhow::Error::downcast_ref) to see which subjects are affected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZeroProbabilityError {
    subjects: Vec<String>,
    total: usize,
}

impl ZeroProbabilityError {
    pub(crate) fn new(subjects: Vec<String>, total: usize) -> Self {
        Self { subjects, total }
    }

    /// The IDs of the affected subjects.
    pub fn subjects(&self) -> &[String] {
        &self.subjects
    }
}

impl std::fmt::Display for ZeroProbabilityError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "The probability of {}/{} subjects is zero given the model. Affected subjects: {:?}",
            self.subjects.len(),
            self.total,
            self.subjects
        )
    }
}

impl std::error::Error for ZeroProbabilityError {}

pub(crate) fn calculate_psi(
    equation: &impl Equation,
    subjects: &Data,
    theta: &Theta,
    error_models: &ObservationModels,
    progress: bool,
) -> Result<Psi> {
    let tm = theta.matrix();
    let theta_ndarray = Array2::from_shape_fn((tm.nrows(), tm.ncols()), |(i, j)| tm[(i, j)]);
    let mut logs = Mat::zeros(subjects.len(), tm.nrows());
    crate::likelihood::fill_grid(
        equation,
        subjects,
        &theta_ndarray,
        error_models,
        logs.as_mut(),
        progress,
    )?;
    let zero = zero_probability_rows(&logs);
    if !zero.is_empty() {
        let all = subjects.subjects();
        let ids = zero.iter().map(|&i| all[i].id().clone()).collect();
        return Err(ZeroProbabilityError::new(ids, logs.nrows()).into());
    }

    Psi::from_logs(logs)
}

/// Rows (subjects) without a single log-likelihood above `-inf`, ignoring NaN.
fn zero_probability_rows(log_likelihoods: &Mat<f64>) -> Vec<usize> {
    log_likelihoods
        .row_iter()
        .enumerate()
        .filter(|(_, row)| {
            row.iter().copied().fold(f64::NEG_INFINITY, f64::max) == f64::NEG_INFINITY
        })
        .map(|(i, _)| i)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    fn check_columns(psi: &Psi, indices: &[usize]) {
        let mut filtered = psi.clone();
        filtered.filter_column_indices(indices);
        let selected = psi.selected_columns(indices);
        for result in [&filtered, &selected] {
            assert_eq!(result.matrix.shape(), (psi.matrix.nrows(), indices.len()));
            assert_eq!(result.row_log_scales(), psi.row_log_scales());
            for (j, &source) in indices.iter().enumerate() {
                for i in 0..psi.matrix.nrows() {
                    assert_eq!(
                        result.matrix[(i, j)].to_bits(),
                        psi.matrix[(i, source)].to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn column_selection_preserves_bits_order_and_row_scales() -> Result<()> {
        use rand::prelude::*;
        let mut rng = StdRng::seed_from_u64(0x5eed);
        for (n, k) in [(1, 1), (3, 17), (64, 5), (7, 129)] {
            let logs = Array2::from_shape_fn((n, k), |_| rng.random_range(-2000.0..5.0));
            let psi = Psi::from_log_likelihoods(logs)?;
            check_columns(&psi, &[]);
            check_columns(&psi, &[k - 1, 0, k - 1]);
            for _ in 0..16 {
                let count = rng.random_range(0..=2 * k);
                let indices: Vec<_> = (0..count).map(|_| rng.random_range(0..k)).collect();
                check_columns(&psi, &indices);
            }
        }
        let raw = Psi::from(Mat::from_fn(1, 2, |_, j| {
            [-0., f64::from_bits(0x7ff8_0000_0000_0001)][j]
        }));
        check_columns(&raw, &[1, 0, 1]);
        Ok(())
    }

    #[test]
    fn subjects_without_a_finite_log_likelihood_have_zero_probability() {
        let log_likelihoods = Array2::from_shape_vec(
            (3, 2),
            vec![
                -1.0,
                -2.0,
                f64::NEG_INFINITY,
                f64::NAN,
                -3.0,
                f64::NEG_INFINITY,
            ],
        )
        .unwrap();

        let logs = Mat::from_fn(log_likelihoods.nrows(), log_likelihoods.ncols(), |i, j| {
            log_likelihoods[(i, j)]
        });
        assert_eq!(zero_probability_rows(&logs), vec![1]);
    }

    #[test]
    fn zero_probability_error_survives_anyhow() {
        let err: anyhow::Error = ZeroProbabilityError::new(vec!["7".into()], 10).into();

        let zero = err
            .downcast_ref::<ZeroProbabilityError>()
            .expect("should downcast");
        assert_eq!(zero.subjects(), ["7".to_string()]);
        assert_eq!(
            err.to_string(),
            "The probability of 1/10 subjects is zero given the model. Affected subjects: [\"7\"]"
        );
    }

    #[test]
    fn log_likelihood_rows_are_scaled_before_exponentiation() -> Result<()> {
        let log_likelihoods = Array2::from_shape_vec((2, 2), vec![-1000.0, -1001.0, -2.0, -4.0])?;

        let psi = Psi::from_log_likelihoods(log_likelihoods)?;

        assert_eq!(psi.log_scale(), -1002.0);
        assert_eq!(psi.row_log_scales(), &[-1000.0, -2.0]);
        assert_eq!(psi.matrix()[(0, 0)], 1.0);
        assert_eq!(psi.matrix()[(1, 0)], 1.0);
        assert!((psi.matrix()[(0, 1)] - (-1.0_f64).exp()).abs() < 1e-12);
        assert!((psi.matrix()[(1, 1)] - (-2.0_f64).exp()).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn test_from_array2() {
        let array = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();

        let psi = Psi::from(array.clone());

        assert_eq!(psi.nsub(), 2);
        assert_eq!(psi.nspp(), 3);

        let m = psi.matrix();
        for i in 0..2 {
            for j in 0..3 {
                assert_eq!(m[(i, j)], array[[i, j]]);
            }
        }
    }

    #[test]
    fn test_from_array2_ref() {
        let array =
            Array2::from_shape_vec((3, 2), vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0]).unwrap();

        let psi = Psi::from(&array);

        assert_eq!(psi.nsub(), 3);
        assert_eq!(psi.nspp(), 2);

        let m = psi.matrix();
        for i in 0..3 {
            for j in 0..2 {
                assert_eq!(m[(i, j)], array[[i, j]]);
            }
        }
    }

    #[test]
    fn test_nsub() {
        let array =
            Array2::from_shape_vec((4, 2), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
        let psi = Psi::from(array);

        assert_eq!(psi.nsub(), 4);
    }

    #[test]
    fn test_nsub_empty() {
        let psi = Psi::new();
        assert_eq!(psi.nsub(), 0);
    }

    #[test]
    fn test_nsub_single_row() {
        let array = Array2::from_shape_vec((1, 3), vec![1.0, 2.0, 3.0]).unwrap();
        let psi = Psi::from(array);

        assert_eq!(psi.nsub(), 1);
    }

    #[test]
    fn test_nspp() {
        let array = Array2::from_shape_vec(
            (2, 5),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        )
        .unwrap();
        let psi = Psi::from(array);

        assert_eq!(psi.nspp(), 5);
    }

    #[test]
    fn test_nspp_empty() {
        let psi = Psi::new();
        assert_eq!(psi.nspp(), 0);
    }
}
