//! Store a single immutable placeholder for omitted rows of a partial
//! derivative table. An offset records whether a row was actually
//! simulated. It must survive reference changes and failed refreshes.
use super::Derivatives;

#[derive(Clone)]
pub(super) struct DerivativeTable {
    rows: Vec<Derivatives>,
    // Dense tables use physical patient order with no indirection.
    // In a partial table index zero is reserved for the placeholder.
    offsets: Option<Vec<usize>>,
}

impl From<Vec<Derivatives>> for DerivativeTable {
    fn from(rows: Vec<Derivatives>) -> Self {
        Self {
            rows,
            offsets: None,
        }
    }
}

impl FromIterator<Derivatives> for DerivativeTable {
    fn from_iter<I: IntoIterator<Item = Derivatives>>(it: I) -> Self {
        Vec::from_iter(it).into()
    }
}

impl DerivativeTable {
    pub(super) fn partial(n: usize, d: usize) -> Self {
        let zero = Derivatives {
            gradient: vec![0.; d],
            hessian: vec![0.; d * (d + 1) / 2],
        };
        Self {
            rows: vec![zero],
            offsets: Some(vec![0; n]),
        }
    }

    pub(super) fn offsets(&self) -> Option<&[usize]> {
        self.offsets.as_deref()
    }

    pub(super) fn len(&self) -> usize {
        self.offsets
            .as_ref()
            .map_or_else(|| self.rows.len(), Vec::len)
    }

    /// Keep the original accumulation order even when rows were
    /// simulated in separate batches and added out of patient order.
    pub(super) fn iter(&self) -> impl ExactSizeIterator<Item = &Derivatives> {
        (0..self.len()).map(|i| &self[i])
    }

    pub(super) fn set(&mut self, patient: usize, value: Derivatives) {
        let slot = if let Some(offsets) = &mut self.offsets {
            if offsets[patient] == 0 {
                offsets[patient] = self.rows.len();
                self.rows.push(value);
                return;
            }
            offsets[patient]
        } else {
            patient
        };
        self.rows[slot] = value;
    }

    #[cfg(test)]
    pub(super) fn dense_rows_mut(&mut self) -> &mut [Derivatives] {
        assert!(self.offsets.is_none());
        &mut self.rows
    }
}

impl std::ops::Index<usize> for DerivativeTable {
    type Output = Derivatives;

    fn index(&self, patient: usize) -> &Self::Output {
        let slot = self
            .offsets
            .as_ref()
            .map_or(patient, |offsets| offsets[patient]);
        &self.rows[slot]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn row(x: f64) -> Derivatives {
        Derivatives {
            gradient: vec![x, 2. * x],
            hessian: vec![x, -x, 0.],
        }
    }
    #[test]
    fn missing_rows_share_only_zero_storage_and_refresh_preserves_order() {
        let mut a = DerivativeTable::partial(300, 2);
        assert!(std::ptr::eq(&a[0], &a[299]));
        a.set(242, row(-1.));
        a.set(3, row(3.));
        a.set(20, row(0.));
        a.set(3, row(-2.));
        assert_eq!(a.rows.len(), 4);
        assert_eq!(a.len(), 300);
        assert_eq!(a[3].gradient[0], -2.);
        assert_ne!(a.offsets().unwrap()[20], 0);
        assert_eq!(a.offsets().unwrap()[19], 0);
        assert!(!std::ptr::eq(&a[0], &a[20]));
        let mut dense = (0..300).map(|_| row(0.)).collect::<DerivativeTable>();
        for (i, v) in [(242, -1.), (3, -2.)] {
            dense.set(i, row(v));
        }
        assert!(dense.offsets().is_none());
        assert_eq!(a.iter().len(), dense.iter().len());
        for (x, y) in a.iter().zip(dense.iter()) {
            assert_eq!(x.gradient, y.gradient);
            assert_eq!(x.hessian, y.hessian);
        }
    }
}
