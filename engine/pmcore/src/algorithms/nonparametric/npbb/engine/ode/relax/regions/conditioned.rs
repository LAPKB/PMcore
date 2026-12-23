//! Further subdivide the normalized omitted interval *inside* the
//! price oracle. Retained boxes and reference rounds are unchanged.
use super::{
    super::pair::labels::{Curves, Label, LIMIT},
    ranges, Cell, Conflict, RegionalModel, Result,
};
use std::ops::Range;

const COUNT: usize = 12;
type LinkedCosts = (
    Vec<f64>,
    Vec<(usize, usize, [f64; 3])>,
    Vec<(usize, Vec<Vec<f64>>)>,
);
#[derive(Default)]
pub(super) struct Conditional {
    members: Vec<usize>,
    blocks: Vec<Range<usize>>,
    cells: Vec<Cell>,
    labels: Vec<Label>,
    images: Vec<Curves>,
}

impl Conditional {
    pub fn new(
        domain: &Cell,
        axis: Option<usize>,
        grid: Option<&[(f64, f64)]>,
        mut members: Vec<usize>,
        remaining: &mut usize,
    ) -> Self {
        let Some((axis, bins)) = axis.zip(grid) else {
            return Self::default();
        };
        // One independent storage allowance for conditional switches.
        // Never truncate the set of cells once a table is started.
        if members.is_empty() || members.len() > LIMIT || bins.len() * COUNT > 64 || bins.is_empty()
        {
            return Self::default();
        }
        // Charge actual table widths across the whole cover. Small
        // slabs leave room for crowded ones. Omitted group members
        // are always priced at their full independent upper.
        while bins.len() * COUNT * members.len().pow(3) > *remaining {
            members.pop();
        }
        if members.is_empty() {
            return Self::default();
        }
        let mut cells = vec![];
        let mut blocks = vec![];
        for &(l, h) in bins {
            let start = cells.len();
            // The outer bin has already been transformed using the
            // full physical pivot. Cover its entire normalized interval.
            let parts = if l < h {
                ranges(l, h, COUNT)
            } else {
                vec![(l, h)]
            };
            if parts.first().map(|r| r.0) != Some(l)
                || parts.last().map(|r| r.1) != Some(h)
                || parts.windows(2).any(|p| p[0].1 != p[1].0)
            {
                return Self::default();
            }
            for bounds in parts {
                let mut cell = domain.clone();
                cell[axis] = bounds;
                cells.push(cell);
            }
            blocks.push(start..cells.len());
        }
        *remaining -= cells.len() * members.len().pow(3);
        Self {
            members,
            blocks,
            cells,
            labels: vec![],
            images: vec![],
        }
    }

    pub fn collect(
        &mut self,
        model: &RegionalModel,
        outputs: &[usize],
        domains: &[Cell],
        budgets: &[usize],
    ) -> Result<LinkedCosts> {
        if self.cells.is_empty() {
            return Ok(model.ode_linked_convolution_profiles(outputs, domains, budgets)?);
        }
        let (g, p, a, labels) =
            model.ode_conditioned_convolution_profiles(outputs, domains, budgets, &self.cells)?;
        if labels.len() == self.cells.len()
            && labels
                .iter()
                .any(|(x, q)| !q.is_empty() || x.iter().any(|&v| v > 0.))
        {
            self.images = model.ode_shared_response_costs(outputs, &self.cells)?;
            self.labels = labels;
        }
        Ok((g, p, a))
    }

    pub fn mark(&self, local: &mut [bool]) {
        if !self.labels.is_empty() {
            for &j in &self.members {
                local[j] = true;
            }
        }
    }

    pub fn attach(
        &self,
        i: usize,
        cap: &mut Option<Conflict>,
        already: &[f64],
        simple: &[Vec<f64>],
        weighted: &[Vec<f64>],
        steep: &[Vec<f64>],
    ) {
        if self.labels.is_empty() {
            return;
        }
        if let Some(c) = cap {
            c.condition(
                &self.members,
                &self.labels[self.blocks[i].clone()],
                &self.images[self.blocks[i].clone()],
                already,
                [simple, weighted, steep],
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pooled_table_storage_keeps_every_subcell_after_dropping_members() {
        let bounds = [(0., 2.), (2., 4.)];
        let domain = vec![(0., 4.)];
        let mut budget = COUNT * 2 * (20_usize.pow(3) + 4_usize.pow(3));
        for n in [20, 4, 0] {
            let c = Conditional::new(
                &domain,
                Some(0),
                Some(&bounds),
                (0..25).collect(),
                &mut budget,
            );
            assert_eq!(c.members.len(), n);
            if n == 0 {
                assert!(c.cells.is_empty());
                continue;
            }
            assert_eq!(c.blocks.len(), 2);
            for (r, range) in c.blocks.iter().enumerate() {
                let cells = &c.cells[range.clone()];
                assert_eq!(cells.first().unwrap()[0].0, bounds[r].0);
                assert_eq!(cells.last().unwrap()[0].1, bounds[r].1);
                assert!(cells.windows(2).all(|p| p[0][0].1 == p[1][0].0));
            }
        }
        assert_eq!(budget, 0);
    }
}
