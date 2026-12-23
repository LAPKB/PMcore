//! Disjoint band indices with shared real boundaries. One subinterval for
//! each physical rate. At least one child contains any represented tuple.
use super::{loss::on_region, table::Table, Row};

#[derive(Clone, Debug)]
pub(super) struct Region {
    pub bands: Vec<(usize, usize)>,
}

impl Region {
    pub fn contains(&self, k: usize) -> bool {
        self.bands.iter().any(|&(a, b)| a <= k && k <= b)
    }
    fn priority(&self) -> (usize, usize) {
        self.bands
            .iter()
            .enumerate()
            .map(|(i, &(l, r))| (r - l, i))
            .max()
            .unwrap()
    }
    fn split(mut self) -> Option<(Self, Self)> {
        let (w, i) = self.priority();
        if w == 0 {
            return None;
        }
        let cut = self.bands[i].0 + w / 2;
        let mut left = self.clone();
        left.bands[i].1 = cut;
        self.bands[i].0 = cut + 1;
        Some((left, self))
    }
}
// Heap order is by smallest verified loss, largest band span, largest
// component index, then earliest child. All cells have a finite floor.
struct Cell {
    region: Region,
    lower: f64,
    priority: (usize, usize),
    sequence: usize,
}
impl PartialEq for Cell {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for Cell {}
impl PartialOrd for Cell {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Cell {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .lower
            .total_cmp(&self.lower)
            .then_with(|| self.priority.cmp(&other.priority))
            .then_with(|| other.sequence.cmp(&self.sequence))
    }
}
pub(super) struct Search<'a> {
    pub table: &'a Table,
    pub rows: &'a [&'a Row],
    pub log: bool,
    pub inputs: &'a [(f64, f64)],
    pub grid: &'a [Vec<f64>],
}
impl Search<'_> {
    fn lower(&self, region: &Region) -> Option<f64> {
        let cols = dictionary(self.table, region, self.grid, self.inputs, self.log);
        on_region(
            self.table,
            self.rows,
            self.log,
            self.inputs,
            &cols,
            Some(region),
        )
    }
    pub fn refine(&self, prior: Option<f64>, limit: usize, goal: f64) -> Option<(f64, usize)> {
        if limit == 0 || prior.is_some_and(|x| x >= goal) {
            return prior.map(|v| (v, 0));
        }
        let root = self.table.root();
        let lower = match (prior, self.lower(&root)) {
            (Some(a), Some(b)) => a.max(b),
            (a, b) => a.or(b)?,
        };
        let mut frontier = std::collections::BinaryHeap::new();
        frontier.push(Cell {
            lower,
            priority: root.priority(),
            region: root,
            sequence: 0,
        });
        for used in 0..limit {
            let cell = frontier.pop()?;
            if cell.lower >= goal || cell.priority.0 == 0 {
                return Some((cell.lower, used));
            }
            let (left, right) = cell.region.split()?;
            for (i, region) in [left, right].into_iter().enumerate() {
                // Inherit even if an optional numerical solve fails.
                let lower = self.lower(&region).unwrap_or(0.).max(cell.lower);
                frontier.push(Cell {
                    lower,
                    priority: region.priority(),
                    region,
                    sequence: 2 * used + i + 1,
                });
            }
        }
        Some((frontier.peek()?.lower, limit))
    }
}
// Approximate column generation. A candidate column uses one sampled
// rate per component and one shared coefficient vector. No sample or
// optimizer result is used directly as an inequality.
fn dictionary(
    table: &Table,
    r: &Region,
    grid: &[Vec<f64>],
    inputs: &[(f64, f64)],
    log: bool,
) -> Vec<Vec<f64>> {
    let mut keys = vec![];
    let mut cols = Vec::new();
    let mut ids = r
        .bands
        .iter()
        .map(|&(l, u)| 2 * (l + u + 1))
        .collect::<Vec<_>>();
    let n = inputs.len();
    let mut prices = vec![0.; grid.len()];
    let vertices = &table.vertices;
    for step in 0..16 {
        let v = if step == 0 {
            0
        } else {
            let Some(t) = super::propose::project(&cols, inputs, log) else {
                break;
            };
            let a = inputs
                .iter()
                .zip(&t)
                .map(|(&(y, w), &x)| w * w * x * if log { (-y - x).exp() } else { 1. })
                .collect::<Vec<_>>();
            for (idx, p) in prices.iter_mut().enumerate() {
                if r.contains((idx / 4).min(table.segments() - 1))
                    || (idx % 4 == 0 && idx > 0 && r.contains(idx / 4 - 1))
                {
                    *p = grid[idx].iter().zip(&a).map(|(u, v)| u * v).sum()
                }
            }
            for (slot, &(l, h)) in ids.iter_mut().zip(&r.bands) {
                *slot = (4 * l..=4 * (h + 1))
                    .min_by(|&i, &j| prices[i].total_cmp(&prices[j]))
                    .unwrap();
            }
            let price = |i: usize| {
                vertices[i]
                    .iter()
                    .zip(&ids)
                    .map(|(c, &k)| c.midpoint() * prices[k])
                    .sum::<f64>()
            };
            let j = (0..vertices.len())
                .min_by(|&i, &j| price(i).total_cmp(&price(j)))
                .unwrap();
            if price(j) >= -1e-10 {
                break;
            }
            j
        };
        let key = (v, ids.clone());
        if keys.contains(&key) {
            break;
        }
        keys.push(key);
        let mut sum = vec![0.; n];
        for (&c, &idx) in vertices[v].iter().zip(&ids) {
            for (x, y) in sum.iter_mut().zip(&grid[idx]) {
                *x += c.midpoint() * y
            }
        }
        cols.push(sum);
    }
    cols
}
