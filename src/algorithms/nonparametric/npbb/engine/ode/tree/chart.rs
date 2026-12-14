//! Coordinate preconditioning for nearly dependent parameter directions.
//! The numerical factorization only proposes a triangular map. All
//! coverage decisions, including the inverse box and contraction, are
//! made on the actual binary coefficients using outward arithmetic.
use super::{log_price, price, Cell, OdePatch, I};

pub(super) struct Chart {
    pub origin: Vec<f64>,
    pub map: Vec<Vec<f64>>,
    pub priority: Vec<f64>,
    order: Vec<usize>,
    region: Cell,
}

fn cut(x: &mut (f64, f64), y: I) -> bool {
    if y.is_valid() {
        x.0 = x.0.max(y.lower());
        x.1 = x.1.min(y.upper());
    }
    x.0 <= x.1
}

impl Chart {
    pub fn from_patch(patch: &OdePatch, q: &[I]) -> Option<(Self, Cell)> {
        let dim = patch.anchor().len();
        let logs = patch.anchor_logs().ok()?;
        let mut weights = logs
            .iter()
            .zip(q)
            .map(|(&l, &r)| l.midpoint() - r.midpoint())
            .collect::<Vec<_>>();
        let peak = weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for x in &mut weights {
            *x = (*x - peak).exp();
        }
        let metric = patch.slope_metric(&weights)?;
        if weights.len() != q.len() || dim != metric.len() {
            return None;
        }
        let chart = Self::propose(patch.bounds().to_vec(), patch.anchor().to_vec(), metric)?;
        let region = chart.inverse_box()?;
        Some((chart, region))
    }
    // Pivot columns in order of decreasing residual information.
    // The following Gram–Schmidt computation need not be accurate, but
    // the map it proposes must have a nonzero triangular diagonal.
    fn propose(region: Cell, origin: Vec<f64>, metric: Vec<Vec<f64>>) -> Option<Self> {
        let d = origin.len();
        let physical = (0..d)
            .map(|i| region[i].1 - region[i].0)
            .collect::<Vec<_>>();
        if physical.iter().any(|&v| !v.is_normal() || v <= 0.) {
            return None;
        }
        let dot = |u: &[f64], v: &[f64]| {
            u.iter()
                .enumerate()
                .map(|(i, &r)| r * metric[i].iter().zip(v).map(|(&x, &y)| x * y).sum::<f64>())
                .sum::<f64>()
        };
        let mut col = vec![vec![0.; d]; d];
        for i in 0..d {
            col[i][i] = physical[i];
        }
        let mut order = (0..d).collect::<Vec<_>>();
        let mut priority = Vec::with_capacity(d);
        let mut largest = 0.;
        let mut shear = 0.0_f64;
        for i in 0..d {
            let at =
                (i..d).max_by(|&a, &b| dot(&col[a], &col[a]).total_cmp(&dot(&col[b], &col[b])))?;
            order.swap(i, at);
            col.swap(i, at);
            let diag = dot(&col[i], &col[i]);
            if i == 0 {
                largest = diag;
            }
            if !diag.is_finite() || largest <= 0. {
                return None;
            }
            priority.push((diag / largest).max(0.01).sqrt());
            if diag < largest * 1e-6 {
                continue;
            }
            for j in i + 1..d {
                // Minimize the residual slope norm squared plus
                // c² times the pivot information divided by nine.
                // Keep mild damping to limit the extrapolation of
                // a sheared box beyond the physical domain.
                let c = (dot(&col[i], &col[j]) / diag).clamp(-1., 1.) * 0.9;
                for &k in &order[..=i] {
                    col[j][k] = (col[j][k] - c * col[i][k]).clamp(-physical[k], physical[k]);
                    shear = shear.max(col[j][k].abs() / physical[k]);
                }
            }
        }
        if shear < 0.2 {
            return None;
        }
        let map = (0..d)
            .map(|r| col.iter().map(|c| c[r]).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let chart = Self {
            origin,
            map,
            priority,
            order,
            region,
        };
        Some(chart)
    }
    fn off_diagonal(&self, row: usize, omit: usize, box_: &Cell) -> I {
        let mut total = I::point(self.origin[row]);
        for (j, &(a, b)) in box_.iter().enumerate() {
            let c = self.map[row][j];
            if j != omit && c != 0. {
                total = total + I::point(c) * I::new(a, b);
            }
        }
        total
    }
    fn solve(&self, row: usize, j: usize, box_: &Cell) -> I {
        let (lo, hi) = self.region[row];
        (I::new(lo, hi) - self.off_diagonal(row, j, box_)) / I::point(self.map[row][j])
    }
    fn inverse_box(&self) -> Option<Cell> {
        let d = self.origin.len();
        let mut result = vec![(0., 0.); d];
        let mut seen = vec![false; d];
        for (i, &row) in self.order.iter().enumerate().rev() {
            if seen[row]
                || self.map[row][..i].iter().any(|&k| k != 0.)
                || !self.map[row][i].is_normal()
            {
                return None;
            }
            seen[row] = true;
            let v = self.solve(row, i, &result);
            if !v.is_valid() || !v.contains(0.) || v.magnitude() > 8. {
                return None;
            }
            result[i] = (v.lower(), v.upper());
        }
        Some(result)
    }
    /// Project the chart onto the physical box on which the original
    /// patch was proved. The physical patch is never assumed to cover
    /// the chart's infeasible corners. On overflow leave that row broad.
    pub(super) fn physical(&self, cell: &Cell) -> Option<Cell> {
        let mut mapped = self.region.clone();
        for (i, p) in mapped.iter_mut().enumerate() {
            let v = self.off_diagonal(i, cell.len(), cell);
            if !cut(p, v) {
                return None;
            }
        }
        Some(mapped)
    }
    /// Gauss–Seidel contraction with each original row inequality.
    /// A failed arithmetic operation keeps the current interval.
    pub fn contract(&self, cell: &mut Cell) -> bool {
        for _ in 0..2 {
            for (i, &r) in self.order.iter().enumerate().rev() {
                for j in i..cell.len() {
                    if self.map[r][j] != 0. {
                        let t = self.solve(r, j, cell);
                        if !cut(&mut cell[j], t) {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    // Chart z = center + v, physical p = origin + M z. Each component
    // of (physical box - origin - M center) contains the feasible M v.
    // The limit arithmetic is outward, including after recentering.
    pub(super) fn slabs(&self, center: &[I], v: &[I]) -> Vec<price::Slab<'_>> {
        let mut slabs = vec![];
        for (pivot, &r) in self.order.iter().enumerate() {
            let row = &self.map[r];
            // A single-axis row was already handled by contraction.
            if row[pivot + 1..].iter().all(|&a| a == 0.) {
                continue;
            }
            let (lo, hi) = self.region[r];
            let mut limits = I::new(lo, hi) - I::point(self.origin[r]);
            let mut reach = I::ZERO;
            for ((&a, &c), &x) in row.iter().zip(center).zip(v) {
                if a != 0. {
                    limits = limits - I::point(a) * c;
                    reach = reach + I::point(a) * x;
                }
            }
            if limits.is_valid()
                && reach.is_valid()
                && (reach.lower() < limits.lower() || reach.upper() > limits.upper())
            {
                slabs.push(price::Slab { row, limits, pivot });
            }
        }
        slabs
    }

    pub fn price_cap(
        &self,
        patch: &OdePatch,
        cell: &[(f64, f64)],
        q: &[I],
        goal: f64,
        centered: bool,
    ) -> Option<f64> {
        let mut center = patch
            .anchor()
            .iter()
            .map(|&x| I::point(x))
            .collect::<Vec<_>>();
        let (scores, v) = if centered {
            // centered_scores uses the midpoint of the outward displacement,
            // which may differ from cell.midpoint() - patch.anchor().
            for (c, x) in center.iter_mut().zip(patch.displacement(cell).ok()?) {
                *c = *c + I::point(x.midpoint());
            }
            patch.centered_scores(cell).ok()?
        } else {
            // ode_chart_patch has no scale transformation. The ordinary
            // score polynomial uses z - anchor without any other shift.
            (patch.scores(cell).ok()?, patch.displacement(cell).ok()?)
        };
        let target = I::point(goal).fast_exp().lower();
        let slabs = self.slabs(&center, &v);
        let logs = scores.iter().map(|s| s.bound);
        let mut previous = price::bounded(&scores, q, &v, target, None, &slabs)
            .and_then(|p| {
                let l = I::point(p).ln();
                (p.is_normal() && l.is_valid()).then_some(l.upper())
            })
            .or_else(|| log_price(logs, q).map(I::upper));
        if !centered && previous.is_none_or(|u| u > goal) {
            if let Some(h) = price::tangent_cap(patch, &scores, q, &v, target, &slabs) {
                let t = I::point(h).ln();
                if t.is_valid() {
                    previous = Some(previous.unwrap_or(f64::INFINITY).min(t.upper()));
                }
            }
        }
        previous
    }

    /// A lower price belongs only to a site inside the original domain.
    /// The rounded forward image can be offered as a proposal. It must
    /// be independently evaluated before it can enter any population.
    pub fn feasible_image(&self, z: &[f64]) -> Option<Vec<f64>> {
        let cell = z.iter().copied().map(|x| (x, x)).collect();
        self.region
            .iter()
            .enumerate()
            .map(|(r, &(a, b))| {
                let p = self.off_diagonal(r, usize::MAX, &cell);
                (p.is_valid() && a <= p.lower() && p.upper() <= b).then(|| p.midpoint())
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn oblique_constraint_covers_active_face_after_recentring() -> anyhow::Result<()> {
        use crate::prelude::{
            AssayErrorModel, AssayErrorModels, Data, ErrorPoly, Subject, SubjectBuilderExt,
        };
        use pharmsol::regions::RegionalModel;
        let source = r#"
name = oblique
kind = ode
params = a,b,c,d,e
states = u
outputs = cp
init(u) = a
dx(u) = 0.0
out(cp) = u + 0.0*(b+c+d+e)
"#;
        let data = Data::new(vec![Subject::builder("p")
            .observation(0., 1.4, "cp")
            .build()]);
        let errors = AssayErrorModels::new().add(
            "cp",
            AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )?;
        let model = RegionalModel::new(source, &data, &errors, Default::default())?;
        let mut map = vec![vec![0.; 5]; 5];
        for (i, row) in map.iter_mut().enumerate() {
            row[i] = 1.;
        }
        map[0][1] = 0.5;
        map[0][2] = -0.25;
        let chart = Chart {
            origin: vec![1., 0.5, 0.5, 0.5, 0.5],
            map,
            priority: vec![1.; 5],
            order: (0..5).collect(),
            region: vec![(0., 1.); 5],
        };
        let cell = vec![(-1. / 32., 1. / 32.); 5];
        let patch = model.ode_chart_patch(&cell, &[0.; 5], &chart.origin, &chart.map)?;
        let q = patch.anchor_logs()?;
        let original = super::super::restricted(&patch, &cell, &q, -1., None).unwrap();
        let tight = chart.price_cap(&patch, &cell, &q, -1., false).unwrap();
        assert!(
            tight >= 0. && tight < original - 0.01,
            "upper={tight} original={original}"
        );
        // The shifted child excludes the anchor. It still includes a point
        // (1/128,-1/64,0,0,0) on the physical maximum a=1.
        let mut child = cell;
        child[0] = (1. / 128., 1. / 32.);
        child[1] = (-1. / 32., -1. / 64.);
        for translated in [false, true] {
            let h = chart
                .price_cap(&patch, &child, &q, -1., translated)
                .unwrap();
            assert!(
                (0. ..0.01).contains(&h),
                "translated={translated} upper={h}"
            );
        }
        Ok(())
    }

    #[test]
    fn preimage_and_children_keep_original_points_after_pivoting() {
        let region = vec![(-1., 1.), (-5., 3.), (0., 2.)];
        let c = Chart::propose(
            region.clone(),
            vec![0.4, -1.2, 0.2],
            vec![vec![2., 1., 0.5], vec![1., 1., 0.15], vec![0.5, 0.15, 0.5]],
        )
        .unwrap();
        assert_ne!(c.order[0], 0);
        let root = c.inverse_box().unwrap();
        for code in 0..125 {
            let x = (0..3)
                .map(|j| {
                    let (l, h) = region[j];
                    I::point(l + (h - l) * ((code / 5usize.pow(j as u32)) % 5) as f64 / 4.)
                })
                .collect::<Vec<_>>();
            let mut z = vec![(0., 0.); 3];
            for (i, &r) in c.order.iter().enumerate().rev() {
                let u = (x[r] - c.off_diagonal(r, i, &z)) / I::point(c.map[r][i]);
                z[i] = (u.lower(), u.upper());
            }
            let overlaps =
                |cell: &Cell| cell.iter().zip(&z).all(|((a, b), (l, h))| b >= l && a <= h);
            assert!(overlaps(&root));
            let mut live = vec![root.clone()];
            for j in (0..3).cycle().take(6) {
                let mut next = vec![];
                for mut v in live {
                    let mid = v[j].0.midpoint(v[j].1);
                    let mut w = v.clone();
                    v[j].0 = mid;
                    w[j].1 = mid;
                    for mut branch in [v, w] {
                        if c.contract(&mut branch) && overlaps(&branch) {
                            next.push(branch);
                        }
                    }
                }
                live = next;
                assert!(!live.is_empty());
            }
        }
    }

    #[test]
    fn inverse_and_projected_cells_include_all_physical_corners() {
        let d = 8;
        let order = vec![3usize, 7, 5, 0, 6, 2, 1, 4];
        for exponent in [-1022, -512, -1, 0, 400, 1020] {
            let s = 2f64.powi(exponent);
            let mut map = vec![vec![0.; d]; d];
            let mut upper = vec![vec![0.; d]; d];
            for (j, &row) in order.iter().enumerate() {
                for k in j..d {
                    let u = if j == k {
                        1.
                    } else if (j + k) % 2 == 0 {
                        0.25
                    } else {
                        -0.125
                    };
                    upper[j][k] = u;
                    map[row][k] = u * s;
                }
            }
            let chart = Chart {
                region: vec![(0., 2. * s); d],
                origin: vec![s; d],
                priority: vec![1.; d],
                order: order.clone(),
                map,
            };
            let root = chart.inverse_box().unwrap();
            for bits in 0..1usize << d {
                // Exact back-substitution uses dyadic fractions of at most
                // 21 binary places. Include every endpoint after contraction.
                let side = |i: usize| if bits & (1 << i) == 0 { -1.0 } else { 1.0 };
                let mut z = vec![0.; d];
                for i in (0..d).rev() {
                    z[i] = side(order[i]) - (i + 1..d).map(|k| upper[i][k] * z[k]).sum::<f64>();
                    assert!(root[i].0 <= z[i] && z[i] <= root[i].1);
                }
                let mut cell = root.clone();
                for j in 0..d {
                    if j % 2 == 0 {
                        cell[j].0 = z[j];
                    } else {
                        cell[j].1 = z[j];
                    }
                    assert!(chart.contract(&mut cell));
                    let mapped = chart.physical(&cell).unwrap();
                    for i in 0..d {
                        assert!(cell[i].0 <= z[i] && z[i] <= cell[i].1);
                        let x = s * (side(i) + 1.);
                        assert!(mapped[i].0 <= x && x <= mapped[i].1);
                    }
                }
            }
        }
    }
}
