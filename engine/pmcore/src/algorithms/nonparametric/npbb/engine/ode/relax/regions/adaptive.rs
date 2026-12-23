//! Spend the same number of closed shape intervals near the supplied
//! guides. The guides affect only the location of interior faces.
//! Even a wholly unvisited tail must remain part of the proof.
type Bounds = (f64, f64);

pub(super) fn repartition(mut cells: Vec<Bounds>, guides: &[f64]) -> Vec<Bounds> {
    let count = cells.len();
    let hits = |(lo, hi): Bounds| guides.iter().any(|&x| lo <= x && x <= hi);
    if count < 3 || !cells.iter().copied().any(hits) {
        return cells;
    }
    let used = cells.iter().copied().map(hits).collect::<Vec<_>>();
    // Preserve each occupied interval and one neighbor in either
    // direction. Only consecutive empty outer regions are coalesced.
    let mut previous_empty = false;
    let mut next: Vec<Bounds> = Vec::with_capacity(count);
    for (j, cell) in cells.drain(..).enumerate() {
        let empty = !used[j] && (j == 0 || !used[j - 1]) && (j + 1 == count || !used[j + 1]);
        if empty && previous_empty {
            if let Some(last) = next.last_mut() {
                last.1 = cell.1;
            }
        } else {
            next.push(cell);
        }
        previous_empty = empty;
    }
    while next.len() < count {
        let choice = next
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(j, (a, b))| {
                if !hits((a, b)) {
                    return None;
                }
                let m = a.sqrt() * b.sqrt();
                let x = if a < m && m < b { m } else { a.midpoint(b) };
                (a < x && x < b).then_some((j, x, b.ln() - a.ln()))
            })
            .max_by(|a, b| a.2.total_cmp(&b.2));
        let Some((j, x, _)) = choice else {
            break;
        };
        let hi = next[j].1;
        next[j].1 = x;
        next.insert(j + 1, (x, hi));
    }
    next
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn empty_tails_are_merged_but_still_present() {
        let original = (0..16)
            .map(|k| (2_f64.powi(k), 2_f64.powi(k + 1)))
            .collect::<Vec<_>>();
        let guides = [2_f64.powi(7), 350., 360., f64::NAN];
        let parts = repartition(original.clone(), &guides);
        assert_eq!(parts.len(), original.len());
        assert_eq!(parts.first().unwrap().0, 1.);
        assert_eq!(parts.last().unwrap().1, 65536.);
        assert!(parts.iter().all(|&(a, b)| a < b));
        assert!(parts.windows(2).all(|x| x[0].1 == x[1].0));
        assert!(
            parts
                .iter()
                .filter(|&&(a, b)| a >= 128. && b <= 512.)
                .count()
                > 2
        );
        for values in [vec![], vec![-10., 1e12], vec![f64::NAN]] {
            assert_eq!(repartition(original.clone(), &values), original);
        }
    }
    #[test]
    fn adjacent_floats_cannot_force_a_gap_or_a_degenerate_cut() {
        let mut a = 1.;
        let mut grid = vec![];
        for _ in 0..20 {
            let b = f64::next_up(a);
            grid.push((a, b));
            a = b;
        }
        let parts = repartition(grid, &[1., a]);
        assert_eq!(parts.first().unwrap().0, 1.);
        assert_eq!(parts.last().unwrap().1, a);
        assert!(parts.windows(2).all(|x| x[0].1 == x[1].0));
        assert!(parts.iter().all(|&(l, h)| l < h));
    }
}
