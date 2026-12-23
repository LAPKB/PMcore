//! Deterministic forest for a fixed dual price. The frontier contains
//! only subtrees carrying their own verified parent caps. Each epoch is
//! independent of the worker count. There is no cross-model cache.
use super::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::Mutex;

// Keep the frontier bounded. Each packet stores only its DFS path and
// the unvisited siblings. Large subtrees can be shared again as the
// number of active packets falls.
const WIDTH: usize = 131072;
const BATCH: usize = 128;
const QUANTUM: usize = 128;
const MAX_DEPTH: usize = 256;

#[derive(Clone, Debug)]
pub struct Shard {
    pub index: usize,
    pub range: [f64; 2],
    pub nodes: usize,
    pub depth: usize,
    pub pending: usize,
    pub unresolved: usize,
    /// Cap at any global maximizer in this slab. Infinite if unvisited.
    pub maximum: f64,
    pub(super) count: price::Count,
}

struct Task {
    state: chart::State,
    depth: usize,
    parent: f64,
}

struct Packet {
    slab: usize,
    serial: usize,
    priority: f64,
    stack: Vec<Task>,
}
impl Packet {
    fn new(slab: usize, serial: usize, stack: Vec<Task>) -> Self {
        let priority = stack.iter().map(|t| t.parent).fold(0., f64::max);
        Self {
            slab,
            serial,
            priority,
            stack,
        }
    }
}
impl PartialEq for Packet {
    fn eq(&self, other: &Self) -> bool {
        self.serial == other.serial
    }
}
impl Eq for Packet {}
impl Ord for Packet {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority
            .total_cmp(&other.priority)
            .then_with(|| other.serial.cmp(&self.serial))
    }
}
impl PartialOrd for Packet {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Shard {
    fn new(index: usize, range: [f64; 2]) -> Self {
        Self {
            index,
            range,
            nodes: 0,
            depth: 0,
            pending: 0,
            unresolved: 0,
            maximum: 0.,
            count: price::Count::default(),
        }
    }
    // A closure with a numerical bound is different from exclusion.
    // In particular a constrained quadratic can bound the price only
    // at a possible maximizer and that cap must enter the final maximum.
    fn admit(
        &mut self,
        step: price::Step,
        parent: f64,
        goal: f64,
    ) -> Result<Option<(usize, chart::State, f64)>> {
        ensure!(
            step.upper.is_finite() && parent > goal,
            "invalid upper price or parent"
        );
        let cap = step.upper.max(0.).min(parent);
        match step.decision {
            price::Decision::Bounded(value) => {
                ensure!(value.is_finite() && value <= goal, "invalid terminal price");
                self.maximum = self.maximum.max(value.max(0.).min(cap));
                Ok(None)
            }
            price::Decision::Excluded => Ok(None),
            price::Decision::Branch(axis, next) => {
                ensure!(cap > goal, "invalid pending price");
                Ok(Some((axis, next, cap)))
            }
        }
    }
    fn merge(&mut self, delta: &Self) {
        self.nodes += delta.nodes;
        self.depth = self.depth.max(delta.depth);
        self.maximum = self.maximum.max(delta.maximum);
        self.unresolved += delta.unresolved;
        self.pending += delta.pending;
        self.count.empty += delta.count.empty;
        self.count.separate += delta.count.separate;
        self.count.shared += delta.count.shared;
        self.count.projected += delta.count.projected;
        self.count.joined += delta.count.joined;
        self.count.constrained += delta.count.constrained;
        self.count.physical += delta.count.physical;
        self.count.nonstationary += delta.count.nonstationary;
        self.count.stationary_bound += delta.count.stationary_bound;
        for (u, n) in self.count.splits.iter_mut().zip(delta.count.splits) {
            *u += n;
        }
    }
}

fn visit(
    problem: &Problem,
    goal: f64,
    cache: &mut Cache,
    work: &mut Vec<Task>,
    stat: &mut Shard,
    quota: usize,
) -> Result<()> {
    ensure!(
        rounding_supported(),
        "unsupported arithmetic on proof worker"
    );
    for _ in 0..quota {
        let Some(Task {
            state: x,
            depth,
            parent,
        }) = work.pop()
        else {
            break;
        };
        let i = stat.index;
        stat.depth = stat.depth.max(depth);
        stat.nodes += 1;
        let Some(d) = problem
            .chart
            .contract(x, &problem.table, cache)
            .with_context(|| format!("invalid contraction at shard {i}, depth {depth}, {x:?}"))?
        else {
            stat.count.empty += 1;
            continue;
        };
        let step = problem
            .price(&d, goal, &mut stat.count)
            .with_context(|| format!("invalid price at shard {i}, depth {depth}, {x:?}"))?;
        let Some((axis, next, cap)) = stat.admit(step, parent, goal)? else {
            continue;
        };
        if depth == MAX_DEPTH || axis >= d.state.len() {
            // The interval is still priced. Retain it and explicitly
            // report why the requested accuracy was not reached.
            stat.pending += 1;
            stat.unresolved += 1;
            stat.maximum = stat.maximum.max(cap);
            continue;
        }
        let u = next[axis];
        let pivot = u.midpoint();
        ensure!(
            u.lower() < pivot && pivot < u.upper(),
            "invalid branch pivot"
        );
        let mut left = next;
        let mut right = next;
        left[axis] = I::new(u.lower(), pivot);
        right[axis] = I::new(pivot, u.upper());
        stat.count.splits[axis] += 1;
        work.push(Task {
            state: right,
            depth: depth + 1,
            parent: cap,
        });
        work.push(Task {
            state: left,
            depth: depth + 1,
            parent: cap,
        });
    }
    Ok(())
}

pub(super) fn run(problem: &Problem, goal: f64, settings: PhysicalOptions) -> Result<Vec<Shard>> {
    let n = settings.shards;
    let [l, h] = ends(problem.chart.root[0]);
    let mut bounds = vec![l];
    for i in 1..n {
        bounds.push(l + (h - l) * (i as f64 / n as f64));
    }
    bounds.push(h);
    ensure!(
        bounds.windows(2).all(|a| a[0] < a[1]),
        "log-anchor partition resolution"
    );
    let mut queue = BinaryHeap::new();
    let mut slabs = Vec::with_capacity(n);
    for i in 0..n {
        let mut state = problem.chart.root;
        state[0] = I::new(bounds[i], bounds[i + 1]);
        slabs.push(Shard::new(i, ends(state[0])));
        queue.push(Packet::new(
            i,
            i,
            vec![Task {
                state,
                depth: 0,
                parent: f64::INFINITY,
            }],
        ));
    }
    let mut serial = n;
    let mut left = settings.max_nodes;
    let mut open = n;
    let caches = (0..rayon::current_num_threads())
        .map(|_| Mutex::new(Cache::new()))
        .collect::<Vec<_>>();
    while left > 0 && !queue.is_empty() {
        let batch = queue.len().min(BATCH).min(left);
        let quota = if queue.len() < WIDTH || queue.peek().is_some_and(|p| p.priority.is_infinite())
        {
            1
        } else {
            QUANTUM.min(left / batch)
        };
        let jobs = (0..batch).map(|_| queue.pop().unwrap()).collect::<Vec<_>>();
        let results = jobs
            .into_par_iter()
            .map(|mut packet| -> Result<_> {
                let shard = packet.slab;
                let mut stat = Shard::new(shard, slabs[shard].range);
                let worker = rayon::current_thread_index().unwrap_or(0);
                let mut cache = caches[worker]
                    .lock()
                    .map_err(|_| anyhow::anyhow!("invalid worker cache"))?;
                visit(
                    problem,
                    goal,
                    &mut cache,
                    &mut packet.stack,
                    &mut stat,
                    quota,
                )?;
                Ok((stat, packet.stack))
            })
            .collect::<Result<Vec<_>>>()?;
        for (stat, mut stack) in results {
            left -= stat.nodes;
            let shard = stat.index;
            slabs[shard].merge(&stat);
            open += 2 * stat.count.splits.iter().sum::<usize>() + stat.unresolved;
            open -= stat.nodes;
            if stack.len() > 1 && queue.len() < WIDTH {
                let other = stack.split_off(stack.len() / 2);
                queue.push(Packet::new(shard, serial, other));
                serial += 1;
            }
            if !stack.is_empty() {
                queue.push(Packet::new(shard, serial, stack));
                serial += 1;
            }
        }
    }
    for packet in queue {
        let s = &mut slabs[packet.slab];
        s.maximum = s.maximum.max(packet.priority);
        s.pending += packet.stack.len();
    }
    for s in &slabs {
        let split = s.count.splits.iter().sum::<usize>();
        ensure!(
            s.nodes - s.unresolved + s.pending == 2 * split + 1
                && s.nodes
                    == split
                        + s.unresolved
                        + s.count.empty
                        + s.count.shared
                        + s.count.projected
                        + s.count.joined
                        + s.count.constrained
                        + s.count.separate
                        + s.count.physical
                        + s.count.nonstationary
                        + s.count.stationary_bound,
            "inconsistent proof accounting for shard {}",
            s.index
        );
    }
    ensure!(
        open == slabs.iter().map(|s| s.pending).sum::<usize>(),
        "unaccounted regions"
    );
    Ok(slabs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use price::{Decision, Step};

    #[test]
    fn stationary_price_survives_frontier_accounting() -> Result<()> {
        // The ordinary cap fails the goal. The restricted cap bounds a
        // possible maximizer and is the largest price in this slab.
        let mut slab = Shard::new(0, [0., 1.]);
        let mut batch = slab.clone();
        let goal = 4.;
        for (price, decision) in [
            (2., Decision::Bounded(2.)),
            (7., Decision::Bounded(3.75)),
            (9., Decision::Excluded),
        ] {
            assert!(batch
                .admit(
                    Step {
                        upper: price,
                        decision
                    },
                    10.,
                    goal
                )?
                .is_none());
        }
        slab.merge(&batch);
        assert_eq!(slab.maximum, 3.75);
        let invalid = Step {
            upper: 7.,
            decision: Decision::Bounded(5.),
        };
        assert!(slab.admit(invalid, 10., goal).is_err());
        Ok(())
    }
}
