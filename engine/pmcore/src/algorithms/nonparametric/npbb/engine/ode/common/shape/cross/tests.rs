use super::super::{cases, Censor, Target};
use super::*;

fn sample(y: &[f64]) -> Site {
    Site {
        baseline: 0.,
        target: y
            .iter()
            .map(|&x| Target {
                y: I::point(x),
                variance: I::ONE,
                censor: Censor::None,
            })
            .collect(),
    }
}
fn at(row: &Row, y: &[f64]) -> I {
    row.0
        .iter()
        .fold(I::ZERO, |z, &(i, c)| z + c * I::point(y[i]))
}

#[test]
fn irregular_secants_all_have_the_same_units() {
    let d = [(0, 0.), (1, 2.), (2, 7.), (3, 8.)];
    let x = [16., 9., 0.25, 0., 4.];
    let w = window(&d, 4, 10., 6.).unwrap();
    // At t=4 the secant between 2 and 7 is 5.5.
    assert!(at(&w.minus, &x).contains(1.5));
    assert_eq!(w.plus.len(), 3);
    for upper in &w.plus {
        assert!(at(upper, &x).lower() >= 0.);
    }
    assert!(window(&d, 4, 10., 10_f64.next_up()).is_none());
    assert!(window(&d, 4, 10., f64::INFINITY).is_none());
    // An apparent rounded equality cannot certify inclusion.
    assert!(window(&d, 4, 8., -f64::from_bits(1)).is_none());
}

#[test]
fn branch_floors_survive_censoring_and_collapsed_cases() {
    let shape = OdePulseShape {
        decay: vec![(0, 0.), (1, 1.), (2, 2.), (3, 3.), (4, 4.)],
        redose: vec![(4, 4.), (5, 5.), (6, 6.), (7, 7.)],
    };
    // Offset 4 gives strict + - + and starts with a nonpositive sign
    // for the original difference. No old order constraint is violated.
    let mut raw = vec![sample(&[8., 6., 4., 2., 1., 7., 3., 2.8])];
    let mut other = raw[0].clone();
    other.target[0].censor = Censor::BLOQ;
    raw.push(other);
    let initial = cases(&raw, &shape).unwrap();
    assert!(initial.iter().any(|a| a[0].baseline == 0.));
    let b = floors(&raw, &shape, &initial).unwrap();
    assert!(b[0] > 0.);
    assert!(b[1] >= 0. && b[1] <= b[0] + 1e-8);
    assert!(floors(&raw, &shape, &initial[..1]).is_none());
    let mut duplicate = shape.clone();
    duplicate.redose[1].1 = 4.;
    assert!(floors(&raw, &duplicate, &initial).is_none());
}

const TIMES: [usize; 19] = [
    4, 5, 8, 11, 19, 24, 28, 30, 31, 32, 34, 37, 43, 45, 46, 49, 56, 60, 65,
];
type State = [f64; 3];
// Independent RK4 control, unrelated to the interval and shape code.
fn response(p: [f64; 11], steps: usize, rect: bool) -> Vec<f64> {
    let [a, b, d, g, v, h, w, l, k, extra, dose] = p;
    let field = |[x, y, z]: State, u: f64| -> State {
        [
            u + b * y + k * z - (a + g) * x - v * x / (h + x) - w * x / (l + x),
            a * x - (b + d) * y,
            -(k + extra) * z,
        ]
    };
    let mut x = [if rect { 0. } else { 1.5 }, 0., 0.];
    let dt = 1. / steps as f64;
    let add = |x: State, v: State, q: f64| -> State { std::array::from_fn(|i| x[i] + q * v[i]) };
    let mut out = vec![];
    for j in 0..steps * 65 / 8 {
        if j == 4 * steps {
            x[2] += dose;
        }
        let u = if rect && j < steps / 2 { 3. } else { 0. };
        let k1 = field(x, u);
        let k2 = field(add(x, k1, dt / 2.), u);
        let k3 = field(add(x, k2, dt / 2.), u);
        let k4 = field(add(x, k3, dt), u);
        x = std::array::from_fn(|i| x[i] + dt * (k1[i] + 2. * k2[i] + 2. * k3[i] + k4[i]) / 6.);
        if 8 * (j + 1) == steps * TIMES[out.len()] {
            out.push(x[0]);
        }
    }
    out
}

#[test]
fn interval_branches_agree_with_nonlinear_traces() {
    let mut seed = 0x4513_7733_u64;
    let mut r = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 12) as f64 * 2f64.powi(-52)
    };
    let mut counts = [0usize; 3];
    for run in 0..144 {
        let mut p = [
            2. * r(),
            2. * r(),
            2. * r(),
            r(),
            r(),
            0.125 + r(),
            r(),
            0.25 + r(),
            3. * r(),
            r(),
            3. * r(),
        ];
        match run % 12 {
            0 => p[1] = 0.,
            1 => p[0] = 0.,
            2 => p[2] = 0.,
            3 => {
                p[4] = 0.;
                p[6] = 0.;
            }
            4 => p[8] = 0.,
            5 => {
                p[8] = p[1] + p[2];
                p[9] = 0.;
            }
            6 => {
                p[1] = 0.1;
                p[2] = 1.9;
                p[8] = 1.;
                p[9] = 0.;
            }
            7 => {
                p[3] = 0.;
                p[4] = 0.;
                p[6] = 0.;
            }
            8 => {
                p[1] = 0.;
                p[2] = 0.;
            }
            9 => p[10] = 0.,
            _ => (),
        }
        let x = response(p, 512, run % 3 == 0);
        let coarse = response(p, 256, run % 3 == 0);
        assert!(x.iter().zip(coarse).all(|(&a, b)| (a - b).abs() < 2e-8));
        let raw = sample(&x);
        let s = if run % 2 == 0 { 1. } else { 0.125 };
        let t = TIMES
            .iter()
            .enumerate()
            .map(|(i, &t)| (i, s * t as f64))
            .collect::<Vec<_>>();
        let shape = OdePulseShape {
            decay: t[..10].to_vec(),
            redose: t[if run % 5 == 1 { 10 } else { 9 }..].to_vec(),
        };
        let ofs = offsets(&shape);
        let x2 = x.iter().map(|z| z * z).collect::<Vec<_>>();
        let sq = quadratic::required(&shape);
        for row in &sq {
            assert!(at(row, &x2).upper() >= -1e-8, "{p:?}");
        }
        let mut shifted = sample(
            &x.iter()
                .enumerate()
                .map(|(i, &v)| v + (0.75 * (i % 3) as f64 - 0.65))
                .collect::<Vec<_>>(),
        );
        for (i, c) in shifted.target.iter_mut().enumerate() {
            c.variance = I::point(0.2 + 0.07 * (i % 7) as f64);
            c.censor = match (i + run) % 13 {
                0 => Censor::BLOQ,
                1 => Censor::ALOQ,
                _ => Censor::None,
            };
        }
        let moved = quadratic::balance(&shifted, &constraints(&shape).unwrap(), &sq).unwrap();
        assert!(score(&moved, &x) <= score(&shifted, &x) + 1e-7, "{p:?}");
        for fast in [false, true] {
            let k = p[8] + p[9];
            let b = p[1] + p[2];
            if (fast && k < b) || (!fast && k > b) {
                continue;
            }
            counts[fast as usize] += 1;
            assert!(chord(&ofs, &raw, fast, 1e-7).is_none(), "{p:?}");
            let peak = shape
                .redose
                .iter()
                .enumerate()
                .max_by(|a, b| x[a.1 .0].total_cmp(&x[b.1 .0]))
                .unwrap()
                .0;
            if fast {
                assert!(trough(&shape.redose, peak, &raw, 1e-7).is_none());
            }
            for _ in 0..4 {
                let disturbed = sample(&x.iter().map(|v| v + r() - 0.5).collect::<Vec<_>>());
                let mut options = vec![chord(&ofs, &disturbed, fast, 1e-7)];
                if fast {
                    options.push(trough(&shape.redose, peak, &disturbed, 1e-7));
                    let terminal = quadratic::post(&shape, peak);
                    let split = quadratic::increasing(&terminal, &disturbed, 1e-7);
                    if let Some(disjunction) = split {
                        assert!(
                            disjunction.iter().any(|row| at(row, &x2).upper() >= -1e-7),
                            "{p:?}"
                        );
                    }
                } else if let Some((v, t)) = turns(&shape.redose, &x) {
                    options.push(slow::declining(&shape.redose, v, t, &disturbed, 1e-7));
                }
                for split in options.into_iter().flatten() {
                    counts[2] += 1;
                    assert!(
                        split.iter().any(|row| at(row, &x).upper() >= -1e-7),
                        "{p:?}"
                    );
                }
            }
        }
    }
    assert!(
        counts[0] > 20 && counts[1] > 20 && counts[2] > 500,
        "{counts:?}"
    );
}
fn score(site: &Site, x: &[f64]) -> f64 {
    let mut total = site.baseline;
    for (r, &y) in site.target.iter().zip(x) {
        let t = r.y.midpoint() - y;
        let v = match r.censor {
            Censor::BLOQ => t.min(0.),
            Censor::ALOQ => t.max(0.),
            Censor::None => t,
        };
        total += 0.5 * v * v / r.variance.midpoint();
    }
    total
}
fn turns(post: &[(usize, f64)], x: &[f64]) -> Option<(usize, usize)> {
    for i in 0..post.len() {
        for j in i + 1..post.len() {
            if post.windows(2).enumerate().all(|(k, t)| {
                let d = x[t[1].0] - x[t[0].0];
                if (i..j).contains(&k) {
                    d >= -1e-12
                } else {
                    d <= 1e-12
                }
            }) {
                return Some((i, j));
            }
        }
    }
    None
}
#[test]
fn square_displacement_respects_the_fixed_assay() {
    let shape = OdePulseShape {
        decay: vec![(0, 1.), (1, 2.), (2, 3.), (3, 4.)],
        redose: vec![],
    };
    let raw = sample(&[6., 5., 4., 3.9]);
    let linear = constraints(&shape).unwrap();
    let square = quadratic::required(&shape);
    assert_eq!(shift(&raw, &linear).unwrap().baseline, 0.);
    let moved = quadratic::balance(&raw, &linear, &square).unwrap();
    assert!(moved.baseline > 0.);
    for n in 0..100 {
        let x = std::array::from_fn::<_, 4, _>(|j| 6. * (-0.02 * j as f64 * n as f64).exp());
        assert!(score(&moved, &x) <= score(&raw, &x) + 1e-9);
    }
    let mut mixed = raw.clone();
    mixed.target[1].censor = Censor::BLOQ;
    assert_eq!(
        quadratic::balance(&mixed, &linear, &square)
            .unwrap()
            .baseline,
        0.
    );
}

#[test]
fn terminal_branches_require_their_own_hypotheses() {
    let y = [2., 4., 3.9, 3.8, 3.2, 3.15, 2.95, 2.75, 2.15];
    let times = y
        .iter()
        .enumerate()
        .map(|(i, _)| (i, i as f64))
        .collect::<Vec<_>>();
    let shape = OdePulseShape {
        decay: vec![],
        redose: times.clone(),
    };
    let raw = sample(&y);
    let series = quadratic::post(&shape, 1);
    let branches = quadratic::increasing(&series, &raw, 1e-7).unwrap();
    assert_eq!(branches.len(), 2);
    let slow = slow::declining(&times, 0, 1, &raw, 1e-7).unwrap();
    assert_eq!(slow.len(), 5);
    assert!(slow::declining(&times, 0, 0, &raw, 1e-7).is_none());
    let mut irregular = shape.clone();
    irregular.redose[5].1 = 5.1;
    let x = quadratic::post(&irregular, 1);
    // The witness includes a pair of overlapping unequal-width windows.
    assert!(x
        .windows(2)
        .any(|pair| quadratic::increasing(pair, &raw, 1e-7).is_some()));
}

#[test]
fn irregular_knot_insertions_preserve_alternating_sign_order() {
    let t = [0., 0.125, 0.5, 1.125, 1.25, 1.375, 2., 4., 5.125, 6., 6.5];
    let knots = t.iter().copied().enumerate().collect::<Vec<_>>();
    let f = [2., 4., 1., 7., 6., 3., 1., 2., 9., 8., 5.];
    for z in knots.windows(5) {
        for j in 1..4 {
            let retained = z
                .iter()
                .copied()
                .filter(|a| a.0 != z[j].0)
                .collect::<Vec<_>>();
            let before = at(&quadratic::third(&retained, 1.).unwrap(), &f);
            let left = at(&quadratic::third(&z[..4], 1.).unwrap(), &f);
            let right = at(&quadratic::third(&z[1..], 1.).unwrap(), &f);
            let (a, b, u) = (I::point(z[0].1), I::point(z[4].1), I::point(z[j].1));
            let err = before - ((u - a) * left + (b - u) * right) / (b - a);
            assert!(err.contains(0.));
        }
    }
    // f(t)=C-(t-c)^4 has f'''(t)=24(c-t), a single downward change.
    for j in 1..32 {
        let c = j as f64 / 5.;
        let y = t.map(|u| (4096. - (u - c).powi(4)).sqrt());
        let rows = knots
            .windows(4)
            .map(|w| quadratic::third(w, 1.).unwrap())
            .collect::<Vec<_>>();
        let mut negative = false;
        for row in &rows {
            let sign = at(row, &y.map(|x| x * x));
            if sign.upper() < -1e-7 {
                negative = true;
            }
            if negative {
                assert!(sign.lower() <= 1e-7);
            }
        }
        assert!(quadratic::increasing(&rows, &sample(&y), 1e-7).is_none());
    }
}

// Independent analytic readouts for redosing a one-compartment model,
// including exact, nearly equal and zero absorption/removal rates.
fn closed(t: f64, regime: usize) -> f64 {
    let (a, k, pulse, other): (f64, f64, f64, f64) = match regime % 8 {
        0 => (0., 0., 0., 1.),
        1 => (0., 0., 2., 0.),
        2 => (0.5, 0.5, 2., 5.),
        3 => (0.5, 0.5f64.next_up(), 1., 2.),
        4 => (0.5, 0.5f64.next_down(), 1., 2.),
        5 => (0., 0.125, 0., 2.),
        6 => (4., 0.03125, 1., 2.),
        _ => (0.03125, 4., 1., 2.),
    };
    let s = (t - 2.).max(0.);
    let diff = (a - k).abs();
    let mix = if diff == 0. {
        s
    } else {
        -(-diff * s).exp_m1() / diff
    };
    pulse * (-a * t).exp() + other * k * (-a.min(k) * s).exp() * mix
}

#[test]
fn shared_prices_cover_analytic_laws_across_clock_and_assay_scales() {
    use super::super::super::{block_with, joint_costs};
    let mut seed = 0x488b_ba41_3794u64;
    let mut rand = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 12) as f64 * 2f64.powi(-52)
    };
    let mut counts = [0usize; 3];
    for run in 0..40 {
        let d = 2f64.powi([0, -100, 100, -370, 370][run % 5]);
        let gain = 2f64.powi([0, 105, -105, 0, 350, -350, 0, 0][run / 5]);
        let mut times = [
            0., 0.125, 0.25, 1., 2., 2.25, 2.875, 3., 3.5, 4., 5.625, 6., 9.,
        ];
        if run % 3 == 0 {
            times[1] = 0.25_f64.next_down();
            times[8] = 3_f64.next_up();
        }
        let clock = times
            .iter()
            .enumerate()
            .map(|(i, &t)| (i, d * t))
            .collect::<Vec<_>>();
        let design = OdePulseShape {
            decay: clock[..5].to_vec(),
            redose: clock[if run % 4 == 0 { 5 } else { 4 }..].to_vec(),
        };
        let xs = (0..8)
            .map(|p| times.map(|t| gain * closed(t, p)))
            .collect::<Vec<_>>();
        let raw = (0..3)
            .map(|i| {
                let mut s = sample(&xs[(i + run) % 8]);
                for (j, u) in s.target.iter_mut().enumerate() {
                    let sd = gain * (0.1 + rand());
                    u.variance = I::point(sd).square();
                    u.y = I::point(u.y.lower() + sd * (4. * rand() - 2.));
                    u.censor = match (i + 3 * j + run) % 8 {
                        0 => Censor::BLOQ,
                        1 => Censor::ALOQ,
                        _ => Censor::None,
                    };
                }
                s
            })
            .collect::<Vec<_>>();
        let feasible = raw
            .iter()
            .map(|s| xs.iter().map(|x| score(s, x)).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let mixture = feasible
            .iter()
            .map(|v| {
                let minimum = v.iter().copied().fold(f64::INFINITY, f64::min);
                minimum
                    - (v.iter().map(|x| (minimum - x).exp()).sum::<f64>() / xs.len() as f64).ln()
            })
            .sum::<f64>();
        assert!(mixture.is_finite());
        let Some(stages) = cases(&raw, &design) else {
            continue;
        };
        let Some(table) = joint_costs(&stages) else {
            continue;
        };
        counts[0] += 1;
        for (i, b) in [
            floors(&raw, &design, &stages),
            higher(&raw, &design, &stages),
        ]
        .into_iter()
        .enumerate()
        {
            let Some(b) = b else { continue };
            for (&floor, v) in b.iter().zip(&feasible) {
                assert!(
                    v.iter().all(|&x| floor <= x + 1e-8 * (1. + x)),
                    "{run}, {i}, {floor} vs {v:?}"
                );
            }
            if let Some((loss, _)) = block_with(&table, b) {
                assert!(
                    loss <= mixture + 1e-8 * (1. + mixture),
                    "{run}, {i}, {loss} > {mixture}"
                );
                counts[i + 1] += 1;
            }
        }
    }
    assert!(counts.into_iter().all(|x| x >= 20), "{counts:?}");
    eprintln!("successful analytic controls {counts:?}");
}
