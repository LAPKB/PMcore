use super::*;

// For |x|, |y|, |z| <= 1 either face alone allows x=1. Together
// x+y+z<=0 and y+z>=0 force x<=0. The origin attains zero.
#[test]
fn two_faces_can_be_essential_even_for_a_linear_price() {
    for d in [3, 4, 5, 8, 10] {
        let mut f = Majorant::new(d, d * (d + 1) / 2);
        f.linear[0] = I::ONE;
        let mut a = vec![0.; d];
        let mut b = a.clone();
        a[..3].fill(1.);
        b[1..3].fill(1.);
        let s = [
            Slab {
                row: &a,
                pivot: 0,
                limits: I::new(-3., 0.),
            },
            Slab {
                row: &b,
                pivot: 1,
                limits: I::new(0., 2.),
            },
        ];
        let v = vec![I::symmetric(1.); d];
        assert!(f.cap(&v, None).unwrap() >= 1.);
        for slab in &s {
            if let Some(h) = cap(&f, &v, std::slice::from_ref(slab), 0.) {
                assert!(h >= 1.);
            }
        }
        let u = cap(&f, &v, &s, 0.).unwrap();
        assert!((0. ..1e-12).contains(&u), "d={d} u={u}");
    }
}

#[test]
fn mixed_sign_envelopes_remain_above_every_feasible_lattice_value() {
    // Dyadic coefficients and points make the reference evaluations exact.
    let d = 5;
    let r = [1., -0.5, 0.125, -1., 0.25];
    let t = [0., 1., 0.25, 0., -0.5];
    let s = [
        Slab {
            row: &r,
            pivot: 0,
            limits: I::new(-2., 0.25),
        },
        Slab {
            row: &t,
            pivot: 1,
            limits: I::new(-0.125, 2.),
        },
    ];
    let mut seed = 0xC0FFEE_u64;
    let mut number = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 59) as f64 - 16.) / 8.
    };
    for round in 0..24 {
        let mut f = Majorant::new(d, d * (d + 1) / 2);
        for a in f.linear.iter_mut().chain(&mut f.quadratic) {
            let m = number();
            *a = I::new(m - 0.125, m + 0.125);
        }
        let mut v = [I::symmetric(1.); 5];
        if round % 2 == 0 {
            v[2] = I::new(0.25, 0.75);
        }
        let trial = guess(&f, &v, &s).unwrap_or_default();
        let mut candidates = vec![vec![2., -3.], vec![-3., 0.5]];
        if !trial.is_empty() {
            candidates.push(trial);
        }
        let u = candidates
            .iter()
            .map(|l| replay(&f, &v, &s, l, 0.).unwrap())
            .fold(f64::INFINITY, f64::min);
        let mut count = 0;
        for mut k in 0..3_usize.pow(d as u32) {
            let x = v.map(|a| {
                let i = k % 3;
                k /= 3;
                [a.lower(), a.midpoint(), a.upper()][i]
            });
            if s.iter().any(|a| !a.limits.contains(dot(a.row, &x))) {
                continue;
            }
            count += 1;
            let term = |a: I, w: f64| {
                if w >= 0. {
                    a.upper() * w
                } else {
                    a.lower() * w
                }
            };
            let mut y = f
                .linear
                .iter()
                .zip(x)
                .map(|(&g, t)| term(g, t))
                .sum::<f64>();
            for ((i, j), &a) in pairs(d).zip(&f.quadratic) {
                y += term(a, x[i] * x[j] * if i == j { 1. } else { 2. });
            }
            assert!(y <= u, "round={round}, value={y}, upper={u}, point={x:?}");
        }
        assert!(count > 20);
        let prior = f.cap(&v, None).unwrap();
        let tightened = combine([&f, &f], &v, &s, 1., None).unwrap();
        assert!(tightened <= prior);
        assert!(!dominated(&f, &v, prior.next_up()));
    }
}

#[test]
fn overflow_and_nonfinite_multipliers_do_not_cut() {
    let f = Majorant::new(3, 6);
    let v = [I::symmetric(1.); 3];
    let s = [Slab {
        row: &[8., -3., 0.],
        limits: I::symmetric(2.),
        pivot: 0,
    }];
    for bad in [f64::NAN, f64::INFINITY, -f64::MAX] {
        assert!(replay(&f, &v, &s, &[bad], 0.).is_none());
    }
}
