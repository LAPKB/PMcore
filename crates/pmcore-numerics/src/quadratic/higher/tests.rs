use super::super::joint;
use super::*;
fn maximum(g: &[I], c: &[I], x: &[I]) -> Option<f64> {
    bound(g, c, x).map(|p| p.0)
}

struct Case {
    g: Vec<I>,
    c: Vec<I>,
    x: Vec<I>,
    opt: f64,
}

// Prescribe a KKT point p. C=−D−BBᵀ and g=−2Cp+λ. The signs of
// λ at the active bounds prove p maximizes Q. All inputs are small
// dyadic rationals, including the value used as the lower check.
fn peak(n: usize, seed: usize, diagonal: f64, face: bool) -> Case {
    let b = |i: usize, j: usize| {
        (((i + 1) * (seed + 3) * (j + 1) + 7 * i * i + j * 3) % 17) as f64 / 8. - 1.
    };
    let a = |i: usize, j: usize| {
        -(0..3).map(|k| b(i, k) * b(j, k)).sum::<f64>() - if i == j { diagonal } else { 0. }
    };
    let x = (0..n)
        .map(|i| {
            let l = ((i + seed) % 7) as f64 / 4. - 0.75;
            I::new(l, l + 1.)
        })
        .collect::<Vec<_>>();
    let p = |i: usize| {
        if face && i.is_multiple_of(4) {
            x[i].lower()
        } else if face && i % 4 == 1 {
            x[i].upper()
        } else {
            x[i].lower() + 0.25 + ((i + seed) % 3) as f64 / 4.
        }
    };
    let r = |i: usize| (0..n).map(|j| a(i, j) * p(j)).sum::<f64>();
    let g = (0..n)
        .map(|i| {
            I::point(
                -2. * r(i)
                    + if p(i) == x[i].lower() {
                        -0.5
                    } else if p(i) == x[i].upper() {
                        0.5
                    } else {
                        0.
                    },
            )
        })
        .collect::<Vec<_>>();
    let opt = (0..n).map(|i| p(i) * (g[i].lower() + r(i))).sum::<f64>();
    Case {
        g,
        c: pairs(n).map(|(i, j)| I::point(a(i, j))).collect(),
        x,
        opt,
    }
}

#[test]
fn independent_parabolas_have_a_common_interior_peak() {
    let g = [I::ONE; 5];
    let a = pairs(5)
        .map(|(i, j)| if i == j { -I::ONE } else { I::ZERO })
        .collect::<Vec<_>>();
    let v = [I::new(-1., 1.); 5];
    let h = maximum(&g, &a, &v).unwrap();
    assert!((1.25..1.250000001).contains(&h));
}

#[test]
fn prescribed_peaks_and_singular_ridges_remain_covered() {
    for d in [5, 6, 8, 12, 16, 19] {
        for seed in 0..10 {
            for diag in [1., 0.125, 1. / 32., 2f64.powi(-45), 0.] {
                for face in [false, true] {
                    let Case { g, c, x, opt } = peak(d, seed, diag, face);
                    let u = maximum(&g, &c, &x).unwrap();
                    let h = joint(&g, &c, &x).unwrap();
                    assert!(
                        u >= opt && h >= opt,
                        "d={d} seed={seed} diag={diag} face={face} optimum={opt} caps={u}, {h}"
                    );
                    if d <= 16 && diag >= 0.125 && face {
                        assert!(u - opt < 1e-10 * (1. + opt.abs()));
                    }
                }
            }
        }
    }
}

#[test]
fn mixed_signed_orthant_interval_peak_is_sharp() {
    let d = 8;
    let sign = |i: usize| if i.is_multiple_of(2) { 1. } else { -1. };
    let a = |i: usize, j: usize| -sign(i) * sign(j) * if i == j { 1.25 } else { 0.25 };
    let y = |i: usize| {
        sign(i)
            * match i % 3 {
                0 => 0.,
                1 => 0.5,
                _ => 1.,
            }
    };
    let row = |i: usize| (0..d).map(|j| a(i, j) * y(j)).sum::<f64>();
    let slope = |i: usize| {
        -2. * row(i)
            + sign(i)
                * match i % 3 {
                    0 => -0.125,
                    1 => 0.,
                    _ => 0.25,
                }
    };
    let band = |u: f64, s: f64| {
        if s < 0. {
            I::new(u, u + 0.125)
        } else {
            I::new(u - 0.125, u)
        }
    };
    let x = (0..d)
        .map(|i| {
            if sign(i) < 0. {
                I::new(-1., 0.)
            } else {
                I::new(0., 1.)
            }
        })
        .collect::<Vec<_>>();
    let g = (0..d).map(|i| band(slope(i), sign(i))).collect::<Vec<_>>();
    let c = pairs(d)
        .map(|(i, j)| band(a(i, j), sign(i) * sign(j)))
        .collect::<Vec<_>>();
    let opt = (0..d).map(|i| y(i) * (slope(i) + row(i))).sum::<f64>();
    let (cap, tight) = bound(&g, &c, &x).unwrap();
    assert!(tight && opt <= cap && cap - opt < 1e-11);
    assert!(joint(&g, &c, &x).unwrap() >= opt);
}

#[test]
fn all_crossing_coordinates_with_indefinite_or_convex_forms() {
    // The upper polynomial is coordinatewise convex for every
    // admissible coefficient. A maximizer is therefore a corner.
    for d in [5, 8, 11] {
        let x = (0..d)
            .map(|i| {
                if i % 2 == 0 {
                    I::new(-0.25, 1.)
                } else {
                    I::new(-1., 0.5)
                }
            })
            .collect::<Vec<_>>();
        let g = (0..d)
            .map(|i| I::new(-0.5, (i % 3) as f64 / 4.))
            .collect::<Vec<_>>();
        let c = pairs(d)
            .map(|(i, j)| {
                if i == j {
                    I::new(0., 0.25)
                } else {
                    let a = ((i * 3 + j * 5) % 9) as f64 / 4. - 1.;
                    I::new(a, a + 0.5)
                }
            })
            .collect::<Vec<_>>();
        let mut opt = f64::NEG_INFINITY;
        for mask in 0..1 << d {
            let y = (0..d)
                .map(|i| {
                    if mask & (1 << i) == 0 {
                        x[i].lower()
                    } else {
                        x[i].upper()
                    }
                })
                .collect::<Vec<_>>();
            let q = value(&g, &c, &y);
            assert!(attained(&g, &c, &y).contains(q));
            opt = opt.max(q);
        }
        let (u, tight) = bound(&g, &c, &x).unwrap();
        assert!(u >= opt && joint(&g, &c, &x).unwrap() >= opt);
        if tight {
            assert!(u - opt <= 1e-12 * (1. + opt.abs()));
        }
    }
}

// For each point, choose the worst endpoint of EVERY coefficient.
// The signs can change independently, including mixed products.
fn value(g: &[I], c: &[I], x: &[f64]) -> f64 {
    let worst = |a: I, b: f64| if b > 0. { b * a.upper() } else { b * a.lower() };
    let linear = g.iter().zip(x).map(|(&a, &t)| worst(a, t)).sum::<f64>();
    linear
        + pairs(x.len())
            .zip(c)
            .map(|((i, j), &a)| worst(a, x[i] * x[j] * if i == j { 1. } else { 2. }))
            .sum::<f64>()
}

#[test]
fn indefinite_signed_intervals_and_collapsed_axes() {
    let mut state = 761_u64;
    let mut draw = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let t = (state >> 58) as f64 / 16. - 2.;
        I::new(t, t + 0.125)
    };
    for n in [5, 6, 8] {
        for seed in 0..16 {
            let g = (0..n).map(|_| draw()).collect::<Vec<_>>();
            let c = pairs(n).map(|_| draw()).collect::<Vec<_>>();
            let x = (0..n)
                .map(|i| match (i + seed) % 7 {
                    0 => I::new(-1., 0.25),
                    1 => I::new(0.25, 1.25),
                    2 => I::new(-0.75, -0.5),
                    3 => I::point(-0.5),
                    4 => I::new(-0.75, 0.),
                    5 => I::ZERO,
                    _ => I::new(0., 2.),
                })
                .collect::<Vec<_>>();
            let h = maximum(&g, &c, &x).unwrap().min(joint(&g, &c, &x).unwrap());
            let mut s = vec![0.; n];
            for mut k in 0..3_usize.pow(n as u32) {
                for (u, r) in s.iter_mut().zip(&x) {
                    *u = [r.lower(), r.midpoint(), r.upper()][k % 3];
                    k /= 3;
                }
                assert!(h >= value(&g, &c, &s), "n={n} seed={seed} point={s:?}");
            }
        }
    }
}

#[test]
fn invalid_input_and_overflow_have_no_finite_certificate() {
    let x = [I::new(-1., 1.); 5];
    let mut g = [I::ONE; 5];
    g[1] = I::point(f64::NAN);
    assert!(maximum(&g, &[I::ONE; 15], &x).is_none());
    assert!(maximum(&[I::ONE; 5], &[I::ONE; 14], &x).is_none());
    assert!(maximum(&[I::point(f64::MAX); 5], &[I::ONE; 15], &x).is_none());
    // At the smallest subnormal pivot, inverse overflow may refuse the
    // trial. Every successful upper must still include the zero vector.
    let a = pairs(5)
        .map(|(i, j)| {
            if i == j {
                I::point(-f64::from_bits(1))
            } else {
                I::ZERO
            }
        })
        .collect::<Vec<_>>();
    assert!(maximum(&[I::ZERO; 5], &a, &x).is_none_or(|u| u >= 0.));
    assert!(joint(&[I::ZERO; 5], &a, &x).unwrap() >= 0.);
}
