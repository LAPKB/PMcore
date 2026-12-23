//! Independent tests of repeated-design prices. Oracle costs use the
//! relaxed squared distance to each censoring half-line, which is no
//! greater than the true negative log tail probability.
use super::*;

#[derive(Clone, Copy)]
struct Datum {
    y: f64,
    sd: f64,
    censor: Censor,
}
impl Datum {
    fn target(self) -> Target {
        Target::new(&OdeDesignReading {
            output: 0,
            observed: self.y,
            inv_sd: I::point(1. / self.sd),
            log_peak: I::ZERO,
            censor: self.censor,
        })
        .unwrap()
    }
    fn interval(self) -> (f64, f64) {
        match self.censor {
            Censor::None => (self.y, self.y),
            Censor::BLOQ => (f64::NEG_INFINITY, self.y),
            Censor::ALOQ => (self.y, f64::INFINITY),
        }
    }
    fn cost(self, pred: f64) -> f64 {
        let (lo, hi) = self.interval();
        0.5 * ((pred - pred.clamp(lo, hi)) / self.sd).powi(2)
    }
}
fn site(baseline: f64, row: &[Datum]) -> Site {
    Site {
        baseline,
        target: row.iter().copied().map(Datum::target).collect(),
    }
}

#[test]
fn weighted_gaps_handle_all_censor_directions_and_unequal_errors() {
    let tags = [Censor::None, Censor::BLOQ, Censor::ALOQ];
    for left in tags {
        for right in tags {
            for (sx, sy) in [(0.125, 8.), (8., 0.125), (1., 1.)] {
                for (u, v) in [(-1., 2.), (2., -1.), (1., 1.)] {
                    let a = Datum {
                        y: u,
                        sd: sx,
                        censor: left,
                    };
                    let b = Datum {
                        y: v,
                        sd: sy,
                        censor: right,
                    };
                    let (l, r) = a.interval();
                    let (s, t) = b.interval();
                    let gap = (l - t).max(s - r).max(0.);
                    let floor = joint(&site(1.25, &[a]), &site(0.5, &[b])).unwrap();
                    for (g, w) in floor.into_iter().zip(LAMBDAS) {
                        let value =
                            0.5 + w * 1.25 + 0.5 * (gap / (sx / w.sqrt()).hypot(sy)).powi(2);
                        assert!(
                            g <= value + 1e-13 * (1. + value) && g >= value - 1e-10 * (1. + value)
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn prices_allow_a_mixture_to_choose_different_nearest_patients_and_shapes() {
    let mut state = 0x4513_7733_u64;
    let mut r = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 12) as f64 * 2f64.powi(-52)
    };
    for trial in 0..96 {
        let n = 2 + trial % 5;
        let d = 1 + (trial / 3) % 4;
        let alternatives = 1 + (trial / 7) % 3;
        let cases = (0..alternatives)
            .map(|_| {
                (0..n)
                    .map(|_| {
                        let b = (16. * r()).floor() / 4.;
                        let row = (0..d)
                            .map(|_| Datum {
                                y: (24. * r()).floor() / 4. - 3.,
                                sd: 2f64.powi((7. * r()).floor() as i32 - 3),
                                censor: [Censor::None, Censor::BLOQ, Censor::ALOQ]
                                    [(3. * r()) as usize],
                            })
                            .collect::<Vec<_>>();
                        (b, row)
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let problem = cases
            .iter()
            .map(|case| {
                case.iter()
                    .map(|(b, row)| site(*b, row))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let (loss, _) = block(&problem).unwrap();
        let base = (0..n)
            .map(|i| cases.iter().map(|c| c[i].0).fold(f64::INFINITY, f64::min))
            .collect::<Vec<_>>();
        let floors = base.iter().sum::<f64>();
        assert!(loss + 1e-9 >= floors && loss <= floors + (n as f64) * (n as f64).ln() + 1e-9);
        let mut mixture = vec![0.; n];
        let mut weight = 0.;
        for case in &cases {
            for sample in 0..32 {
                let x = (0..d)
                    .map(|j| {
                        if sample < n {
                            case[sample].1[j].y
                        } else {
                            8. * r() - 4.
                        }
                    })
                    .collect::<Vec<_>>();
                let a = 0.01 + r();
                weight += a;
                let mut total = 0.;
                for (i, (b, row)) in case.iter().enumerate() {
                    let actual = *b + row.iter().zip(&x).map(|(z, &v)| z.cost(v)).sum::<f64>();
                    mixture[i] += a * (-actual).exp();
                    total += actual;
                }
                assert!(loss <= total + 1e-9);
            }
        }
        let feasible = mixture.iter().map(|&m| -(m / weight).ln()).sum::<f64>();
        assert!(
            loss <= feasible + 1e-9,
            "trial {trial}: {loss} > {feasible}"
        );
    }
}

#[test]
fn severe_separation_remains_limited_by_an_explicit_mixing_law() {
    let mut raw = vec![];
    for k in 0..5 {
        raw.push(site(
            0.,
            &[Datum {
                y: k as f64 * 100.,
                sd: 0.125,
                censor: Censor::None,
            }],
        ));
    }
    // A uniform law on the five patient-specific values gives each
    // person at least one fifth of the peak likelihood.
    let (loss, _) = block(&[raw]).unwrap();
    let feasible = 5. * 5_f64.ln();
    assert!(loss <= feasible + 1e-13 && loss > feasible - 1e-8);
}

#[test]
fn one_shared_shape_case_covers_each_law_atom_even_with_censoring() {
    // Unequally spaced decay clocks followed by a depot dose at the
    // last pre-dose reading. A site may change its turning times.
    let decay = [0., 0.125, 0.875, 2., 4.];
    let design = pharmsol::regions::OdePulseShape {
        decay: decay.into_iter().enumerate().collect(),
        redose: (4..9).map(|k| (k, k as f64)).collect(),
    };
    let data = (0..4)
        .map(|p| {
            (0..9)
                .map(|i| Datum {
                    y: ((p * 5 + i * 7) % 13) as f64 * 0.25 - 0.5,
                    sd: [0.5, 1.25, 2.][(p + i) % 3],
                    censor: match (i + 2 * p) % 7 {
                        0 => Censor::BLOQ,
                        1 => Censor::ALOQ,
                        _ => Censor::None,
                    },
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let raw = data.iter().map(|r| site(0., r)).collect::<Vec<_>>();
    let cases = shape::cases(&raw, &design).unwrap();
    let (price, _) = block(&cases).unwrap();
    let mut mass = [0.; 4];
    let mut count = 0.;
    for valley in 0..5 {
        for peak in valley..5 {
            let mut x = decay.map(|t| 1. + (-t).exp()).to_vec();
            for j in 0..4 {
                let p = *x.last().unwrap();
                x.push(
                    p + if (valley..peak).contains(&j) {
                        0.25
                    } else {
                        -0.125
                    },
                );
            }
            let actual = data
                .iter()
                .map(|row| row.iter().zip(&x).map(|(d, &v)| d.cost(v)).sum::<f64>())
                .collect::<Vec<_>>();
            // At least one case must certify all patients simultaneously.
            assert!(cases
                .iter()
                .any(|case| case.iter().enumerate().all(|(p, s)| {
                    let loss = s
                        .target
                        .iter()
                        .zip(&data[p])
                        .zip(&x)
                        .map(|((v, d), &x)| {
                            Datum {
                                y: v.y.midpoint(),
                                ..*d
                            }
                            .cost(x)
                        })
                        .sum::<f64>();
                    loss + s.baseline <= actual[p] + 1e-8
                })));
            assert!(price <= actual.iter().sum::<f64>() + 1e-9);
            for (p, l) in actual.into_iter().enumerate() {
                mass[p] += (-l).exp();
            }
            count += 1.;
        }
    }
    let mixture = mass.into_iter().map(|m| -(m / count).ln()).sum::<f64>();
    assert!(price <= mixture + 1e-9);
}

#[test]
fn shape_censor_shifts_require_the_correct_half_line() {
    let shape = pharmsol::regions::OdePulseShape {
        decay: vec![(0, 0.), (1, 1.)],
        redose: vec![],
    };
    let pair = |early, late| {
        [
            Datum {
                y: 1.,
                sd: 0.5,
                censor: early,
            },
            Datum {
                y: 4.,
                sd: 1.5,
                censor: late,
            },
        ]
    };
    // A declining curve cannot supply an early BLOQ at 1 and a later
    // ALOQ at 4. Relaxed squared loss is minimized at a common 1.3
    // with deficit (4-1)^2/[2(0.5²+1.5²)] = 1.8 per patient.
    let incompatible = pair(Censor::BLOQ, Censor::ALOQ);
    let raw = vec![site(0., &incompatible); 2];
    let cases = shape::cases(&raw, &shape).unwrap();
    let (price, _) = block(&cases).unwrap();
    assert!(price > 3.599999 && price <= 3.6 + 1e-12);
    let patient = &cases[0][0];
    assert!(patient.baseline > 1.799999 && patient.baseline <= 1.8 + 1e-12);
    for (r, d) in patient.target.iter().zip(incompatible) {
        assert_eq!(r.censor, d.censor);
        assert!((r.y.midpoint() - 1.3).abs() < 1e-9);
    }
    // With the signs reversed, a nonnegative common value in [1,4]
    // realizes zero relaxed cost. The original targets must be kept.
    let compatible = pair(Censor::ALOQ, Censor::BLOQ);
    let raw = vec![site(0., &compatible); 2];
    let cases = shape::cases(&raw, &shape).unwrap();
    assert_eq!(cases[0][0].baseline, 0.);
    assert_eq!(block(&cases).unwrap().0, 0.);
}
