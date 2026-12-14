//! Directed bounds on the monotone elementary functions used by the verifier.
//! Only the table entries and exceptional inputs require MPFR. Each Horner
//! step is a single rounded multiply-add padded by one representable number.
use pharmsol::regions::{rounding_supported, Interval as I};
use std::sync::LazyLock;

#[inline]
fn pad<const UP: bool>(x: f64) -> f64 {
    if UP {
        x.next_up()
    } else {
        x.next_down()
    }
}

#[inline]
fn end<const UP: bool>(x: I) -> f64 {
    if UP {
        x.upper()
    } else {
        x.lower()
    }
}

// Keep every table entry and product well inside the normal binary64 range.
const LIMIT: i32 = 700;
struct ExpTable {
    whole: Vec<I>,
    fraction: Vec<I>,
}

static EXP: LazyLock<ExpTable> = LazyLock::new(|| ExpTable {
    whole: (-LIMIT..=LIMIT).map(|k| I::point(k as f64).exp()).collect(),
    fraction: (0..128).map(|k| I::point(k as f64 / 128.).exp()).collect(),
});

#[inline]
fn exp_end<const UP: bool>(table: &ExpTable, x: f64) -> f64 {
    if x == 0. {
        return 1.;
    }
    // Scaling by 128 and constructing i/128 are exact, including for
    // negative x. The real remainder therefore belongs to [0, 1/128].
    let i = (x * 128.).floor() as i32;
    let a = end::<UP>(table.whole[(i.div_euclid(128) + LIMIT) as usize]);
    let b = end::<UP>(table.fraction[i.rem_euclid(128) as usize]);
    let r = pad::<UP>(x - i as f64 / 128.).clamp(0., 1. / 128.);
    // P5(r) <= exp(r) <= P5(r) + 2 r^6 / 720 since exp(1/128) < 2.
    // Absorb the upper remainder into r^5 with 1/120 + 2/(128*720).
    let c = if UP { 770. / 92160. } else { 1. / 120. };
    let mut y = pad::<UP>(c);
    y = pad::<UP>(y.mul_add(r, pad::<UP>(1. / 24.)));
    y = pad::<UP>(y.mul_add(r, pad::<UP>(1. / 6.)));
    y = pad::<UP>(y.mul_add(r, 0.5));
    y = pad::<UP>(y.mul_add(r, 1.));
    y = pad::<UP>(y.mul_add(r, 1.));
    pad::<UP>(pad::<UP>(a * b) * y)
}

pub(super) fn exp(x: I) -> I {
    if !x.is_valid() || x.magnitude() > LIMIT as f64 || !rounding_supported() {
        return x.exp();
    }
    let table = &*EXP;
    let y = I::new(
        exp_end::<false>(table, x.lower()),
        exp_end::<true>(table, x.upper()),
    );
    if y.is_valid() {
        y
    } else {
        x.exp()
    }
}

static LOG: LazyLock<Vec<I>> = LazyLock::new(|| {
    (1024..=2048)
        .map(|k| I::point(k as f64 / 1024.).ln())
        .collect()
});

#[inline]
fn ln_end<const UP: bool>(table: &[I], x: f64) -> f64 {
    if x == 1. {
        return 0.;
    }
    // Avoid cancellation of log(2) just below 1. Here u = 1-x is exact.
    // The tail of -log(1-u) after degree 5 lies in [0,u^6/(6(1-u))].
    if (1. - 1. / 1024. ..1.).contains(&x) {
        let u = 1. - x;
        let mut y = if UP { 0_f64 } else { (-1_f64 / 3.).next_down() };
        y = pad::<UP>(y.mul_add(u, pad::<UP>(-1. / 5.)));
        y = pad::<UP>(y.mul_add(u, -0.25));
        y = pad::<UP>(y.mul_add(u, pad::<UP>(-1. / 3.)));
        y = pad::<UP>(y.mul_add(u, -0.5));
        y = pad::<UP>(y.mul_add(u, -1.));
        return pad::<UP>(y * u);
    }
    // Positive normal x = 2^e m, 1 <= c <= m < c + 1/1024.
    // Form c from the top ten fraction bits. Sterbenz gives exact m-c.
    let bits = x.to_bits();
    let e = ((bits >> 52) as i32 - 1023) as f64;
    let mantissa = bits & ((1_u64 << 52) - 1);
    let m = f64::from_bits(1_f64.to_bits() | mantissa);
    let j = (mantissa >> 42) as usize;
    let c = 1. + j as f64 / 1024.;
    let t = pad::<UP>((m - c) / c).clamp(0., 1. / 1024.);
    // log(1+t) lies between alternating partial sums P6(t) and P5(t).
    // Both polynomials are increasing on [0,1/1024], and t is nonnegative.
    let mut y = if UP { 0_f64 } else { (-1_f64 / 6.).next_down() };
    y = pad::<UP>(y.mul_add(t, pad::<UP>(1. / 5.)));
    y = pad::<UP>(y.mul_add(t, -0.25));
    y = pad::<UP>(y.mul_add(t, pad::<UP>(1. / 3.)));
    y = pad::<UP>(y.mul_add(t, -0.5));
    y = pad::<UP>(y.mul_add(t, 1.));
    let ln2 = if UP == (e >= 0.) {
        table[1024].upper()
    } else {
        table[1024].lower()
    };
    let base = pad::<UP>(e.mul_add(ln2, end::<UP>(table[j])));
    pad::<UP>(y.mul_add(t, base))
}

pub(super) fn ln(x: I) -> I {
    if !x.is_valid() || x.lower() < f64::MIN_POSITIVE || !rounding_supported() {
        return x.ln();
    }
    let table = &*LOG;
    let y = I::new(
        ln_end::<false>(table, x.lower()),
        ln_end::<true>(table, x.upper()),
    );
    if y.is_valid() {
        y
    } else {
        x.ln()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(y: I, reference: I) {
        assert_eq!(y.is_valid(), reference.is_valid());
        if reference.is_valid() {
            assert!(
                y.contains(reference.lower()) && y.contains(reference.upper()),
                "{y:?} misses {reference:?}"
            );
        }
    }

    #[test]
    fn directed_exp_at_knots_and_neighbors() {
        assert!(rounding_supported());
        assert_eq!(exp(I::ZERO), I::ONE);
        for whole in [-700, -80, -1, 0, 31, 699] {
            for j in 0..=128 {
                let knot = whole as f64 + j as f64 / 128.;
                for a in [knot.next_down(), knot, knot.next_up(), knot + 0.003] {
                    let x = I::point(a);
                    let y = exp(x);
                    check(y, x.exp());
                    assert!(y.upper() - y.lower() <= 1e-13 * y.upper());
                }
            }
        }
    }

    #[test]
    fn directed_log_at_knots_and_neighbors() {
        assert!(rounding_supported());
        assert_eq!(ln(I::ONE), I::ZERO);
        for j in 1024..=2048 {
            let knot = j as f64 / 1024.;
            for a in [knot.next_down(), knot, knot.next_up(), knot + 0.0004] {
                for scale in [0.5, 1., 2.] {
                    let x = I::point(a * scale);
                    let y = ln(x);
                    check(y, x.ln());
                    assert!(y.upper() - y.lower() <= 1e-13);
                }
            }
        }
        for a in [1e-12, 1e-7, 0.01, 125., 1e8] {
            let x = I::point(a);
            let y = ln(x);
            check(y, x.ln());
            assert!(y.upper() - y.lower() <= 1e-13);
        }
    }

    #[test]
    fn domains_extremes_and_intervals() {
        let tiny = f64::from_bits(1);
        for x in [
            I::new(1., -1.),
            I::point(f64::NAN),
            I::ZERO,
            I::point(-1000.),
            I::point(710.),
            I::point(tiny),
            I::new(-tiny, tiny),
            I::point(f64::MIN_POSITIVE.next_down()),
            I::point(f64::MIN_POSITIVE),
            I::point(f64::MAX),
            I::new(0., 1.),
            I::new(1_f64.next_down(), 1_f64.next_up()),
            I::new(-80., 32.),
            I::new(1e-12, 1e8),
        ] {
            check(ln(x), x.ln());
            check(exp(x), x.exp());
        }
    }
}
