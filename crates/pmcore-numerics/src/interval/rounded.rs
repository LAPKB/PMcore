//! CORE-MATH rounds to the nearest binary64 value. Its two neighbours
//! enclose the real result, including underflow. The caller rejects overflow.
use core_math_rust::f64 as cr;
use std::f64::consts::{FRAC_1_SQRT_2, LN_2, PI};

type Bounds = (f64, f64);

fn around(x: f64) -> Bounds {
    (x.next_down(), x.next_up())
}

pub(super) fn ln(mut x: f64) -> Bounds {
    debug_assert!(x > 0. && x.is_finite());
    if x == 1. {
        return (0., 0.);
    }
    // Sterbenz’s lemma makes x - 1 exact on [1/2, 2].
    if (0.5..=2.0).contains(&x) {
        return around(cr::log1p(x - 1.));
    }
    // Otherwise write x = 2^k m with m close enough to 1 for the same argument.
    let mut k = 0;
    if x.is_subnormal() {
        x *= (1u64 << 54) as f64;
        k -= 54;
    }
    k += ((x.to_bits() >> 52) as i32) - 1023;
    let mut m = f64::from_bits(x.to_bits() & ((1u64 << 52) - 1) | (1023u64 << 52));
    if m > std::f64::consts::SQRT_2 {
        m *= 0.5;
        k += 1;
    }
    let p = cr::log1p(m - 1.);
    // Split ln(2) at 32 significant bits. |k| <= 1074, so k*high is exact.
    // The neighbours of low enclose ln(2)-high. This follows by summing
    // 2/(j*3^j) for odd j through 99, with tail <= 9/(4*101*3^101).
    let high = f64::from_bits(0x3fe6_2e42_fee0_0000);
    let low = f64::from_bits(0x3dea_39ef_3579_3c76);
    let (a, b) = if k > 0 {
        around(low)
    } else {
        (low.next_up(), low.next_down())
    };
    let k = k as f64;
    let lo = k.mul_add(a, p.next_down()).next_down();
    let hi = k.mul_add(b, p.next_up()).next_up();
    (add_out(k * high, lo, false), add_out(k * high, hi, true))
}

fn add_out(x: f64, y: f64, upper: bool) -> f64 {
    // FastTwoSum recovers the rounding error, including its sign.
    debug_assert!(x.abs() >= y.abs());
    let sum = x + y;
    let residual = (x - sum) + y;
    if upper && residual > 0. {
        sum.next_up()
    } else if !upper && residual < 0. {
        sum.next_down()
    } else {
        sum
    }
}

pub(super) fn log_phi(x: f64) -> Bounds {
    if x == 0. {
        return around(-LN_2);
    }
    if x < -8. {
        let t = -x;
        let y = (-0.5 * t) * t;
        if !y.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        // I_j(t) = integral_0^inf u^j exp(-tu-u^2/2)du.
        // R_j=I_j/I_{j-1}=j/(t+R_{j+1}), j>=1. I_0=1/(t+R_1).
        // Start from 0<=R_21<=21/t and propagate the two endpoints.
        // Then log Phi(-t) = -t^2/2 - log(2*pi)/2 - log(t + R_1).
        let mut a: f64 = 0.;
        let mut b = (21. / t).next_up();
        for j in (1..=20).rev() {
            (a, b) = (
                (j as f64 / (t + b).next_up()).next_down().max(0.),
                (j as f64 / (t + a).next_down()).next_up(),
            );
        }
        let lo = ln((t + a).next_down()).0;
        let hi = ln((t + b).next_up()).1;
        let c = ln(2. * PI.next_down()).0 * 0.5;
        let d = ln(2. * PI.next_up()).1 * 0.5;
        return (
            ((y.next_down() - d).next_down() - hi).next_down(),
            ((y.next_up() - c).next_up() - lo).next_up(),
        );
    }
    // For x >= 40, 1-Phi(x) < exp(-800)/40 by the Mills bound.
    // Even twice this probability is smaller than the least subnormal.
    if x >= 40. {
        return (-f64::from_bits(1), 0.);
    }
    // Phi(-|x|) = erfc(|x|/sqrt(2))/2. For x > 0 use log1p(-tail)
    // so a small probability is never subtracted from one first.
    let xlo = (x.abs() * FRAC_1_SQRT_2.next_down()).next_down().max(0.);
    let xhi = (x.abs() * FRAC_1_SQRT_2.next_up()).next_up();
    let a = (0.5 * cr::erfc(xhi).next_down().max(0.))
        .next_down()
        .max(0.);
    let b = (0.5 * cr::erfc(xlo).next_up()).next_up().min(0.5);
    if x < 0. {
        (ln(a).0, ln(b).1)
    } else {
        (cr::log1p(-b).next_down(), cr::log1p(-a).next_up().min(0.))
    }
}

pub(super) fn exp(x: f64) -> Bounds {
    if x == 0. {
        return (1., 1.);
    }
    let (a, b) = around(cr::exp(x));
    (a.max(0.), b)
}

pub(super) fn sqrt(x: f64) -> Bounds {
    let y = x.sqrt();
    // A nonzero residual gives the direction of rounding. For x >= 2^-900,
    // the smallest nonzero bit of y^2 is >= 2^-1004, so a zero is exact.
    let e = y.mul_add(y, -x);
    if e > 0. {
        (y.next_down(), y)
    } else if e < 0. {
        (y, y.next_up())
    } else if x == 0. || x >= f64::from_bits(123u64 << 52) {
        (y, y)
    } else {
        around(y)
    }
}
