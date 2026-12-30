//! Round trip tests for every inverse trigonometric, inverse hyperbolic, and angle conversion
//! method.

// The `RealFieldBase` methods are the ones defined under every combination of features.
#![allow(clippy::used_underscore_items)]

use linalg_traits::real_field::RealFieldBase;
use numtest::*;

/// Number of intervals between sample points per round trip.
const N: u8 = 100;

/// Absolute tolerance for values of order 1 (radians and hyperbolic arguments).
const TOL: f64 = 4e-15;

/// Absolute tolerance for angles in degrees.
const TOL_DEG: f64 = 2e-13;

/// Assert that `inverse(forward(x)) == x` at evenly spaced points on each `[lo, hi]`.
fn check(forward: fn(f64) -> f64, inverse: fn(f64) -> f64, intervals: &[(f64, f64)], tol: f64) {
    for &(lo, hi) in intervals {
        for i in 0..=N {
            let x = lo + (hi - lo) * f64::from(i) / f64::from(N);
            assert_equal_to_atol!(inverse(forward(x)), x, tol);
        }
    }
}

// Intervals lie within the range of each inverse. They stay clear of poles, and of points where the
// forward function is flat (there, the round trip itself is ill-conditioned).

#[test]
fn test_asin() {
    check(f64::_sin, f64::_asin, &[(-1.4, 1.4)], TOL);
}

#[test]
fn test_acos() {
    check(f64::_cos, f64::_acos, &[(0.2, 2.9)], TOL);
}

#[test]
fn test_atan() {
    check(f64::_tan, f64::_atan, &[(-1.5, 1.5)], TOL);
}

#[test]
fn test_acsc() {
    check(f64::_csc, f64::_acsc, &[(-1.4, -0.1), (0.1, 1.4)], TOL);
}

#[test]
fn test_asec() {
    check(f64::_sec, f64::_asec, &[(0.2, 1.5), (1.6, 2.9)], TOL);
}

#[test]
fn test_acot() {
    check(f64::_cot, f64::_acot, &[(-1.5, -0.1), (0.1, 1.5)], TOL);
}

#[test]
fn test_asind() {
    check(f64::_sind, f64::_asind, &[(-80.0, 80.0)], TOL_DEG);
}

#[test]
fn test_acosd() {
    check(f64::_cosd, f64::_acosd, &[(10.0, 170.0)], TOL_DEG);
}

#[test]
fn test_atand() {
    check(f64::_tand, f64::_atand, &[(-89.0, 89.0)], TOL_DEG);
}

#[test]
fn test_acscd() {
    let intervals = [(-80.0, -5.0), (5.0, 80.0)];
    check(f64::_cscd, f64::_acscd, &intervals, TOL_DEG);
}

#[test]
fn test_asecd() {
    let intervals = [(10.0, 89.0), (91.0, 170.0)];
    check(f64::_secd, f64::_asecd, &intervals, TOL_DEG);
}

#[test]
fn test_acotd() {
    let intervals = [(-89.0, -5.0), (5.0, 89.0)];
    check(f64::_cotd, f64::_acotd, &intervals, TOL_DEG);
}

#[test]
fn test_atan2() {
    for i in 0..=N {
        let angle = -3.1 + 6.2 * f64::from(i) / f64::from(N);
        let (y, x) = (2.0 * angle._sin(), 2.0 * angle._cos());
        assert_equal_to_atol!(y._atan2(x), angle, TOL);
    }
}

#[test]
fn test_atan2d() {
    for i in 0..=N {
        let angle = -179.0 + 358.0 * f64::from(i) / f64::from(N);
        let (y, x) = (2.0 * angle._sind(), 2.0 * angle._cosd());
        assert_equal_to_atol!(y._atan2d(x), angle, TOL_DEG);
    }
}

#[test]
fn test_to_radians_to_degrees() {
    let intervals = [(-360.0, 360.0)];
    check(f64::_to_radians, f64::_to_degrees, &intervals, TOL_DEG);
}

#[test]
fn test_to_degrees_to_radians() {
    check(f64::_to_degrees, f64::_to_radians, &[(-6.0, 6.0)], TOL);
}

#[test]
fn test_asinh() {
    check(f64::_sinh, f64::_asinh, &[(-5.0, 5.0)], TOL);
}

#[test]
fn test_acosh() {
    check(f64::_cosh, f64::_acosh, &[(0.2, 5.0)], TOL);
}

#[test]
fn test_atanh() {
    check(f64::_tanh, f64::_atanh, &[(-1.5, 1.5)], TOL);
}

#[test]
fn test_acsch() {
    check(f64::_csch, f64::_acsch, &[(-5.0, -0.1), (0.1, 5.0)], TOL);
}

#[test]
fn test_asech() {
    check(f64::_sech, f64::_asech, &[(0.2, 5.0)], TOL);
}

#[test]
fn test_acoth() {
    check(f64::_coth, f64::_acoth, &[(-1.5, -0.1), (0.1, 1.5)], TOL);
}
