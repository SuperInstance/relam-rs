//! A minimal complex128 type, matching NumPy's complex arithmetic.
//!
//! The formulas here are transcribed from NumPy's
//! `numpy/core/src/npymath/npy_math_complex.c.src` so that the ETDRK4
//! coefficients come out the same way NumPy's do.

use std::ops::{Add, Div, Mul, Neg, Sub};

/// A double-precision complex number.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Complex {
    /// The real part.
    pub re: f64,
    /// The imaginary part.
    pub im: f64,
}

impl Complex {
    /// Build a complex number from its parts.
    pub const fn new(re: f64, im: f64) -> Self {
        Complex { re, im }
    }

    /// The complex conjugate.
    pub fn conj(self) -> Self {
        Complex::new(self.re, -self.im)
    }

    /// The complex exponential, as NumPy's `npy_cexp` computes it.
    pub fn exp(self) -> Self {
        let x = self.re.exp();
        Complex::new(x * self.im.cos(), x * self.im.sin())
    }

    /// The square, matching NumPy's complex `** 2` (which is `a * a`).
    pub fn square(self) -> Self {
        self * self
    }

    /// The cube, matching NumPy's complex `** 3` (which is `a * (a * a)`).
    pub fn cube(self) -> Self {
        self * (self * self)
    }

    /// The complex division, matching NumPy's `cdiv` (Smith's algorithm).
    pub fn divide(self, other: Complex) -> Self {
        let (ar, ai) = (self.re, self.im);
        let (br, bi) = (other.re, other.im);
        let abs_br = br.abs();
        let abs_bi = bi.abs();
        if abs_br >= abs_bi {
            if abs_br == 0.0 && abs_bi == 0.0 {
                Complex::new(ar / abs_br, ai / abs_bi)
            } else {
                let rat = bi / br;
                let scl = 1.0 / (br + bi * rat);
                Complex::new((ar + ai * rat) * scl, (ai - ar * rat) * scl)
            }
        } else {
            let rat = br / bi;
            let scl = 1.0 / (bi + br * rat);
            Complex::new((ar * rat + ai) * scl, (ai * rat - ar) * scl)
        }
    }
}

impl Add for Complex {
    type Output = Complex;
    fn add(self, rhs: Complex) -> Complex {
        Complex::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl Sub for Complex {
    type Output = Complex;
    fn sub(self, rhs: Complex) -> Complex {
        Complex::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl Mul for Complex {
    type Output = Complex;
    fn mul(self, rhs: Complex) -> Complex {
        Complex::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

impl Div for Complex {
    type Output = Complex;
    fn div(self, rhs: Complex) -> Complex {
        self.divide(rhs)
    }
}

impl Neg for Complex {
    type Output = Complex;
    fn neg(self) -> Complex {
        Complex::new(-self.re, -self.im)
    }
}

impl Mul<f64> for Complex {
    type Output = Complex;
    fn mul(self, rhs: f64) -> Complex {
        Complex::new(self.re * rhs, self.im * rhs)
    }
}

impl Mul<Complex> for f64 {
    type Output = Complex;
    fn mul(self, rhs: Complex) -> Complex {
        Complex::new(self * rhs.re, self * rhs.im)
    }
}

impl Div<f64> for Complex {
    type Output = Complex;
    fn div(self, rhs: f64) -> Complex {
        Complex::new(self.re / rhs, self.im / rhs)
    }
}
