//! A zero-dependency complex FFT.
//!
//! Radix-2 decimation-in-time, for power-of-two lengths. The Kuramoto-
//! Sivashinsky grid sizes in the Python original (`256` and `512`) are
//! both powers of two, so a radix-2 transform is sufficient.
//!
//! # This is not NumPy's FFT
//!
//! NumPy uses pocketfft, which selects different codelets and rounds
//! differently. The two transforms agree to within a few ULP, but not
//! bit-for-bit. At `L >= 8*pi` the Kuramoto-Sivashinsky system is chaotic,
//! so that few-ULP difference is amplified exponentially and the two
//! trajectories separate. The divergence is named and pinned rather than
//! hidden; see the crate README.

use crate::complex::Complex;

/// The forward discrete Fourier transform, unnormalised.
///
/// Matches the sign convention of `numpy.fft.fft`.
pub fn fft(input: &[Complex]) -> Vec<Complex> {
    let n = input.len();
    if n == 0 {
        return Vec::new();
    }
    assert!(n.is_power_of_two(), "FFT length must be a power of two");
    let mut a = input.to_vec();
    bit_reverse(&mut a);
    let mut len = 2usize;
    while len <= n {
        let ang = -2.0 * std::f64::consts::PI / len as f64;
        let wlen = Complex::new(ang.cos(), ang.sin());
        let half = len / 2;
        let mut i = 0usize;
        while i < n {
            let mut w = Complex::new(1.0, 0.0);
            for j in 0..half {
                let u = a[i + j];
                let v = a[i + j + half] * w;
                a[i + j] = u + v;
                a[i + j + half] = u - v;
                w = w * wlen;
            }
            i += len;
        }
        len <<= 1;
    }
    a
}

/// The inverse discrete Fourier transform, normalised by `1/n`.
///
/// Matches the sign convention of `numpy.fft.ifft`.
pub fn ifft(input: &[Complex]) -> Vec<Complex> {
    let n = input.len();
    if n == 0 {
        return Vec::new();
    }
    let conjugated: Vec<Complex> = input.iter().map(|z| z.conj()).collect();
    let mut out = fft(&conjugated);
    for z in out.iter_mut() {
        *z = *z * (1.0 / n as f64);
    }
    out
}

/// Apply the bit-reversal permutation in place.
fn bit_reverse(a: &mut [Complex]) {
    let n = a.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            a.swap(i, j);
        }
    }
}
