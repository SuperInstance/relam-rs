//! NumPy's 256-entry ziggurat for the standard normal deviate.

use super::pcg64::Pcg64;
use super::ziggurat_tables::{FI, KI, NOR_INV_R, NOR_R, WI};

/// Draw a standard normal deviate, bit-identical to
/// `numpy.random.Generator.standard_normal`.
///
/// Transcribed from `random_standard_normal` in NumPy 1.26.4's
/// `numpy/random/src/distributions/distributions.c`. The 99.3% fast path is
/// a table lookup and a multiply; the rest is the tail.
pub fn ziggurat_standard_normal(rng: &mut Pcg64) -> f64 {
    loop {
        let mut r = rng.next_u64();
        let idx = (r & 0xff) as usize;
        r >>= 8;
        let sign = r & 1;
        let rabs = (r >> 1) & 0x000f_ffff_ffff_ffff;
        let mut x = rabs as f64 * WI[idx];
        if sign & 0x1 != 0 {
            x = -x;
        }
        if rabs < KI[idx] {
            return x;
        }
        if idx == 0 {
            loop {
                // Switch to 1.0 - U to avoid log(0.0), see GH 13361.
                let xx = -NOR_INV_R * (-rng.next_f64()).ln_1p();
                let yy = -(-rng.next_f64()).ln_1p();
                if yy + yy > xx * xx {
                    return if (rabs >> 8) & 0x1 != 0 {
                        -(NOR_R + xx)
                    } else {
                        NOR_R + xx
                    };
                }
            }
        } else if (FI[idx - 1] - FI[idx]) * rng.next_f64() + FI[idx] < (-0.5 * x * x).exp() {
            return x;
        }
    }
}
