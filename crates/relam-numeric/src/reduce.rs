//! Float reductions that reproduce NumPy's summation order.
//!
//! Transcribed from NumPy 1.26.4, `numpy/core/src/umath/loops_utils.h.src`
//! (`@TYPE@_pairwise_sum`) and `numpy/core/src/multiarray/calculation.c`
//! (`_var`, `_median`).

/// NumPy's pairwise-summation block size (`PW_BLOCKSIZE`).
const PW_BLOCKSIZE: usize = 128;

/// Sum `x` using NumPy's pairwise-summation order.
///
/// NumPy does **not** sum left to right. For `n < 8` it accumulates
/// sequentially from `-0.0`; for `8 <= n <= 128` it uses eight accumulators
/// and folds them as `((r0+r1)+(r2+r3)) + ((r4+r5)+(r6+r7))`; above 128 it
/// splits the array at a multiple-of-eight boundary and recurses.
///
/// The `-0.0` seed is not cosmetic: it is what makes a slice of all `-0.0`
/// sum to `-0.0` rather than `+0.0`.
pub fn pairwise_sum(x: &[f64]) -> f64 {
    pairwise_sum_impl(x)
}

fn pairwise_sum_impl(x: &[f64]) -> f64 {
    let n = x.len();
    if n < 8 {
        let mut res = -0.0f64;
        for &v in x {
            res += v;
        }
        res
    } else if n <= PW_BLOCKSIZE {
        let mut r = [0.0f64; 8];
        r.copy_from_slice(&x[..8]);
        let mut i = 8usize;
        let limit = n - (n % 8);
        while i < limit {
            for (k, slot) in r.iter_mut().enumerate() {
                *slot += x[i + k];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += x[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum_impl(&x[..n2]) + pairwise_sum_impl(&x[n2..])
    }
}

/// Arithmetic mean, using NumPy's pairwise sum.
///
/// NumPy's `mean` is `sum(arr) / n` with the pairwise sum above; it is
/// *not* a two-pass mean, so it does not have NumPy's usual numerical
/// stability advantage over the one-pass form.
pub fn mean(x: &[f64]) -> f64 {
    if x.is_empty() {
        return f64::NAN;
    }
    pairwise_sum(x) / x.len() as f64
}

/// Population standard deviation (`ddof = 0`), as NumPy computes it.
///
/// NumPy's `std` is `sqrt(sum((x - mean)^2) / n)` where the mean comes from
/// the pairwise sum and the squared deviations are summed pairwise as well.
pub fn std(x: &[f64]) -> f64 {
    if x.is_empty() {
        return f64::NAN;
    }
    let m = mean(x);
    let sq: Vec<f64> = x
        .iter()
        .map(|&v| {
            let d = v - m;
            d * d
        })
        .collect();
    (pairwise_sum(&sq) / x.len() as f64).sqrt()
}

/// Median, matching NumPy for finite input.
///
/// For an even-length input NumPy averages the two central order statistics
/// with `mean`, which for two elements is `(-0.0 + a) + b` divided by two.
/// This implementation reproduces that exactly rather than using the algebraically
/// equivalent `(a + b) / 2.0`, which can differ in the last bit for
/// signed-zero inputs.
pub fn median(x: &[f64]) -> f64 {
    if x.is_empty() {
        return f64::NAN;
    }
    let mut v = x.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        let pair = [v[n / 2 - 1], v[n / 2]];
        pairwise_sum(&pair) / 2.0
    }
}
