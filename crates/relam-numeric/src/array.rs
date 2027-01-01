//! Array primitives shared by the relam estimators.
//!
//! These are the operations the Python original reaches for through NumPy:
//! `linspace`, `digitize`, `searchsorted`, `bincount`, `unique` and
//! `roll`. Each is transcribed so that it returns exactly what NumPy
//! returns for the same input.

/// Evenly spaced values over `[start, stop]`, as `numpy.linspace`.
///
/// NumPy computes `y[i] = i * step + start` with `step = (stop - start) / (num - 1)`
/// and then *overwrites* the last element with `stop` exactly. That
/// overwrite is why `linspace(0.0, 1.0, 3)[2] == 1.0` rather than
/// `0.9999999999999999`, and it is reproduced here.
pub fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    if num == 0 {
        return Vec::new();
    }
    if num == 1 {
        return vec![start];
    }
    let step = (stop - start) / (num - 1) as f64;
    let mut y: Vec<f64> = (0..num).map(|i| i as f64 * step + start).collect();
    y[num - 1] = stop;
    y
}

/// Evenly spaced values over `[start, stop)`, as `numpy.linspace(..., endpoint=False)`.
///
/// Here the divisor is `num`, not `num - 1`, and the final element is
/// **not** forced to `stop`.
pub fn linspace_open(start: f64, stop: f64, num: usize) -> Vec<f64> {
    if num == 0 {
        return Vec::new();
    }
    let step = (stop - start) / num as f64;
    (0..num).map(|i| i as f64 * step + start).collect()
}

/// Bin indices for `x` against ascending `bins`, as `numpy.digitize(x, bins)`.
///
/// `numpy.digitize(x, bins, right=False)` is exactly
/// `numpy.searchsorted(bins, x, side='right')`: the number of bin edges that
/// are `<= x`. `bins` must be ascending, which is what `linspace` produces.
pub fn digitize(x: &[f64], bins: &[f64]) -> Vec<usize> {
    x.iter()
        .map(|&v| {
            let mut lo = 0usize;
            let mut hi = bins.len();
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if bins[mid] <= v {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            lo
        })
        .collect()
}

/// `numpy.searchsorted(sorted, x, side='left')`: the count of elements `< x`.
pub fn searchsorted_left(sorted: &[f64], x: &[f64]) -> Vec<usize> {
    x.iter()
        .map(|&v| {
            let mut lo = 0usize;
            let mut hi = sorted.len();
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if sorted[mid] < v {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            lo
        })
        .collect()
}

/// `numpy.searchsorted(sorted, x, side='right')`: the count of elements `<= x`.
pub fn searchsorted_right(sorted: &[f64], x: &[f64]) -> Vec<usize> {
    digitize(x, sorted)
}

/// Histogram of non-negative integers, as `numpy.bincount`.
///
/// The result has length `max(x) + 1`; an empty input yields an empty
/// vector. NumPy returns at least one element for an empty input, but the
/// Python original never bincounts an empty array, so this crate returns the
/// honest empty result and the callers guard it.
pub fn bincount(x: &[i64]) -> Vec<i64> {
    if x.is_empty() {
        return Vec::new();
    }
    let max = x.iter().copied().max().unwrap_or(0);
    if max < 0 {
        return Vec::new();
    }
    let mut counts = vec![0i64; max as usize + 1];
    for &v in x {
        counts[v as usize] += 1;
    }
    counts
}

/// Weighted histogram, as `numpy.bincount(x, weights=w)`.
///
/// NumPy accumulates the weights with a plain sequential loop in input order
/// (no pairwise summation), so this does the same. The result has length
/// `max(x) + 1`.
pub fn bincount_weighted(x: &[i64], weights: &[f64]) -> Vec<f64> {
    if x.is_empty() {
        return Vec::new();
    }
    let max = x.iter().copied().max().unwrap_or(0);
    if max < 0 {
        return Vec::new();
    }
    let mut counts = vec![0.0f64; max as usize + 1];
    for (i, &v) in x.iter().enumerate() {
        counts[v as usize] += weights[i];
    }
    counts
}

/// Sorted unique values, as `numpy.unique`.
pub fn unique_sorted_i64(x: &[i64]) -> Vec<i64> {
    let mut v = x.to_vec();
    v.sort_unstable();
    v.dedup();
    v
}

/// Circular shift to the right by `shift` positions, as `numpy.roll(x, shift)`.
pub fn roll_right(x: &[f64], shift: usize) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let s = shift % n;
    let mut out = vec![0.0f64; n];
    for i in 0..n {
        out[i] = x[(i + n - s) % n];
    }
    out
}
