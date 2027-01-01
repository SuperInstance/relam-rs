#![forbid(unsafe_code)]
#![deny(missing_docs)]

//! Discrete channel capacity of the empirical channel.
//!
//! This is the Rust port of `relam/capacity.py` from
//! [SuperInstance/relam](https://github.com/SuperInstance/relam).
//!
//! # The estimator
//!
//! A binned source `x` and a binned sink `y` are treated as a discrete
//! memoryless channel `p(y|x)`. The Blahut-Arimoto iteration drives an
//! input distribution towards the capacity-achieving one and reports the
//! capacity in bits.
//!
//! # A memoryless upper bound, and it is one
//!
//! The real system has memory; this estimator pretends it does not. The
//! Python says so in its own docstring ("a memoryless upper bound on a
//! system that really has memory — stated as such wherever we cite it"),
//! and this port keeps that caveat rather than burying it.
//!
//! # Prior art
//!
//! `lau-information-theory` (crates.io) also implements Blahut-Arimoto. It
//! is **not** used as a dependency here: its published version carries
//! runtime dependencies on `nalgebra` and `serde`, and this family ships
//! with zero runtime dependencies. The iteration below is therefore an
//! independent reimplementation, written against the same textbook
//! algorithm, and is credited in the README rather than silently duplicated.
//!
//! # What is NOT in this crate
//!
//! * No continuous-channel capacity, no noiseless-channel coding bounds.
//! * No channel estimation beyond the empirical histogram.

use relam_numeric::{linspace, median, pairwise_sum, searchsorted_left, std, unique_sorted_i64};

/// The scale factor that makes a median absolute deviation sigma-consistent.
const MAD_SCALE: f64 = 1.4826;

/// The half-width of the binning window, in scaled MADs.
const HALF_WIDTH_MADS: f64 = 5.0;

/// A row-normalised channel matrix `P(y|x)`.
pub type Channel = Vec<Vec<f64>>;

/// The empirical channel from integer symbol sequences.
///
/// If both series have at most `bins` distinct integer values the caller's
/// coarse-graining is authoritative and the symbols are used directly.
/// Otherwise the series are binned with the capacity crate's own rule, which
/// is a **third** binning convention in the Python original (see the README).
pub fn channel_matrix_symbols(x: &[i64], y: &[i64], bins: usize) -> Channel {
    let ux = unique_sorted_i64(x);
    let uy = unique_sorted_i64(y);
    if ux.len() <= bins && uy.len() <= bins {
        let mut p = vec![vec![0.0f64; uy.len()]; ux.len()];
        for (&a, &b) in x.iter().zip(y.iter()) {
            let i = ux.binary_search(&a).unwrap_or(0);
            let j = uy.binary_search(&b).unwrap_or(0);
            p[i][j] += 1.0;
        }
        normalise_rows(&mut p);
        return p;
    }
    let xs: Vec<f64> = x.iter().map(|&v| v as f64).collect();
    let ys: Vec<f64> = y.iter().map(|&v| v as f64).collect();
    channel_matrix_values(&xs, &ys, bins)
}

/// The empirical channel from floating-point series.
///
/// The Python's `channel_matrix` bins with `searchsorted(edges, x) - 1`
/// clipped into range, which is a different rule from the entropy and
/// transfer crates. It is reproduced here exactly.
pub fn channel_matrix_values(x: &[f64], y: &[f64], bins: usize) -> Channel {
    let mut p = vec![vec![0.0f64; bins]; bins];
    let ex = edges_for(x, bins);
    let ey = edges_for(y, bins);
    let xi = searchsorted_left(&ex, x);
    let yi = searchsorted_left(&ey, y);
    for (&a, &b) in xi.iter().zip(yi.iter()) {
        let i = a.saturating_sub(1).min(bins.saturating_sub(1));
        let j = b.saturating_sub(1).min(bins.saturating_sub(1));
        p[i][j] += 1.0;
    }
    normalise_rows(&mut p);
    p
}

/// The binning edges for a series, as the Python's `channel_matrix` builds them.
fn edges_for(x: &[f64], bins: usize) -> Vec<f64> {
    let med = median(x);
    let deviations: Vec<f64> = x.iter().map(|&v| (v - med).abs()).collect();
    let mad = median(&deviations) * MAD_SCALE;
    let s = std(x);
    let fallback = if s == 0.0 { 1.0 } else { s };
    let half = HALF_WIDTH_MADS * if mad > 0.0 { mad } else { fallback };
    linspace(med - half, med + half, bins + 1)
}

/// Row-normalise a count matrix, as the Python's `P /= P.sum(axis=1, keepdims=True) + 1e-300`.
fn normalise_rows(p: &mut Channel) {
    for row in p.iter_mut() {
        // numpy sums the last axis sequentially, not pairwise.
        let mut total = 0.0f64;
        for &v in row.iter() {
            total += v;
        }
        let denom = total + 1e-300;
        for v in row.iter_mut() {
            *v /= denom;
        }
    }
}

/// The capacity of a discrete channel in bits, and the achieving input prior.
///
/// This is the Python's `arimoto_blahut`. The iteration is the textbook
/// one: `q = p P` is the output distribution, `D_x = sum_y P(y|x)
/// log2(P(y|x)/q(y))` is the divergence of each row from the output
/// distribution, and `p' = p 2^D` is the Blahut update.
///
/// **A known deviation:** NumPy computes `p @ P` through BLAS, whose
/// accumulation order is neither sequential nor pairwise and is not
/// reproducible in pure Rust. This implementation accumulates sequentially.
/// The resulting capacity agrees with NumPy to within the measured
/// tolerance recorded in the README and pinned by the parity test.
pub fn arimoto_blahut(p: &[Vec<f64>], iters: usize, tol: f64) -> (f64, Vec<f64>) {
    let n_in = p.len();
    if n_in == 0 {
        return (0.0, Vec::new());
    }
    let mut prior = vec![1.0 / n_in as f64; n_in];
    let mut cap = 0.0f64;
    for _ in 0..iters {
        // q = p @ P
        let n_out = p[0].len();
        let mut q = vec![0.0f64; n_out];
        for (i, row) in p.iter().enumerate() {
            let pi = prior[i];
            for (j, &v) in row.iter().enumerate() {
                q[j] += pi * v;
            }
        }
        // D_x = sum_y P(y|x) log2(P(y|x) / q(y))
        let mut d = vec![0.0f64; n_in];
        for (i, row) in p.iter().enumerate() {
            let mut acc = 0.0f64;
            for (j, &v) in row.iter().enumerate() {
                let r = v / (q[j] + 1e-300);
                acc += v * (r + 1e-300).log2();
            }
            d[i] = acc;
        }
        // p' = p * 2^D, normalised
        let mut new_prior: Vec<f64> = (0..n_in).map(|i| prior[i] * 2.0f64.powf(d[i])).collect();
        let s = pairwise_sum(&new_prior);
        let cap_new = s.log2();
        for v in new_prior.iter_mut() {
            *v /= s;
        }
        if (cap_new - cap).abs() < tol {
            return (cap_new, new_prior);
        }
        cap = cap_new;
        prior = new_prior;
    }
    (cap, prior)
}

/// The capacity of the empirical channel between two integer symbol series.
///
/// This is the Python's `capacity_bits`, which clamps the capacity at zero.
pub fn capacity_bits_symbols(x: &[i64], y: &[i64], bins: usize) -> f64 {
    let p = channel_matrix_symbols(x, y, bins);
    let (cap, _) = arimoto_blahut(&p, 300, 1e-10);
    cap.max(0.0)
}

/// The capacity of the empirical channel between two floating-point series.
pub fn capacity_bits_values(x: &[f64], y: &[f64], bins: usize) -> f64 {
    let p = channel_matrix_values(x, y, bins);
    let (cap, _) = arimoto_blahut(&p, 300, 1e-10);
    cap.max(0.0)
}

/// Fixed-width robust-bin symbols for a floating-point series.
///
/// This is the `symbols_from_probe` helper that the Python keeps in
/// `experiments/exp05_capacity.py` rather than in the library. It is
/// reproduced here so that the experiment can be re-run from Rust, and it
/// uses the capacity crate's binning rule: `searchsorted(edges, x) - 1`,
/// clipped into range.
pub fn robust_bin_symbols(x: &[f64], bins: usize) -> Vec<i64> {
    let ex = edges_for(x, bins);
    searchsorted_left(&ex, x)
        .iter()
        .map(|&i| i.saturating_sub(1).min(bins.saturating_sub(1)) as i64)
        .collect()
}
