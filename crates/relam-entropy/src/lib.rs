#![forbid(unsafe_code)]
#![deny(missing_docs)]

//! Plug-in entropy estimators over fixed-width robust bins.
//!
//! This is the Rust port of `relam/entropy.py` from
//! [SuperInstance/relam](https://github.com/SuperInstance/relam).
//!
//! # The estimator identity matters
//!
//! Every number this crate returns is a **plug-in histogram** estimate, and
//! the histogram is built on a *robust* scale: the median, a median absolute
//! deviation scaled by 1.4826 to be sigma-consistent, and a half-width of
//! five scaled MADs. The alphabet is capped at 64 bins because beyond that a
//! plug-in estimate is noise-dominated.
//!
//! # Quantile binning is deliberately absent
//!
//! The Python original tried quantile binning and **rejected** it: quantile
//! bins force a near-uniform marginal by construction, which erases exactly
//! the heavy-tail structure these estimators exist to measure. The measured
//! symptom was that every regime pinned at `H = log2(bins)`. This crate
//! therefore has no quantile-binning mode, and there is no way to switch one
//! on.
//!
//! # What is NOT in this crate
//!
//! * No transfer entropy. That is `relam-transfer`.
//! * No channel capacity. That is `relam-capacity`.
//! * No continuous-entropy estimators (KDE, kNN, differential entropy).
//! * No bias correction. The Python has none, so this has none.

use relam_numeric::{
    bincount, digitize, linspace, mean, median, pairwise_sum, std, unique_sorted_i64,
};

/// The default number of fixed-width bins.
pub const DEFAULT_BINS: usize = 9;

/// Guard: a plug-in entropy beyond this many symbols is noise-dominated.
pub const ALPHABET_CAP: usize = 64;

/// The scale factor that makes a median absolute deviation sigma-consistent.
const MAD_SCALE: f64 = 1.4826;

/// The half-width of the binning window, in scaled MADs.
const HALF_WIDTH_MADS: f64 = 5.0;

/// Everything that can go wrong in these estimators.
#[derive(Debug, Clone, PartialEq)]
pub enum EntropyError {
    /// The requested number of bins was zero.
    InvalidBins(usize),
    /// The observed alphabet was larger than `ALPHABET_CAP`.
    AlphabetTooLarge {
        /// How many distinct symbols were seen.
        size: usize,
        /// The cap that was exceeded.
        cap: usize,
    },
    /// A Renyi order was not strictly positive or was one.
    InvalidAlpha(f64),
    /// A Tsallis order was not strictly positive or was one.
    InvalidQ(f64),
}

impl std::fmt::Display for EntropyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EntropyError::InvalidBins(n) => write!(f, "bins must be positive, got {n}"),
            EntropyError::AlphabetTooLarge { size, cap } => {
                write!(f, "alphabet size {size} > cap {cap}")
            }
            EntropyError::InvalidAlpha(a) => write!(f, "alpha must be >0 and != 1, got {a}"),
            EntropyError::InvalidQ(q) => write!(f, "q must be >0 and != 1, got {q}"),
        }
    }
}

impl std::error::Error for EntropyError {}

/// The half-width of the binning window for `x`.
///
/// The Python original writes this as
/// `5.0 * (mad if mad > 0 else (x.std() or 1.0))`. The `or 1.0` is a
/// Python truthiness trick: it substitutes 1.0 only when the standard
/// deviation is exactly zero (or `-0.0`), and leaves a NaN standard
/// deviation alone.
fn half_width(x: &[f64], median_value: f64) -> f64 {
    let deviations: Vec<f64> = x.iter().map(|&v| (v - median_value).abs()).collect();
    let mad = median(&deviations) * MAD_SCALE;
    if mad > 0.0 {
        return HALF_WIDTH_MADS * mad;
    }
    let s = std(x);
    let fallback = if s == 0.0 { 1.0 } else { s };
    HALF_WIDTH_MADS * fallback
}

/// Bin a floating-point series and return the symbol frequencies.
///
/// This is the Rust port of `relam.entropy._probs` for the floating-point
/// branch, including its two idiosyncratic details:
///
/// * out-of-range samples are **dropped** (their mass is tail mass that the
///   histogram does not represent), and
/// * the bin count is a *guard*, not a hint: more than `ALPHABET_CAP`
///   distinct symbols is an error rather than a warning.
pub fn probs(x: &[f64], bins: Option<usize>) -> Result<Vec<f64>, EntropyError> {
    let bins = bins.unwrap_or(DEFAULT_BINS);
    if bins == 0 {
        return Err(EntropyError::InvalidBins(bins));
    }
    let med = median(x);
    let half = half_width(x, med);
    let edges = linspace(med - half, med + half, bins + 1);
    let keep: Vec<f64> = x
        .iter()
        .copied()
        .filter(|&v| v >= edges[0] && v <= edges[bins])
        .collect();
    let symbols: Vec<i64> = digitize(&keep, &edges[1..bins])
        .iter()
        .map(|&v| v as i64)
        .collect();
    probs_from_symbols(&symbols)
}

/// Frequencies of an already-symbolic series.
///
/// This is the integer branch of the Python's `_probs`: no binning happens,
/// the distinct values are counted directly.
pub fn probs_from_symbols(symbols: &[i64]) -> Result<Vec<f64>, EntropyError> {
    let unique = unique_sorted_i64(symbols);
    if unique.len() > ALPHABET_CAP {
        return Err(EntropyError::AlphabetTooLarge {
            size: unique.len(),
            cap: ALPHABET_CAP,
        });
    }
    let counts = bincount(symbols);
    let total: i64 = counts.iter().sum();
    if total == 0 {
        return Ok(Vec::new());
    }
    let total = total as f64;
    Ok(counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| c as f64 / total)
        .collect())
}

/// Shannon entropy in the requested log base.
///
/// `base = 2.0` gives bits. The Python computes
/// `-sum(p * log(p)) / log(base)` with a pairwise sum; this does the same.
pub fn shannon(x: &[f64], bins: Option<usize>, base: f64) -> Result<f64, EntropyError> {
    let p = probs(x, bins)?;
    Ok(-sum_log(&p) / base.ln())
}

/// Shannon entropy of an already-symbolic series.
pub fn shannon_symbols(symbols: &[i64], base: f64) -> Result<f64, EntropyError> {
    let p = probs_from_symbols(symbols)?;
    Ok(-sum_log(&p) / base.ln())
}

/// Renyi entropy of order `alpha` in the requested log base.
///
/// The Python computes `log(sum(p ** alpha)) / (1 - alpha) / log(base)`.
/// Note that `p ** alpha` with a *float* exponent goes through libm's
/// `pow`, not a multiplication, and the difference is visible in the last
/// bit for roughly one sample in a thousand.
pub fn renyi(x: &[f64], alpha: f64, bins: Option<usize>, base: f64) -> Result<f64, EntropyError> {
    if alpha <= 0.0 || (alpha - 1.0).abs() < 1e-9 {
        return Err(EntropyError::InvalidAlpha(alpha));
    }
    let p = probs(x, bins)?;
    let s = pairwise_sum(&p.iter().map(|&q| q.powf(alpha)).collect::<Vec<_>>());
    Ok(s.ln() / (1.0 - alpha) / base.ln())
}

/// Renyi entropy of an already-symbolic series.
pub fn renyi_symbols(symbols: &[i64], alpha: f64, base: f64) -> Result<f64, EntropyError> {
    if alpha <= 0.0 || (alpha - 1.0).abs() < 1e-9 {
        return Err(EntropyError::InvalidAlpha(alpha));
    }
    let p = probs_from_symbols(symbols)?;
    let s = pairwise_sum(&p.iter().map(|&q| q.powf(alpha)).collect::<Vec<_>>());
    Ok(s.ln() / (1.0 - alpha) / base.ln())
}

/// Tsallis entropy of order `q`.
///
/// Tsallis entropy is not log-base rescalable, so it is reported in its
/// natural form regardless of `base`. The Python accepts a `base` argument
/// and ignores it; this crate omits the argument entirely rather than
/// pretending it does something.
pub fn tsallis(x: &[f64], q: f64, bins: Option<usize>) -> Result<f64, EntropyError> {
    if q <= 0.0 || (q - 1.0).abs() < 1e-9 {
        return Err(EntropyError::InvalidQ(q));
    }
    let p = probs(x, bins)?;
    let s = pairwise_sum(&p.iter().map(|&v| v.powf(q)).collect::<Vec<_>>());
    Ok((1.0 - s) / (q - 1.0))
}

/// Tsallis entropy of an already-symbolic series.
pub fn tsallis_symbols(symbols: &[i64], q: f64) -> Result<f64, EntropyError> {
    if q <= 0.0 || (q - 1.0).abs() < 1e-9 {
        return Err(EntropyError::InvalidQ(q));
    }
    let p = probs_from_symbols(symbols)?;
    let s = pairwise_sum(&p.iter().map(|&v| v.powf(q)).collect::<Vec<_>>());
    Ok((1.0 - s) / (q - 1.0))
}

/// Successive increments of a series at lag `tau`.
///
/// The Python's `increments(series, tau)` is `s[tau:] - s[:-tau]`.
pub fn increments(series: &[f64], tau: usize) -> Vec<f64> {
    if tau == 0 || series.len() <= tau {
        return Vec::new();
    }
    let split = series.len() - tau;
    series[tau..]
        .iter()
        .zip(series[..split].iter())
        .map(|(&a, &b)| a - b)
        .collect()
}

/// `-sum(p * log(p))`, the Shannon numerator, with NumPy's pairwise sum.
fn sum_log(p: &[f64]) -> f64 {
    let terms: Vec<f64> = p.iter().map(|&q| q * q.ln()).collect();
    pairwise_sum(&terms)
}

/// The mean of the series, exposed for callers that need the same reduction.
pub fn series_mean(x: &[f64]) -> f64 {
    mean(x)
}
