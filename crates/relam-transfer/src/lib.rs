#![forbid(unsafe_code)]
#![deny(missing_docs)]

//! Transfer entropy, forward and reverse, over discrete symbols.
//!
//! This is the Rust port of `relam/transfer.py` and `relam/asymmetry.py`
//! from [SuperInstance/relam](https://github.com/SuperInstance/relam).
//!
//! # The estimator
//!
//! `TE(X -> Y) = I(Y_{t+1} ; X_t^k | Y_t^l)`, estimated as a plug-in
//! conditional mutual information over joint symbol counts. Two symbol
//! kinds are available:
//!
//! * `Ordinal` — Bandt-Pompe permutation patterns of order 3. Parameter
//!   free, with no binning scale to choose.
//! * `Binned` — fixed-width bins on a robust scale, using the *transfer*
//!   crate's own binning rule (see below).
//!
//! The reverse estimate is the same estimator run on the time-reversed
//! series; their difference is the arrow-of-time diagnostic.
//!
//! # Two binning rules, on purpose
//!
//! The Python original has **three** different binning conventions — one in
//! `entropy._probs`, one in `transfer._as_symbols`, and one in
//! `capacity.channel_matrix` — and they are not interchangeable. This crate
//! reproduces the `transfer` one exactly. It does not reuse
//! `relam-entropy`'s binning, because the Python does not, and a port that
//! quietly unifies them would change the numbers.
//!
//! # What is NOT in this crate
//!
//! * No continuous-variable transfer entropy, and no `k`/`l` embeddings
//!   beyond the symbol histories.
//! * No conditional mutual information estimator other than the plug-in one.
//! * No surrogate null other than circular shifts.

use relam_entropy::{probs_from_symbols, EntropyError};
use relam_numeric::{
    bincount, bincount_weighted, digitize, linspace, median, pairwise_sum, roll_right, std, Pcg64,
};

/// The scale factor that makes a median absolute deviation sigma-consistent.
const MAD_SCALE: f64 = 1.4826;

/// The half-width of the binning window, in scaled MADs.
const HALF_WIDTH_MADS: f64 = 5.0;

/// How the series is turned into symbols.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SymbolKind {
    /// Bandt-Pompe permutation patterns, order 3, delay 1.
    Ordinal,
    /// Fixed-width bins on a robust scale.
    Binned,
}

/// Which series the reverse estimate reverses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reverse {
    /// Reverse the target only: `TE(x, reverse(y))`.
    Target,
    /// Reverse both series: `TE(reverse(x), reverse(y))`.
    Both,
}

/// Everything that can go wrong in this crate.
#[derive(Debug, Clone, PartialEq)]
pub enum TransferError {
    /// The series was too short for the requested ordinal embedding.
    SeriesTooShort {
        /// Length of the input series.
        len: usize,
        /// Length the embedding needs.
        need: usize,
    },
    /// The observed alphabet exceeded the plug-in guard.
    AlphabetTooLarge(EntropyError),
    /// The two series had different lengths.
    LengthMismatch {
        /// Length of `x`.
        x: usize,
        /// Length of `y`.
        y: usize,
    },
    /// A series was empty.
    EmptySeries,
}

impl std::fmt::Display for TransferError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TransferError::SeriesTooShort { len, need } => {
                write!(
                    f,
                    "series too short for ordinal embedding: len {len}, need {need}"
                )
            }
            TransferError::AlphabetTooLarge(e) => write!(f, "{e}"),
            TransferError::LengthMismatch { x, y } => {
                write!(f, "series length mismatch: x has {x}, y has {y}")
            }
            TransferError::EmptySeries => write!(f, "series is empty"),
        }
    }
}

impl std::error::Error for TransferError {}

impl From<EntropyError> for TransferError {
    fn from(e: EntropyError) -> Self {
        TransferError::AlphabetTooLarge(e)
    }
}

/// The lexicographic rank of the permutation that sorts `w`.
///
/// This is the Python's `transfer._perm_rank`, reproduced exactly.
///
/// **The upstream quirk is preserved on purpose.** The Python builds the rank
/// with `rank = rank * (len(w) - i) + c`, which is *not* the Lehmer code
/// and is not a bijection: for `len(w) == 3` it produces only four distinct
/// ranks `{0, 1, 2, 3}` instead of six. The Python's own tests and
/// published results depend on that, so this port keeps it. It is
/// documented rather than fixed; see the crate README.
pub fn perm_rank(w: &[f64]) -> i64 {
    let n = w.len();
    // A stable argsort: ties keep their original relative order.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| w[a].total_cmp(&w[b]).then(a.cmp(&b)));
    let mut rank: i64 = 0;
    for i in 0..n {
        let c = order[..i].iter().filter(|&&o| o > order[i]).count() as i64;
        rank = rank * (n as i64 - i as i64) + c;
    }
    rank
}

/// Bandt-Pompe permutation symbols of order `dim` and delay `delay`.
///
/// The symbols are integers in `0 .. dim!` in the Python's convention,
/// which for `dim == 3` means `0 .. 3` because of the upstream rank quirk
/// described on [`perm_rank`].
pub fn ordinal(x: &[f64], dim: usize, delay: usize) -> Result<Vec<i64>, TransferError> {
    if dim == 0 {
        return Err(TransferError::SeriesTooShort {
            len: x.len(),
            need: 0,
        });
    }
    let need = (dim - 1) * delay;
    if x.len() <= need {
        return Err(TransferError::SeriesTooShort {
            len: x.len(),
            need: need + 1,
        });
    }
    let n = x.len() - need;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut window = Vec::with_capacity(dim);
        for k in 0..dim {
            window.push(x[i + k * delay]);
        }
        out.push(perm_rank(&window));
    }
    Ok(out)
}

/// Turn a series into symbols.
///
/// The `Binned` branch reproduces the Python's `transfer._as_symbols`,
/// which differs from `relam-entropy`'s binning in two ways: it does not
/// drop out-of-range samples, and it clips the digitize result into range.
pub fn as_symbols(x: &[f64], kind: SymbolKind, bins: usize) -> Result<Vec<i64>, TransferError> {
    match kind {
        SymbolKind::Ordinal => ordinal(x, 3, 1),
        SymbolKind::Binned => {
            if x.is_empty() {
                return Err(TransferError::EmptySeries);
            }
            if bins == 0 {
                return Err(TransferError::EmptySeries);
            }
            let med = median(x);
            let deviations: Vec<f64> = x.iter().map(|&v| (v - med).abs()).collect();
            let mad = median(&deviations) * MAD_SCALE;
            let s = std(x);
            let fallback = if s == 0.0 { 1.0 } else { s };
            let half = HALF_WIDTH_MADS * if mad > 0.0 { mad } else { fallback };
            let edges = linspace(med - half, med + half, bins + 1);
            let raw = digitize(x, &edges[1..bins]);
            Ok(raw
                .iter()
                .map(|&v| v.min(bins.saturating_sub(1)) as i64)
                .collect())
        }
    }
}

/// Transfer entropy between two already-symbolic series.
///
/// This is the Python's `transfer._te_from_symbols`. The conditional
/// mutual information is accumulated as a plug-in sum over the joint
/// distribution, in the same order and with the same floating-point
/// operations as the Python.
pub fn te_from_symbols(xs: &[i64], ys: &[i64], k: usize, l: usize) -> Result<f64, TransferError> {
    if xs.is_empty() || ys.is_empty() {
        return Err(TransferError::EmptySeries);
    }
    if xs.len() != ys.len() {
        return Err(TransferError::LengthMismatch {
            x: xs.len(),
            y: ys.len(),
        });
    }
    if k == 0 || l == 0 {
        return Err(TransferError::EmptySeries);
    }
    let m = k.max(l);
    if xs.len() <= m {
        return Err(TransferError::SeriesTooShort {
            len: xs.len(),
            need: m + 1,
        });
    }
    let rows = xs.len() - m;
    let bx = (xs.iter().copied().max().unwrap_or(0) + 1) as usize;
    let by = (ys.iter().copied().max().unwrap_or(0) + 1) as usize;
    let bxy = bx.max(by);

    // Joint index: (y_{t+1}, y-history, x-history).
    let mut idx: Vec<i64> = Vec::with_capacity(rows);
    for r in 0..rows {
        let yn = ys[m + r];
        let cy = encode_history(ys, m, l, by, r);
        let cx = encode_history(xs, m, k, bx, r);
        idx.push((yn * bxy as i64 + cy) * bxy as i64 + cx);
    }

    let counts = bincount(&idx);
    let total: i64 = counts.iter().sum();
    if total == 0 {
        return Ok(0.0);
    }
    let total_f = total as f64;
    let p_all: Vec<f64> = counts.iter().map(|&c| c as f64 / total_f).collect();

    let mut p_joint: Vec<f64> = Vec::new();
    let mut idx_nz: Vec<i64> = Vec::new();
    for (i, &p) in p_all.iter().enumerate() {
        if p > 0.0 {
            p_joint.push(p);
            idx_nz.push(i as i64);
        }
    }
    if p_joint.is_empty() {
        return Ok(0.0);
    }

    let bxy_i = bxy as i64;
    let yn_c: Vec<i64> = idx_nz.iter().map(|&i| i / (bxy_i * bxy_i)).collect();
    let cy_c: Vec<i64> = idx_nz.iter().map(|&i| (i / bxy_i) % bxy_i).collect();
    let cx_c: Vec<i64> = idx_nz.iter().map(|&i| i % bxy_i).collect();

    let yc_idx: Vec<i64> = yn_c
        .iter()
        .zip(cy_c.iter())
        .map(|(&a, &b)| a * bxy_i + b)
        .collect();
    let xc_idx: Vec<i64> = cy_c
        .iter()
        .zip(cx_c.iter())
        .map(|(&a, &b)| a * bxy_i + b)
        .collect();
    let p_yc = bincount_weighted(&yc_idx, &p_joint);
    let p_xc_yc = bincount_weighted(&xc_idx, &p_joint);
    let p_yc_alone = bincount_weighted(&cy_c, &p_joint);

    let mut te = 0.0f64;
    for i in 0..p_joint.len() {
        let joint = p_joint[i];
        let denom = p_xc_yc[xc_idx[i] as usize] * p_yc[yc_idx[i] as usize];
        if joint > 0.0 && denom > 0.0 {
            te += joint * (joint * p_yc_alone[cy_c[i] as usize] / denom).ln();
        }
    }
    Ok(te)
}

/// Encode a symbol history as a single integer index.
///
/// For a history of length 1 this is the symbol itself. Otherwise it is the
/// C-order ravel of the transposed history, which the Python computes with
/// `np.ravel_multi_index(Xh.T, (bx,) * k)`.
fn encode_history(syms: &[i64], m: usize, hist: usize, base: usize, row: usize) -> i64 {
    if hist == 1 {
        return syms[m - 1 + row];
    }
    let mut index: i64 = 0;
    for c in 0..hist {
        // Column c corresponds to lag j = hist - c, i.e. syms[m - hist + c + row].
        let value = syms[m - hist + c + row];
        let mut weight: i64 = 1;
        for _ in 0..(hist - 1 - c) {
            weight *= base as i64;
        }
        index += value * weight;
    }
    index
}

/// Transfer entropy from `x` to `y`.
///
/// With `reverse` set, both series are reversed before symbolization,
/// which is the Python's `reverse=True` path.
pub fn te(
    x: &[f64],
    y: &[f64],
    kind: SymbolKind,
    bins: usize,
    k: usize,
    l: usize,
    reverse: bool,
) -> Result<f64, TransferError> {
    let xr: Vec<f64> = if reverse {
        x.iter().rev().copied().collect()
    } else {
        x.to_vec()
    };
    let yr: Vec<f64> = if reverse {
        y.iter().rev().copied().collect()
    } else {
        y.to_vec()
    };
    let xs = as_symbols(&xr, kind, bins)?;
    let ys = as_symbols(&yr, kind, bins)?;
    te_from_symbols(&xs, &ys, k, l)
}

/// The difference between the forward and reverse transfer entropy.
///
/// `Reverse::Target` reproduces the Python's `reverse="y"` convention:
/// the target series is reversed and the source is not.
/// `Reverse::Both` reproduces `reverse="both"`.
pub fn delta_te(
    x: &[f64],
    y: &[f64],
    kind: SymbolKind,
    bins: usize,
    k: usize,
    l: usize,
    reverse: Reverse,
) -> Result<f64, TransferError> {
    let fwd = te(x, y, kind, bins, k, l, false)?;
    let rev = match reverse {
        Reverse::Target => {
            let yr: Vec<f64> = y.iter().rev().copied().collect();
            te(x, &yr, kind, bins, k, l, false)?
        }
        Reverse::Both => te(x, y, kind, bins, k, l, true)?,
    };
    Ok(fwd - rev)
}

/// The arrow-of-time diagnostic: `dTE = TE_fwd - TE_rev` with both reversed.
///
/// This is the Python's `relam.asymmetry.dte`.
pub fn dte(
    x: &[f64],
    y: &[f64],
    kind: SymbolKind,
    bins: usize,
    k: usize,
    l: usize,
) -> Result<f64, TransferError> {
    delta_te(x, y, kind, bins, k, l, Reverse::Both)
}

/// The z-score of `score(x, y)` against circular-shift surrogates.
///
/// The surrogates are circular shifts of `x` relative to `y`, drawn with
/// NumPy's exact PCG64 stream so that the shifts match the Python's.
///
/// The Python's `surrogate_z` takes a Python callable; this takes a
/// closure with the same signature.
pub fn surrogate_z<F>(
    x: &[f64],
    y: &[f64],
    score: F,
    n_surr: usize,
    seed: u128,
) -> Result<f64, TransferError>
where
    F: Fn(&[f64], &[f64]) -> f64,
{
    if x.is_empty() {
        return Err(TransferError::EmptySeries);
    }
    let base = score(x, y);
    let mut rng = Pcg64::from_seed(seed);
    let mut null: Vec<f64> = Vec::with_capacity(n_surr);
    for _ in 0..n_surr {
        let shift = rng.integers(1, x.len() as i64) as usize;
        null.push(score(&roll_right(x, shift), y));
    }
    if null.is_empty() {
        return Ok(0.0);
    }
    let mean = pairwise_sum(&null) / null.len() as f64;
    let var_sum: Vec<f64> = null.iter().map(|&v| (v - mean) * (v - mean)).collect();
    let sd = (pairwise_sum(&var_sum) / null.len() as f64).sqrt();
    if sd == 0.0 {
        return Ok(0.0);
    }
    Ok((base - mean) / sd)
}

/// The symbol frequencies of a symbolic series, exposed for callers that
/// need the plug-in distribution behind the transfer estimate.
pub fn symbol_probs(symbols: &[i64]) -> Result<Vec<f64>, TransferError> {
    Ok(probs_from_symbols(symbols)?)
}
