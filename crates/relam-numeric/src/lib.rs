#![forbid(unsafe_code)]
#![deny(missing_docs)]

//! The NumPy-parity numeric core behind the `relam-rs` port.
//!
//! This crate exists for one reason: the Python original ([SuperInstance/relam])
//! computes its science with NumPy, and NumPy's float64 reductions are **not**
//! naive left-to-right sums. They are *pairwise* sums with a fixed
//! accumulator layout, and the difference is visible in the last two or three
//! bits of every downstream number.
//!
//! Reproducing the Python's headline results to the last bit therefore means
//! reproducing NumPy's summation order, not merely writing the same formula.
//! Every function in this crate was transcribed from the NumPy 1.26.4 source
//! and verified bit-for-bit against NumPy on the same machine.
//!
//! # What is in here
//!
//! * `reduce` — `pairwise_sum`, `mean`, `std`, `median`: NumPy's
//!   reduction order, transcribed.
//! * `array` — `linspace`, `digitize`, `searchsorted`, `bincount`,
//!   `unique_sorted`, `roll`: the binning primitives the estimators share.
//! * `rng` — a bit-exact re-implementation of `numpy.random.default_rng(seed)`:
//!   `SeedSequence`, PCG64 XSL-RR 128/64, the 256-entry ziggurat used by
//!   `standard_normal`, and Lemire's bounded-integer algorithm.
//!
//! # What is NOT in here
//!
//! * No estimators. Those live in `relam-entropy`, `relam-transfer` and
//!   `relam-capacity`.
//! * No NumPy-compatibility guarantees beyond the functions named above.
//! * No NaN semantics. NumPy's `partition` puts NaNs last; this crate's
//!   `median` uses a total ordering that puts positive NaNs last and negative
//!   NaNs first. Feed it finite data.
//!
//! [SuperInstance/relam]: https://github.com/SuperInstance/relam

mod array;
mod reduce;

pub mod rng;

pub use array::{
    bincount, bincount_weighted, digitize, linspace, linspace_open, roll_right, searchsorted_left,
    searchsorted_right, unique_sorted_i64,
};
pub use reduce::{mean, median, pairwise_sum, std};
pub use rng::{Pcg64, SeedSequence};
