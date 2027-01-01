#![forbid(unsafe_code)]
#![deny(missing_docs)]

//! Kuramoto-Sivashinsky and the coupled map lattice.
//!
//! This is the Rust port of `sims/ks.py` and `sims/cml.py` from
//! [SuperInstance/relam](https://github.com/SuperInstance/relam).
//!
//! # The honest caveat, up front
//!
//! The Python original's initial condition comes from
//! `numpy.random.default_rng(seed).standard_normal(N)`. This port
//! reproduces that stream **bit-for-bit** — the PCG64 generator, NumPy's
//! `SeedSequence`, and the 256-entry ziggurat are all carried over — so the
//! initial field is identical.
//!
//! It does **not** reproduce NumPy's FFT. This crate uses its own radix-2
//! transform, which differs from pocketfft by a few ULP. At `L >= 8*pi` the
//! Kuramoto-Sivashinsky system is chaotic, so those few ULP are amplified
//! exponentially and the two trajectories separate.
//!
//! The trajectory is therefore labelled **"same algorithm, different
//! rounding"**. The cause is named: the FFT implementation, amplified by the
//! chaos of the system. The estimator outputs computed from either trajectory
//! agree within a measured tolerance, and the deviation is pinned by cause
//! rather than hidden behind a loosened gate.
//!
//! # What is NOT in this crate
//!
//! * No analysis tools. The estimators live in `relam-entropy`,
//!   `relam-transfer` and `relam-capacity`.
//! * No FFTW, no `rustfft`, no `ndarray`: the transform is in-crate.
//! * No non-power-of-two grids.

mod cml;
mod complex;
mod fft;
mod ks;

pub use cml::{f as logistic_map, run as cml_run};
pub use complex::Complex;
pub use fft::{fft, ifft};
pub use ks::{regime_presets, Coefficients, Ks, Snapshot};
