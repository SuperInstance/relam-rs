//! A bit-exact re-implementation of NumPy's `default_rng(seed)` stream.
//!
//! NumPy's `Generator` is three separate pieces of machinery, and all three
//! have to travel together if the stream is to match bit-for-bit:
//!
//! 1. `SeedSequence` — the entropy mixer that turns an integer seed into
//!    four 64-bit words.
//! 2. `PCG64` — O'Neill's XSL-RR 128/64 generator.
//! 3. The *distributions* — a 256-entry ziggurat for the normal deviate and
//!    Lemire's bounded-integer algorithm for `integers`.
//!
//! This module carries all three. The payoff is that
//! `relam-ks` can start its Kuramoto-Sivashinsky integration from the same
//! initial condition as the Python original, which is what makes the
//! trajectory comparison meaningful rather than merely "both are chaotic".
//!
//! Reference: NumPy 1.26.4, `numpy/random/bit_generator.pyx`,
//! `numpy/random/src/pcg64/`, `numpy/random/src/distributions/`.

mod pcg64;
mod ziggurat;
mod ziggurat_tables;

pub use pcg64::{Pcg64, SeedSequence};
pub use ziggurat::ziggurat_standard_normal;
