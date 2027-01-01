//! The coupled map lattice: the cheap second toy.
//!
//! This is the Rust port of `sims/cml.py` from
//! [SuperInstance/relam](https://github.com/SuperInstance/relam).
//!
//! `u_{i,t+1} = (1-eps) f(u_{i,t}) + eps/2 [f(u_{i-1,t}) + f(u_{i+1,t})]`
//! with `f(u) = 4u(1-u)`, the fully chaotic logistic map.
//!
//! `eps` is the knob: strong coupling synchronises the lattice (ordered,
//! laminar-like), weak coupling gives fully developed spatiotemporal chaos.
//! The crossover is sharp, which makes this a cheap parameter sweep before
//! spending Kuramoto-Sivashinsky compute.

use relam_numeric::Pcg64;

/// The logistic map `f(u) = 4u(1-u)`.
pub fn f(u: &[f64]) -> Vec<f64> {
    u.iter().map(|&v| 4.0 * v * (1.0 - v)).collect()
}

/// Run the lattice for `t` steps on `n` sites.
///
/// The initial condition is drawn from NumPy's `default_rng(seed)` with
/// the same uniform stream, so a given seed gives the same lattice as the
/// Python original.
pub fn run(t: usize, n: usize, eps: f64, seed: u128) -> Vec<Vec<f64>> {
    let mut rng = Pcg64::from_seed(seed);
    let mut u: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
    let mut out = Vec::with_capacity(t);
    for _ in 0..t {
        let fu = f(&u);
        let mut next = vec![0.0f64; n];
        for i in 0..n {
            let left = fu[(i + n - 1) % n];
            let right = fu[(i + 1) % n];
            next[i] = (1.0 - eps) * fu[i] + 0.5 * eps * (left + right);
        }
        u = next;
        out.push(u.clone());
    }
    out
}
