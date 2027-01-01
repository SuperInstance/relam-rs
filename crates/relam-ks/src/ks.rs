//! The one-dimensional Kuramoto-Sivashinsky equation, integrated with
//! dealiased ETDRK4.
//!
//! This is the Rust port of `sims/ks.py` from
//! [SuperInstance/relam](https://github.com/SuperInstance/relam).

use crate::complex::Complex;
use crate::fft::{fft, ifft};
use relam_numeric::{linspace_open, mean, pairwise_sum, Pcg64};

/// The number of points on the ETDRK4 contour integral.
const ETDRK4_POINTS: usize = 16;

/// The ETDRK4 coefficients, exposed for the parity harness.
#[derive(Debug, Clone, Copy)]
pub struct Coefficients<'a> {
    /// The exponential of the linear operator.
    pub e: &'a [Complex],
    /// The half-step exponential of the linear operator.
    pub e2: &'a [Complex],
    /// The first contour-integral coefficient.
    pub q: &'a [Complex],
    /// The second contour-integral coefficient.
    pub f1: &'a [Complex],
    /// The third contour-integral coefficient.
    pub f2: &'a [Complex],
    /// The fourth contour-integral coefficient.
    pub f3: &'a [Complex],
}

/// The 1D Kuramoto-Sivashinsky equation,
/// `u_t = -u u_x - u_xx - u_xxxx` on `[0, L]` with periodic boundaries.
///
/// The zero state is linearly stable for `L < 2*pi`; above that a ladder of
/// regimes follows, and the Python original names them:
///
/// | `L`      | regime                                        |
/// |-----------|-----------------------------------------------|
/// | `4*pi`   | coherent pulsating structures (ordered)        |
/// | `8*pi`   | intermittent turbulent bursts (the boundary)   |
/// | `16*pi`  | sustained spatiotemporal chaos                 |
/// | `32*pi`  | developed chaos                                |
///
/// # What "same algorithm, different rounding" means here
///
/// The initial condition is `1e-3 * rng.standard_normal(N)`. This port
/// reproduces NumPy's `standard_normal` **bit-for-bit**, so the starting
/// field is identical to the Python's. It does not reproduce NumPy's FFT:
/// this crate uses its own radix-2 transform, which differs from pocketfft
/// by a few ULP. At `L >= 8*pi` the system is chaotic, so that few-ULP
/// difference is amplified exponentially and the two trajectories separate.
///
/// The trajectory is therefore *the same algorithm with different rounding*.
/// The estimator outputs computed from either trajectory agree within a
/// measured tolerance, and that tolerance is pinned in the README and
/// enforced by the parity test. See `docs` in the repository root.
#[derive(Debug, Clone)]
pub struct Ks {
    l: f64,
    n: usize,
    h: f64,
    nu: f64,
    x: Vec<f64>,
    k: Vec<f64>,
    v: Vec<Complex>,
    keep: Vec<bool>,
    t: f64,
    e: Vec<Complex>,
    e2: Vec<Complex>,
    q: Vec<Complex>,
    f1: Vec<Complex>,
    f2: Vec<Complex>,
    f3: Vec<Complex>,
}

impl Ks {
    /// Build a solver and take the first step from the seeded initial field.
    ///
    /// `seed` seeds NumPy's `default_rng`, so the same seed gives the
    /// same initial condition as the Python original.
    pub fn new(l: f64, n: usize, h: f64, seed: u128, nu: f64) -> Self {
        assert!(n.is_power_of_two(), "grid size must be a power of two");
        let x = linspace_open(0.0, l, n);
        let k = wavenumbers(l, n);
        let mut ks = Ks {
            l,
            n,
            h,
            nu,
            x,
            k,
            v: Vec::new(),
            keep: Vec::new(),
            t: 0.0,
            e: Vec::new(),
            e2: Vec::new(),
            q: Vec::new(),
            f1: Vec::new(),
            f2: Vec::new(),
            f3: Vec::new(),
        };
        ks.cache_coeffs();

        let mut rng = Pcg64::from_seed(seed);
        let mut u0: Vec<f64> = (0..n).map(|_| 1e-3 * rng.standard_normal()).collect();
        let m = mean(&u0);
        for v in u0.iter_mut() {
            *v -= m;
        }
        ks.v = fft(&u_to_complex(&u0));

        // The 2/3 rule is applied to the SOLUTION, not just to the
        // nonlinearity: with the input truncated, the quadratic product on
        // the N-grid is alias-free in the retained band.
        let m_idx = signed_mode_numbers(n);
        ks.keep = m_idx.iter().map(|&m| m.abs() <= (n as f64) / 3.0).collect();
        ks.t = 0.0;
        ks
    }

    /// The domain length.
    pub fn length(&self) -> f64 {
        self.l
    }

    /// The grid size.
    pub fn grid_size(&self) -> usize {
        self.n
    }

    /// The time step.
    pub fn dt(&self) -> f64 {
        self.h
    }

    /// The viscosity multiplier.
    pub fn viscosity(&self) -> f64 {
        self.nu
    }

    /// The simulated time reached so far.
    pub fn time(&self) -> f64 {
        self.t
    }

    /// The spatial grid.
    pub fn grid(&self) -> &[f64] {
        &self.x
    }

    /// The wavenumbers.
    pub fn wavenumbers(&self) -> &[f64] {
        &self.k
    }

    /// The spectral state.
    pub fn state(&self) -> &[Complex] {
        &self.v
    }

    /// The 2/3 truncation mask.
    pub fn keep_mask(&self) -> &[bool] {
        &self.keep
    }

    /// The ETDRK4 coefficients, for the parity harness.
    pub fn coefficients(&self) -> Coefficients<'_> {
        Coefficients {
            e: &self.e,
            e2: &self.e2,
            q: &self.q,
            f1: &self.f1,
            f2: &self.f2,
            f3: &self.f3,
        }
    }

    /// Change the viscosity multiplier mid-flight (the quench protocol).
    ///
    /// Raising `nu` so that `nu*k^4 - k^2 > 0` for every active mode makes
    /// the formerly-turbulent large scales linearly stable; they must then
    /// drain nonlinearly. This is the cleanest one-dimensional analogue of
    /// relaminarization.
    pub fn set_nu(&mut self, nu: f64) {
        self.nu = nu;
        self.cache_coeffs();
    }

    /// Recompute the ETDRK4 coefficients for the current `h` and `nu`.
    fn cache_coeffs(&mut self) {
        let n = self.n;
        let h = self.h;
        let mut lin = vec![0.0f64; n];
        for i in 0..n {
            // NumPy computes k**2 as a square and k**4 through libm's pow.
            lin[i] = self.k[i] * self.k[i] - self.nu * self.k[i].powf(4.0);
        }
        let h_l: Vec<f64> = lin.iter().map(|&l| h * l).collect();

        let mut r = Vec::with_capacity(ETDRK4_POINTS);
        for j in 0..ETDRK4_POINTS {
            let ang = (std::f64::consts::PI * (j as f64 + 0.5)) / ETDRK4_POINTS as f64;
            r.push(Complex::new(ang.cos(), ang.sin()));
        }

        let mut e = Vec::with_capacity(n);
        let mut e2 = Vec::with_capacity(n);
        let mut q = Vec::with_capacity(n);
        let mut f1 = Vec::with_capacity(n);
        let mut f2 = Vec::with_capacity(n);
        let mut f3 = Vec::with_capacity(n);

        for &hl in &h_l {
            let lr: Vec<Complex> = r.iter().map(|&z| Complex::new(hl + z.re, z.im)).collect();
            let lr_half: Vec<Complex> = lr.iter().map(|z| *z / 2.0).collect();
            let lr2: Vec<Complex> = lr.iter().map(|z| z.square()).collect();
            let lr3: Vec<Complex> = lr.iter().map(|z| z.cube()).collect();

            let q_terms: Vec<Complex> = (0..ETDRK4_POINTS)
                .map(|j| (lr_half[j].exp() - Complex::new(1.0, 0.0)).divide(lr[j]))
                .collect();
            let f1_terms: Vec<Complex> = (0..ETDRK4_POINTS)
                .map(|j| {
                    let head = Complex::new(-4.0, 0.0) - lr[j];
                    let tail = Complex::new(4.0, 0.0) - (lr[j] * 3.0) + lr2[j];
                    (head + lr[j].exp() * tail).divide(lr3[j])
                })
                .collect();
            let f2_terms: Vec<Complex> = (0..ETDRK4_POINTS)
                .map(|j| {
                    let head = Complex::new(2.0, 0.0) + lr[j];
                    let tail = Complex::new(-2.0, 0.0) + lr[j];
                    (head + lr[j].exp() * tail).divide(lr3[j])
                })
                .collect();
            let f3_terms: Vec<Complex> = (0..ETDRK4_POINTS)
                .map(|j| {
                    let head = Complex::new(-4.0, 0.0) - (lr[j] * 3.0) - lr2[j];
                    let tail = Complex::new(4.0, 0.0) - lr[j];
                    (head + lr[j].exp() * tail).divide(lr3[j])
                })
                .collect();

            e.push(Complex::new(hl, 0.0).exp());
            e2.push(Complex::new(hl / 2.0, 0.0).exp());
            q.push(Complex::new(h * sequential_mean_re(&q_terms), 0.0));
            f1.push(Complex::new(h * sequential_mean_re(&f1_terms), 0.0));
            f2.push(Complex::new(h * sequential_mean_re(&f2_terms), 0.0));
            f3.push(Complex::new(h * sequential_mean_re(&f3_terms), 0.0));
        }

        self.e = e;
        self.e2 = e2;
        self.q = q;
        self.f1 = f1;
        self.f2 = f2;
        self.f3 = f3;
    }

    /// The nonlinear term `-0.5i k F[u^2]`.
    fn nonlinear(&self, v: &[Complex]) -> Vec<Complex> {
        let u: Vec<f64> = ifft(v).iter().map(|z| z.re).collect();
        let uu: Vec<f64> = u.iter().map(|&a| a * a).collect();
        let fuu = fft(&u_to_complex(&uu));
        (0..self.n)
            .map(|i| Complex::new(0.0, -0.5 * self.k[i]) * fuu[i])
            .collect()
    }

    /// Advance the simulation by `n` steps of size `h`.
    pub fn step(&mut self, n: usize) {
        for _ in 0..n {
            let nv = self.nonlinear(&self.v);
            let a: Vec<Complex> = (0..self.n)
                .map(|i| self.e2[i] * self.v[i] + self.q[i] * nv[i])
                .collect();
            let na = self.nonlinear(&a);
            let b: Vec<Complex> = (0..self.n)
                .map(|i| self.e2[i] * self.v[i] + self.q[i] * na[i])
                .collect();
            let nb = self.nonlinear(&b);
            let c: Vec<Complex> = (0..self.n)
                .map(|i| self.e2[i] * a[i] + self.q[i] * (nb[i] * 2.0 - nv[i]))
                .collect();
            let nc = self.nonlinear(&c);
            let mut v = vec![Complex::default(); self.n];
            for i in 0..self.n {
                let term1 = self.e[i] * self.v[i] + self.f1[i] * nv[i];
                let term2 = (self.f2[i] * 2.0) * (na[i] + nb[i]);
                v[i] = term1 + term2 + self.f3[i] * nc[i];
            }
            self.v = v;
            self.t += self.h;
            // Hermitian projection every step: the imaginary component of v
            // is a free linear ghost that would otherwise grow to O(1) and
            // pollute ifft(v).real.
            let n = self.n;
            let rev: Vec<Complex> = self.v.iter().rev().copied().collect();
            let rolled = roll_right(&rev, 1);
            for i in 0..n {
                self.v[i] = (self.v[i] + rolled[i].conj()) * 0.5;
            }
            self.v[0] = Complex::default();
            self.v[n / 2] = Complex::default();
        }
        // The 2/3 truncation of the solution itself.
        for i in 0..self.n {
            if !self.keep[i] {
                self.v[i] = Complex::default();
            }
        }
    }

    /// The physical field.
    pub fn field(&self) -> Vec<f64> {
        ifft(&self.v).iter().map(|z| z.re).collect()
    }

    /// The mean square energy of the field.
    pub fn energy(&self) -> f64 {
        let u = self.field();
        let uu: Vec<f64> = u.iter().map(|&a| a * a).collect();
        0.5 * (pairwise_sum(&uu) / u.len() as f64)
    }

    /// A full copy of the state, for branch-restore experiments.
    ///
    /// The Python packs `v`, `t` and `nu` into one complex array; this
    /// returns the same information in a struct.
    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            v: self.v.clone(),
            t: self.t,
            nu: self.nu,
        }
    }

    /// Restore a state captured by [`snapshot`].
    pub fn restore(&mut self, snap: &Snapshot) {
        self.v = snap.v.clone();
        self.t = snap.t;
        self.set_nu(snap.nu);
    }

    /// Integrate for `t` time units, sampling every `sample_every` steps.
    ///
    /// Returns the sample times and the sampled fields.
    pub fn run(&mut self, t: f64, sample_every: usize, burn: f64) -> (Vec<f64>, Vec<Vec<f64>>) {
        if burn > 0.0 {
            self.step((burn / self.h) as usize);
        }
        let nsteps = (t / self.h) as usize;
        let mut out = Vec::with_capacity(nsteps / sample_every.max(1) + 1);
        for i in 0..nsteps {
            self.step(1);
            if i % sample_every == 0 {
                out.push(self.field());
            }
        }
        let times = (0..out.len())
            .map(|i| i as f64 * sample_every as f64 * self.h)
            .collect();
        (times, out)
    }
}

/// A captured solver state.
#[derive(Debug, Clone)]
pub struct Snapshot {
    /// The spectral state.
    pub v: Vec<Complex>,
    /// The simulated time.
    pub t: f64,
    /// The viscosity multiplier.
    pub nu: f64,
}

/// The regime ladder, as the Python's `sims.ks.regime_presets`.
pub fn regime_presets() -> Vec<(&'static str, f64)> {
    vec![
        ("L4pi", 4.0 * std::f64::consts::PI),
        ("L8pi", 8.0 * std::f64::consts::PI),
        ("L16pi", 16.0 * std::f64::consts::PI),
        ("L32pi", 32.0 * std::f64::consts::PI),
    ]
}

/// The wavenumbers `2*pi*fftfreq(N, d=L/N)`, as NumPy computes them.
fn wavenumbers(l: f64, n: usize) -> Vec<f64> {
    let d = l / n as f64;
    let val = 1.0 / (n as f64 * d);
    signed_mode_numbers(n)
        .iter()
        .map(|&r| (2.0 * std::f64::consts::PI) * (r * val))
        .collect()
}

/// The signed mode numbers behind `numpy.fft.fftfreq`.
fn signed_mode_numbers(n: usize) -> Vec<f64> {
    let mut res: Vec<f64> = (0..n).map(|i| i as f64).collect();
    for v in res.iter_mut().skip(n / 2) {
        *v -= n as f64;
    }
    res
}

/// Promote a real slice to complex values.
fn u_to_complex(u: &[f64]) -> Vec<Complex> {
    u.iter().map(|&a| Complex::new(a, 0.0)).collect()
}

/// The mean of the real parts of a row, summed in NumPy's axis-reduction order.
///
/// NumPy reduces along the last axis with a plain sequential accumulation
/// (not the pairwise summation used by `np.sum` on a flat array), so this
/// does the same.
fn sequential_mean_re(row: &[Complex]) -> f64 {
    if row.is_empty() {
        return f64::NAN;
    }
    let mut acc = row[0].re;
    for z in &row[1..] {
        acc += z.re;
    }
    acc / row.len() as f64
}

/// Circular shift to the right, as `numpy.roll`.
fn roll_right(x: &[Complex], shift: usize) -> Vec<Complex> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let s = shift % n;
    let mut out = vec![Complex::default(); n];
    for i in 0..n {
        out[i] = x[(i + n - s) % n];
    }
    out
}
