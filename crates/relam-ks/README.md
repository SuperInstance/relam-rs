# relam-ks

The one-dimensional Kuramoto-Sivashinsky equation, integrated with dealiased
ETDRK4, with a zero-dependency complex FFT and a NumPy-identical initial
condition — the simulator layer of the Rust port of
[SuperInstance/relam](https://github.com/SuperInstance/relam).

## Why it exists

The laminar-to-turbulent boundary is studied on a canonical toy: the
Kuramoto-Sivashinsky equation,

```text
u_t = -u u_x - u_xx - u_xxxx,   x in [0, L], periodic
```

whose zero state is linearly stable for `L < 2*pi` and which develops a
ladder of regimes above it:

| `L` | regime |
|---|---|
| `4*pi` | coherent pulsating structures (ordered) |
| `8*pi` | intermittent turbulent bursts — the boundary |
| `16*pi` | sustained spatiotemporal chaos |
| `32*pi` | developed chaos |

This crate exists because the original's results rest on this integrator,
and because reproducing the original's *initial condition* bit-for-bit is
possible: NumPy's `default_rng(seed)` is carried over whole.

**What it is NOT.** No analysis tools — the estimators live in
`relam-entropy`, `relam-transfer` and `relam-capacity`. No FFTW, no
`rustfft`, no `ndarray`: the transform is in-crate and radix-2 only, so
the grid size must be a power of two. No non-power-of-two grids, no
non-periodic boundary conditions, no higher-dimensional variants, no
forcing, no adaptive step size.

## Prior art

Checked on crates.io on 2027-01-01 with a User-Agent header:

| crate | status |
|---|---|
| `relam-ks` | **free** (404 with a JSON error body) |
| `kuramoto-sivashinsky` | **free** |

There is no general-purpose Kuramoto-Sivashinsky crate on crates.io at the
date of writing. The nearest neighbours are general ODE/PDE solvers, which
do not provide the ETDRK4 contour-integral coefficients, the 2/3-rule
truncation applied to the solution, or NumPy-identical initial conditions.

## What the port changed

**The initial condition is bit-exact.** `1e-3 * rng.standard_normal(N)`
with `rng = numpy.random.default_rng(seed)` is reproduced exactly: the
`SeedSequence` entropy mixer, PCG64 XSL-RR 128/64, the 256-entry ziggurat
and Lemire's bounded integers all travel with this port, via
`relam-numeric`. The committed fixture asserts this bit-for-bit.

**The FFT is not NumPy's.** This crate carries its own radix-2
decimation-in-time transform; NumPy uses pocketfft, which selects different
codelets and rounds differently. The measured deviation after ten ETDRK4
steps is **1.06e-12 relative** on the field and **8.28e-16 relative** on
the ETDRK4 coefficients. At `L >= 8*pi` the system is chaotic and that
difference is amplified exponentially, so the two trajectories separate.
This is the "same algorithm, different rounding" case, and the cause is
named rather than hidden.

Other changes:

* The Python's `snapshot()` packs the state into one complex array of
  length `N + 2`; here it is a `Snapshot` struct with the same contents.
* The Python's `regime_presets()` returns a dict; here it returns a
  `Vec<(&str, f64)>`.
* The Python's `u()` is a method returning the physical field; here it is
  `field()`.
* Errors are Rust panics with clear messages on invalid grid sizes rather
  than Python's implicit `ValueError`.

**The 2/3 rule is applied to the solution, not to the nonlinearity.** The
Python's comment is explicit: masking only the nonlinearity leaves modes in
`(N/3, N/2]` free to alias-fold into the band and blows up at `t ~ 350`.
That is preserved.

## Theory

**ETDRK4 with the Kassam-Trefethen contour integral.** The linear operator
is `L = k^2 - nu k^4` in Fourier space, and the scheme's coefficients are
obtained from a 16-point contour integral in the complex plane:

```text
hL  = h * L
r   = exp(i*pi*(j + 0.5)/16),  j = 0..15
LR  = hL + r
E   = exp(hL)
E2  = exp(hL/2)
Q   = h * Re mean_j ( (exp(LR/2) - 1) / LR )
f1  = h * Re mean_j ( (-4 - LR + exp(LR)(4 - 3LR + LR^2)) / LR^3 )
f2  = h * Re mean_j ( (2 + LR + exp(LR)(-2 + LR)) / LR^3 )
f3  = h * Re mean_j ( (-4 - 3LR - LR^2 + exp(LR)(4 - LR)) / LR^3 )
```

and the step is

```text
Nv = -0.5i k F[u^2]
a  = E2 v + Q Nv
Na = -0.5i k F[u^2(a)]
b  = E2 v + Q Na
Nb = -0.5i k F[u^2(b)]
c  = E2 a + Q (2 Nb - Nv)
Nc = -0.5i k F[u^2(c)]
v  = E v + f1 Nv + 2 f2 (Na + Nb) + f3 Nc
```

**Dealiasing.** The 2/3 rule is applied to the *solution* every step:
modes with `|m| > N/3` are zeroed. With the input truncated, the
quadratic product computed on the N-grid is alias-free in the retained
band (Orszag).

**Hermitian projection.** Every step, `v` is projected onto its
Hermitian-symmetric part, `v <- 0.5 (v + conj(roll(v[::-1], 1)))`, and the
zero and Nyquist modes are pinned to zero. Without this the imaginary
component of `v` is a free linear ghost that reaches O(1) in about 400
time units and pollutes `ifft(v).real`.

**The quench protocol.** `set_nu` raises the viscosity multiplier so that
`nu k^4 - k^2 > 0` for every active mode; the formerly turbulent large
scales become linearly stable and must drain nonlinearly. This is the
cleanest one-dimensional analogue of relaminarization.

## Limits

* The trajectory is **not** bit-exact against NumPy, and cannot be made so
  without reimplementing pocketfft's exact codelet sequence and rounding.
  The initial condition *is* bit-exact; the divergence enters through the
  FFT and is amplified by the chaos.
* At `L >= 8*pi` the trajectory is a chaotic draw. Any statistic computed
  from it — including the capacity — is seed- and machine-sensitive. The
  Python's own committed capacity results are not reproducible by the Python
  original itself at four of six regimes.
* The grid size must be a power of two.
* The contour integral uses a fixed 16 points, as the Python does. No
  convergence study on that choice is included.
* The coupled map lattice included here is the original's cheap second toy;
  it is not a scientific claim of its own.

## License

MIT.
