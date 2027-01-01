# relam-numeric

The NumPy-parity numeric core behind the `relam-rs` port: float reductions
that reproduce NumPy's summation order bit-for-bit, the binning primitives
the estimators share, and a bit-exact `numpy.random.default_rng(seed)`.

## Why it exists

NumPy's float64 `sum` is **not** a left-to-right sum. It is a pairwise sum
with a fixed accumulator layout: eight accumulators for lengths up to 128,
folded as `((r0+r1)+(r2+r3)) + ((r4+r5)+(r6+r7))`, and a recursive split
above that. `np.mean`, `np.std` and `np.median` inherit that order.
Write the same formula in Rust with a naive loop and you get a different
number in the last two or three bits — and, downstream, a different
scientific result.

This crate exists so that the rest of the family never has to think about
that again. It carries:

* `pairwise_sum`, `mean`, `std`, `median` — NumPy's reduction order,
  transcribed from `numpy/core/src/umath/loops_utils.h.src`.
* `linspace`, `digitize`, `searchsorted`, `bincount`, `roll` — the
  array primitives the estimators bin with.
* `Pcg64` — NumPy's `SeedSequence`, PCG64 XSL-RR 128/64, the 256-entry
  ziggurat behind `standard_normal`, and Lemire's bounded-integer
  algorithm behind `integers`.

**What it is NOT.** It is not a NumPy reimplementation and does not try to
be. There is no ndarray, no broadcasting, no dtypes, no ufunc machinery, and
no linear algebra. There is no RNG beyond the PCG64 family, and no
distributions beyond the normal and the bounded uniform. If you want a
NumPy, use a NumPy.

## Prior art

Checked on crates.io on 2027-01-01 with a User-Agent header:

| crate | status |
|---|---|
| `relam-numeric` | **free** (404 with a JSON error body) |
| `ndarray` 0.17.2 | exists — a full ndarray replacement, far larger in scope, and it carries runtime dependencies |
| `simd` 0.2.5 | exists — portable SIMD, a different problem |
| `numpy-rust` | **free** |

`ndarray` is the obvious neighbour and is not used: this family ships with
zero runtime dependencies, and `ndarray` has them. This crate also does
something `ndarray` does not: it reproduces NumPy's *reduction order* and
NumPy's *exact RNG stream*, which is the entire point.

## What the port changed

This crate has no Python ancestor — it is the layer that makes the rest of
the port bit-exact — but the behaviours it pins are worth naming:

* `pairwise_sum` starts from `-0.0`, so a slice of all `-0.0` sums to
  `-0.0` exactly as NumPy's does. A naive `0.0` seed gets this wrong.
* `median` averages the two central order statistics with the same
  `(-0.0 + a) + b` shape NumPy's `mean` produces, not the algebraically
  equivalent `(a + b) / 2.0`, which can differ in the last bit for
  signed-zero input.
* `linspace` overwrites its last element with `stop` exactly, which is why
  `linspace(0.0, 1.0, 3)[2] == 1.0` and not `0.9999999999999999`.
* `Pcg64::integers` reproduces NumPy's *delegation*: NumPy routes a
  32-bit-width interval to the **32-bit** Lemire algorithm, which consumes
  half a 64-bit draw per value. Using the 64-bit variant instead changes
  every surrogate shift.
* `Pcg64::standard_normal` reproduces NumPy's 256-entry ziggurat exactly,
  including the tail branch's `log1p` usage.

NaN semantics differ: NumPy's `partition` puts NaNs last; `median` here
uses a total ordering that puts positive NaNs last and negative NaNs first.
Feed it finite data.

## Theory

NumPy's pairwise summation (as transcribed from
`loops_utils.h.src`, with `PW_BLOCKSIZE = 128`):

```text
n < 8:        res = -0.0; for each x: res += x
8 <= n <= 128:
    r[0..8] = x[0..8]
    for i in 8, 16, ... while i < n - (n % 8): r[j] += x[i+j]
    res = ((r0+r1) + (r2+r3)) + ((r4+r5) + (r6+r7))
    for the remaining n % 8 elements: res += x
n > 128:      n2 = n/2; n2 -= n2 % 8;  sum(x[0..n2]) + sum(x[n2..n])
```

The variance follows NumPy's `_var`: a one-pass mean, squared deviations,
and a pairwise sum of those.

The ziggurat normal draws a 52-bit integer `rabs`, looks it up in a
256-entry table, and returns `rabs * wi[idx]` when `rabs < ki[idx]`
(99.3% of the time); otherwise it falls into the tail, where a rejection
test against `fi[]` decides.

Lemire's bounded integer, in the 32-bit form NumPy uses for small
intervals: draw `m = u32 * (rng+1)`; if the low half `leftover` is below
`rng+1`, reject and redraw while `leftover < (2^32-1 - rng) % (rng+1)`;
the result is `m >> 32`.

## Limits

* One pass, one layout. This is not a general numeric library and does not
  try to be.
* The ziggurat tables are 256-entry data transcribed from NumPy 1.26.4.
  A future NumPy could change them; the fixture suite would catch it.
* `std` and `mean` are one-pass and inherit NumPy's own numerical
  behaviour rather than improving on it.
* NaN handling is not NumPy's.

## License

MIT.
