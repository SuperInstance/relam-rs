# relam-capacity

The discrete channel capacity of the empirical channel, by the
Arimoto-Blahut iteration — the capacity layer of the Rust port of
[SuperInstance/relam](https://github.com/SuperInstance/relam).

## Why it exists

How much information does a point in this flow carry about a point
downstream? Treating a binned source `x` and a binned sink `y` as a
discrete memoryless channel `p(y|x)` and driving the input distribution
towards the capacity-achieving one gives a single number in bits, and that
number is the quantity the original's boundary hypothesis is built on.

**The caveat is not optional.** The real system has memory; this estimator
pretends it does not. The Python's own docstring says so — *"a memoryless
upper bound on a system that really has memory — stated as such wherever we
cite it"* — and this port keeps that caveat rather than burying it. A
capacity computed this way is an upper bound on what the channel can carry
with a stationary memoryless input law, not a measurement of the true
information flow.

**What it is NOT.** No continuous-channel capacity. No noiseless-channel
coding bounds, no achievability or converse results. No channel estimation
beyond the empirical histogram. No input-cost or constrained-capacity
variant. No Blahut-Arimoto variants (extrinsic, time-sharing, Newton
steps). No estimation-error bounds.

## Prior art

Checked on crates.io on 2027-01-01 with a User-Agent header:

| crate | status |
|---|---|
| `relam-capacity` | **free** (404 with a JSON error body) |
| `channel-capacity` 0.1.1 | exists, and has no runtime dependencies — the closest neighbour |
| `information-theory` 0.1.0 | exists — but carries runtime dependencies on `nalgebra` and `serde` |
| `lau-information-theory` 0.1.1 | exists — the brief flagged it specifically; it also carries runtime dependencies on `nalgebra` and `serde` |

**`lau-information-theory` is not used as a dependency, on purpose.** Its
published version has normal (runtime) dependencies on `nalgebra` and
`serde`, and this family ships with zero runtime dependencies. The
iteration below is therefore an independent reimplementation of the same
textbook algorithm, written against the Python original rather than copied
from that crate. It is credited here rather than silently duplicated.

## What the port changed

* The Python's `channel_matrix(x, y, bins)` takes one argument list and
  branches on the input dtype. Here the two branches are separate
  functions, `channel_matrix_symbols` and `channel_matrix_values`, because
  Rust has no dtype to branch on.
* The Python's float branch uses `searchsorted(edges, x) - 1` clipped into
  range — a **third** binning convention, distinct from the entropy and
  transfer crates'. It is reproduced exactly here, and
  `robust_bin_symbols` exposes the same symbol extraction for callers that
  want the symbols rather than the matrix.
* The Python's `arimoto_blahut` returns `(capacity, prior)`; so does
  this.
* The Python's default iteration count is 300 and its default tolerance is
  `1e-10`; both are parameters here.
* Errors are a Rust enum; the Python raises bare exceptions.

**One deviation is irreducible and pinned.** The Python computes
`q = p @ P` through BLAS, whose accumulation order is neither sequential
nor pairwise and is not reproducible in pure Rust. This port accumulates
sequentially. The measured effect on the capacity is **2.38e-15 relative**,
and the parity gate is pinned at 1e-12.

## Theory

**The empirical channel.** For symbol series `x` and `y`:

```text
P(y|x) = count(x, y) / sum_y count(x, y)
```

with the rows normalised, and `1e-300` added to the denominator so that an
empty row does not divide by zero.

**Arimoto-Blahut.** Let `p` be the current input distribution over the
`n_in` rows of `P`:

```text
q(y)   = sum_x p(x) P(y|x)                       # output distribution
D(x)   = sum_y P(y|x) * log2( P(y|x) / q(y) )   # row divergence
p'(x)  = p(x) * 2^D(x)                          # Blahut update
cap    = log2( sum_x p'(x) )                    # after normalisation
```

The iteration stops when the capacity changes by less than `tol`, and the
final `p'` is the capacity-achieving input distribution.

## Limits

* A memoryless upper bound on a system with memory. See the caveat above.
* The capacity depends on the binning, and the binning depends on the
  data's robust scale. A different bin count gives a different number.
* At high domain sizes the capacity of a chaotic trajectory is a
  machine- and seed-sensitive statistic. The Python's own committed
  `results/exp05_capacity.json` is **not** reproducible by the Python
  original itself on every machine: four of its six regimes move on
  re-run. Treat any single capacity number as a draw from a distribution,
  not a constant.
* The 1e-300 in the row normalisation is inherited from the Python and is
  there to avoid a division by zero, not because it is meaningful.
* The parity claim is against NumPy 1.26.4 on one platform.

## License

MIT.
