# relam-transfer

Bidirectional transfer entropy over ordinal (Bandt-Pompe) symbols with
circular-shift surrogate nulls — the arrow-of-time layer of the Rust port
of [SuperInstance/relam](https://github.com/SuperInstance/relam).

## Why it exists

The question this crate answers is: *does this system carry information
forward in time differently than it carries it backward?* For a strictly
time-symmetric stationary process the two transfer entropies coincide; their
difference is an empirical arrow of time.

`TE(X -> Y) = I(Y_{t+1} ; X_t^k | Y_t^l)`, estimated as a plug-in
conditional mutual information over joint symbol counts. Two symbol kinds:

* `Ordinal` — Bandt-Pompe permutation patterns of order 3. Parameter free:
  there is no binning scale to choose and therefore nothing to tune.
* `Binned` — fixed-width bins on a robust scale, using the *transfer*
  crate's own binning rule (see below).

The reverse estimate is the same estimator on the time-reversed series.
Their difference is `delta_te`; the headline diagnostic `dte` reverses
both series.

**What it is NOT.** No continuous-variable transfer entropy. No conditional
mutual information estimator other than the plug-in one. No surrogate null
other than circular shifts. No causal inference — this measures information
flow, not causation. No multi-scale or wavelet decomposition, no
time-varying window, no streaming or online estimator.

## Prior art

Checked on crates.io on 2027-01-01 with a User-Agent header:

| crate | status |
|---|---|
| `relam-transfer` | **free** (404 with a JSON error body) |
| `transfer-entropy` 0.1.0 | exists, and has no runtime dependencies — the closest neighbour |
| `information-theory` 0.1.0 | exists — but carries runtime dependencies on `nalgebra` and `serde` |

`transfer-entropy` is the real prior art and is cited here. It is not used
because this crate's requirement is different: it must reproduce the
Python original's numbers **bit-for-bit**, including the Python's own
non-standard permutation-rank function, its three distinct binning
conventions, and NumPy's exact RNG stream for the surrogate shifts. A
general-purpose transfer-entropy crate has no reason to carry any of those.

## What the port changed

**The upstream rank quirk is preserved, not fixed.** The Python's
`_perm_rank` builds the rank with `rank = rank * (len(w) - i) + c`, which
is not the Lehmer code and is not a bijection: for three elements it
produces only **four** distinct ranks `{0, 1, 2, 3}` instead of six. The
Python's published results depend on that behaviour, so this port keeps it
exactly and documents it here rather than silently correcting it. The
parity test asserts the quirk so that a future "fix" cannot slip in
unnoticed.

**The three binning rules stay three.** The Python original has three
different binning conventions — one in `entropy._probs`, one in
`transfer._as_symbols`, and one in `capacity.channel_matrix` — and they
are *not* interchangeable. This crate reproduces the `transfer` one
exactly and does not reuse `relam-entropy`'s binning, because the Python
does not, and quietly unifying them would change the numbers.

Other changes:

* The Python's `kind` string is replaced by the `SymbolKind` enum.
* The Python's `reverse` string (`"y"` or `"both"`) is replaced by the
  `Reverse` enum.
* The Python's `surrogate_z` takes a Python callable; this takes a
  closure `Fn(&[f64], &[f64]) -> f64`.
* Errors are a Rust enum, not Python exceptions.

## Theory

**Transfer entropy.** With symbol histories `X_t^k = (x_t, ..., x_{t-k+1})`
and `Y_t^l`:

```text
TE(X -> Y) = sum_{x,y,y'} p(x, y, y') * log2[ p(y' | x, y) / p(y' | y) ]
```

The implementation encodes the joint tuple `(y_{t+1}, y-history, x-history)`
as a single integer, histograms it, and accumulates the plug-in sum in the
Python's exact order.

**Ordinal symbols (Bandt-Pompe).** For each window of `dim` samples taken
at lag `delay`, the *order pattern* — which sample is largest, second
largest, and so on — is the symbol. It is invariant under any monotone
rescaling of the data, which is why it needs no binning scale.

**Permutation rank (the upstream version).** With `order` the stable
argsort of the window and `c_i` the number of entries of `order[0..i]`
greater than `order[i]`:

```text
rank = 0
for i in 0..len(w): rank = rank * (len(w) - i) + c_i
```

For `len(w) == 3` this yields `{0, 1, 2, 3}` — four values, not six.
The port reproduces this.

**Surrogate null.** Circular shifts of the source series relative to the
target destroy directed coupling while keeping marginals and
autocorrelation intact. The z-score is

```text
z = (base - mean(null)) / std(null)
```

with the shifts drawn from NumPy's exact `default_rng(seed)` stream.

## Limits

* The plug-in estimator is biased for finite samples, more so for large
  alphabets. The surrogate z-score is the Python's answer to that bias and
  is reported alongside the raw number for that reason.
* Only circular shifts are available. Time-reversal surrogates, block
  bootstraps and fourier surrogates are not implemented.
* The surrogate shifts reproduce NumPy's stream only for a scalar seed.
* The estimator requires symbol series of equal length and at least
  `max(k, l) + 1` samples.
* The parity claim is against NumPy 1.26.4 on one platform.

## License

MIT.
