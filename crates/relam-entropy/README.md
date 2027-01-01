# relam-entropy

Plug-in Shannon, Renyi and Tsallis entropy over fixed-width robust bins —
the estimator layer of the Rust port of
[SuperInstance/relam](https://github.com/SuperInstance/relam).

## Why it exists

The laminar-to-turbulent boundary is measured here with *intermittency
statistics*: how heavy are the tails of the increment distribution, and how
does that change as the system goes from ordered to chaotic. That needs a
histogram estimator that does not quietly destroy the tails it is supposed
to measure.

So the binning is fixed-width on a **robust** scale — median, a
median-absolute-deviation scaled by 1.4826 to be sigma-consistent, and a
half-width of five scaled MADs — and the alphabet is capped at 64
symbols, because past that a plug-in estimate is noise-dominated.

**Quantile binning is deliberately absent.** The Python original tried it
and **rejected** it: quantile bins force a near-uniform marginal by
construction, which erases exactly the heavy-tail structure these estimators
exist to find. The measured symptom was that every regime pinned at
`H = log2(bins)`. There is no switch to turn it on here, and that is on
purpose.

**What it is NOT.** No continuous-entropy estimators (KDE, k-nearest
neighbour, differential entropy). No bias correction — the Python has none,
so neither does this. No sample-size correction of any kind. No
time-series or streaming API. No transfer entropy (that is
`relam-transfer`); no channel capacity (that is `relam-capacity`).

## Prior art

Checked on crates.io on 2027-01-01 with a User-Agent header:

| crate | status |
|---|---|
| `relam-entropy` | **free** (404 with a JSON error body) |
| `entropy` 0.4.3 | exists — general-purpose information-theoretic measures |
| `information-theory` 0.1.0 | exists — but carries runtime dependencies on `nalgebra` and `serde`, which the zero-dependency law forbids |
| `lau-information-theory` 0.1.1 | exists — same dependency problem |

`entropy` and the `information-theory` family are the obvious prior art
and are cited rather than used: two of them carry runtime dependencies that
this family may not. What none of them does is reproduce the Python
original's **binning rule** bit-for-bit, which is the whole requirement
here.

## What the port changed

* The Python's `_probs` is private and raises `ValueError` above an
  alphabet of 64. Here the cap is a public constant and the failure is an
  `EntropyError::AlphabetTooLarge`.
* The Python's `tsallis` accepts a `base` argument and ignores it. This
  port **omits** the argument rather than pretending it does something.
* The Python's `_probs` accepts an integer array and skips binning
  entirely. That path is exposed separately as `probs_from_symbols` and
  the `*_symbols` variants, because a single Rust function cannot be
  "sometimes binned, sometimes not" without an enum.
* `shannon`, `renyi` and `tsallis` take the log base as an explicit
  argument; Rust has no default arguments.
* `increments` returns an empty vector for `tau == 0`, where the Python
  raises a NumPy shape error.
* The Python's `x.std() or 1.0` truthiness trick — which substitutes 1.0
  only when the standard deviation is exactly zero — is reproduced exactly,
  including the fact that a NaN standard deviation is left alone.

## Theory

For a distribution `p` estimated by a histogram:

**Shannon** (bits, for `base = 2`):

```text
H = -sum_i p_i * ln(p_i) / ln(base)
```

**Renyi**, order `alpha > 0`, `alpha != 1`:

```text
H_alpha = ln( sum_i p_i^alpha ) / (1 - alpha) / ln(base)
```

**Tsallis**, order `q > 0`, `q != 1`:

```text
H_q = (1 - sum_i p_i^q) / (q - 1)
```

Tsallis is not log-base rescalable, so it is reported in its natural form
whatever base you ask for.

The **binning rule**:

```text
med  = median(x)
mad  = median(|x - med|) * 1.4826          # sigma-consistent
half = 5 * (mad if mad > 0 else (std(x) or 1.0))
edges = linspace(med - half, med + half, bins + 1)
keep = (x >= edges[0]) & (x <= edges[-1])  # tail mass is dropped, not binned
symbols = digitize(x[keep], edges[1:-1])
p = counts[counts > 0] / counts.sum()
```

## Limits

* Plug-in bias is real and grows with alphabet size and falls with sample
  size. This crate does not correct for it and does not pretend to.
* The alphabet cap of 64 is a guard against noise, not a recommendation.
* Out-of-range samples are dropped, so the returned distribution is
  conditioned on the binning window. That is the Python's behaviour and it
  is the behaviour that makes the numbers comparable.
* The exactness claim is against NumPy 1.26.4 on one platform. Where the
  platform's `libm` differs in the last bit, the bit-exact rows of the
  parity table move to the 1e-16 rows.

## License

MIT.
