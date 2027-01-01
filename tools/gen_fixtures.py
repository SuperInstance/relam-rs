#!/usr/bin/env python3
"""Generate the parity fixtures for the relam-rs port.

The fixtures are the *oracle* for the Rust test suite: they are produced by
the Python original (SuperInstance/relam) and committed to this repository, so
that CI can run the Rust against them without Python installed.

Provenance is recorded inside every fixture file:
  - the exact git commit of the Python original,
  - the NumPy and Python versions used,
  - the path of this generator.

Usage:
    RELAM_PY=/path/to/relam python3 tools/gen_fixtures.py

If RELAM_PY is unset the script falls back to /home/caseydigennaro/relam-py.
"""

from __future__ import annotations

import json
import os
import platform
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
PY_REPO = Path(os.environ.get("RELAM_PY", "/home/caseydigennaro/relam-py"))
sys.path.insert(0, str(PY_REPO))

from relam.entropy import _probs, increments, renyi, shannon, tsallis  # noqa: E402
from relam.transfer import _as_symbols, _perm_rank, delta_te, ordinal, surrogate_z, te  # noqa: E402
from relam.asymmetry import dte as asym_dte  # noqa: E402
from relam.capacity import arimoto_blahut, capacity_bits, channel_matrix  # noqa: E402
from sims.ks import KS, regime_presets  # noqa: E402

#: The bin count used by the Python's exp05 capacity experiment.
BINS = 5


def symbols_from_probe(f, bins=BINS):
    """Fixed-width robust-bin symbols, copied from experiments/exp05_capacity.py."""
    x = np.asarray(f, dtype=float)
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    half = 5.0 * (mad if mad > 0 else (x.std() or 1.0))
    edges = np.linspace(med - half, med + half, bins + 1)
    idx = np.searchsorted(edges, x) - 1
    return np.clip(idx, 0, bins - 1)


def hexf(x: float) -> str:
    """The IEEE-754 bit pattern of a float, as 16 hex digits."""
    return format(struct.unpack("<Q", struct.pack("<d", float(x)))[0], "016x")


def hexu(x: int) -> str:
    return format(int(x), "016x")


#: Relative tolerance for the Blahut-Arimoto quantities, whose only source of
#: divergence is NumPy's BLAS-backed matrix-vector product.
TOL_BA = 1e-12

#: Relative tolerance for the Kuramoto-Sivashinsky quantities, whose only
#: source of divergence is the FFT implementation.
TOL_KS = 1e-11


def head(extra: dict) -> list[str]:
    commit = subprocess.check_output(
        ["git", "-C", str(PY_REPO), "rev-parse", "HEAD"], text=True
    ).strip()
    return [
        "#relam-fixture v1",
        f"meta python_commit {commit}",
        f"meta numpy_version {np.__version__}",
        f"meta python_version {platform.python_version()}",
        "meta generator tools/gen_fixtures.py",
    ] + [f"meta {k} {v}" for k, v in extra.items()]


def emit(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    print(f"wrote {path} ({len(lines)} lines)")


# --------------------------------------------------------------------------
# relam-numeric
# --------------------------------------------------------------------------

def gen_numeric() -> None:
    lines = head({"crate": "relam-numeric"})
    rng = np.random.default_rng(20260101)
    for i, n in enumerate([1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 63, 64, 100, 127, 128, 129, 200, 500, 1000]):
        x = rng.normal(size=n) * (1.0 + 0.1 * i)
        lines.append(f"case reductions_n{n}")
        lines.append("x " + " ".join(hexf(v) for v in x))
        lines.append(f"expect_f64 sum {hexf(np.sum(x))}")
        lines.append(f"expect_f64 mean {hexf(np.mean(x))}")
        lines.append(f"expect_f64 std {hexf(np.std(x))}")
        lines.append(f"expect_f64 median {hexf(np.median(x))}")
        lines.append(f"tol_rel sum {hexf(0.0)}")
        lines.append(f"tol_rel mean {hexf(0.0)}")
        lines.append(f"tol_rel std {hexf(0.0)}")
        lines.append(f"tol_rel median {hexf(0.0)}")

    for i, (a, b, n) in enumerate(
        [(0.0, 1.0, 3), (0.0, 1.0, 17), (-3.5, 2.25, 10), (1e-9, 1.0, 5), (12.0, -4.0, 8)]
    ):
        y = np.linspace(a, b, n)
        lines.append(f"case linspace_{i}")
        lines.append(f"param_f64 start {hexf(a)}")
        lines.append(f"param_f64 stop {hexf(b)}")
        lines.append(f"param_usize num {n}")
        lines.append("expect_f64s linspace " + " ".join(hexf(v) for v in y))

    for i, n in enumerate([3, 7, 12, 21]):
        x = rng.normal(size=n)
        bins = np.linspace(-1.0, 1.0, 5)
        lines.append(f"case digitize_{i}")
        lines.append("x " + " ".join(hexf(v) for v in x))
        lines.append("param_f64s bins " + " ".join(hexf(v) for v in bins))
        lines.append("expect_u64s digitize " + " ".join(hexu(v) for v in np.digitize(x, bins[1:-1])))
        lines.append(
            "expect_u64s searchsorted_left "
            + " ".join(hexu(v) for v in np.searchsorted(bins[1:-1], x, side="left"))
        )
        lines.append(
            "expect_u64s bincount " + " ".join(hexu(v) for v in np.bincount(np.digitize(x, bins[1:-1])))
        )

    for seed in [0, 1, 5, 7, 42, 1234]:
        g = np.random.default_rng(seed)
        raw = g.bit_generator.random_raw(8)
        g2 = np.random.default_rng(seed)
        normals = g2.standard_normal(6)
        g3 = np.random.default_rng(seed)
        ints = [int(g3.integers(1, 97)) for _ in range(8)]
        lines.append(f"case rng_seed{seed}")
        lines.append(f"param_u128 seed {seed}")
        lines.append("expect_u64s raw " + " ".join(hexu(v) for v in raw))
        lines.append("expect_f64s normals " + " ".join(hexf(v) for v in normals))
        lines.append("expect_u64s ints " + " ".join(hexu(v) for v in ints))

    emit(REPO / "crates/relam-numeric/tests/fixtures/numeric.fx", lines)


# --------------------------------------------------------------------------
# relam-entropy
# --------------------------------------------------------------------------

def gen_entropy() -> None:
    lines = head({"crate": "relam-entropy"})
    rng = np.random.default_rng(4242)
    cases = []
    for n in [64, 257, 1000]:
        cases.append(("gauss", rng.normal(size=n)))
    cases.append(("heavy_tail", rng.standard_t(2.0, size=500) * 3.0))
    cases.append(("uniform", rng.random(400)))
    cases.append(("constant", np.full(200, 1.25)))
    for name, x in cases:
        lines.append(f"case {name}_n{len(x)}")
        lines.append("x " + " ".join(hexf(v) for v in x))
        lines.append(f"expect_f64 shannon {hexf(shannon(x))}")
        lines.append(f"expect_f64 renyi2 {hexf(renyi(x, alpha=2.0))}")
        lines.append(f"expect_f64 renyi3 {hexf(renyi(x, alpha=3.0))}")
        lines.append(f"expect_f64 renyi05 {hexf(renyi(x, alpha=0.5))}")
        lines.append(f"expect_f64 tsallis2 {hexf(tsallis(x, q=2.0))}")
        lines.append(f"expect_f64 tsallis3 {hexf(tsallis(x, q=3.0))}")
        lines.append("expect_f64s probs " + " ".join(hexf(v) for v in _probs(x)))
        for key in ["shannon", "renyi2", "renyi3", "renyi05", "tsallis2", "tsallis3"]:
            lines.append(f"tol_rel {key} 0x0000000000000000")

    x = rng.normal(size=300)
    lines.append("case increments_tau3")
    lines.append("x " + " ".join(hexf(v) for v in x))
    lines.append("expect_f64s increments " + " ".join(hexf(v) for v in increments(x, 3)))
    emit(REPO / "crates/relam-entropy/tests/fixtures/entropy.fx", lines)


# --------------------------------------------------------------------------
# relam-transfer
# --------------------------------------------------------------------------

def gen_transfer() -> None:
    lines = head({"crate": "relam-transfer"})
    rng = np.random.default_rng(31337)
    for i, n in enumerate([200, 400]):
        x = rng.normal(size=n)
        y = np.roll(x, 1) + 0.35 * rng.normal(size=n)
        lines.append(f"case te_{i}")
        lines.append("x " + " ".join(hexf(v) for v in x))
        lines.append("y " + " ".join(hexf(v) for v in y))
        lines.append(f"expect_f64 te_ordinal {hexf(te(x, y, kind='ordinal'))}")
        lines.append(f"expect_f64 te_ordinal_rev {hexf(te(x, y, kind='ordinal', reverse=True))}")
        lines.append(f"expect_f64 te_binned {hexf(te(x, y, kind='binned', bins=8))}")
        lines.append(f"expect_f64 dte_both {hexf(asym_dte(x, y))}")
        lines.append(f"expect_f64 delta_te_y {hexf(delta_te(x, y, reverse='y'))}")
        lines.append(f"expect_f64 delta_te_both {hexf(delta_te(x, y, reverse='both'))}")
        lines.append(
            "expect_f64 surrogate_z "
            + hexf(surrogate_z(x, y, lambda a, b: asym_dte(a, b), n_surr=20, seed=3))
        )
        for key in ["te_ordinal", "te_ordinal_rev", "te_binned", "dte_both", "delta_te_y", "delta_te_both", "surrogate_z"]:
            lines.append(f"tol_rel {key} 0x0000000000000000")

    # ordinal symbols and the perm-rank quirk
    for i, n in enumerate([9, 17, 40]):
        x = rng.normal(size=n)
        syms = ordinal(x, dim=3, delay=1)
        lines.append(f"case ordinal_{i}")
        lines.append("x " + " ".join(hexf(v) for v in x))
        lines.append("expect_u64s symbols " + " ".join(hexu(v) for v in syms))
        lines.append(f"expect_u64 max_symbol {hexu(syms.max())}")
        lines.append(f"expect_u64 distinct_symbols {hexu(len(set(syms.tolist())))}")

    # perm_rank over every permutation of length 3, plus the documented quirk
    import itertools

    for perm in itertools.permutations([1.0, 2.0, 3.0]):
        lines.append(f"case permrank_{'_'.join(str(int(p)) for p in perm)}")
        lines.append("x " + " ".join(hexf(v) for v in perm))
        lines.append(f"expect_u64 rank {hexu(_perm_rank(np.array(perm)))}")
    # The arrow-of-time estimator on a REAL chaotic trajectory. This
    # isolates the estimator pipeline from the trajectory divergence: the
    # Rust computes dTE on a Python field and must match bit-for-bit.
    ks = KS(L=8 * np.pi, N=256, h=0.1, seed=7)
    _, field = ks.run(800.0, sample_every=int(1.0 / 0.1), burn=200.0)
    probe = field[:, field.shape[1] // 2]
    rolled = np.roll(probe, -1)
    lines.append("case ks_L8pi_dte")
    lines.append("x " + " ".join(hexf(v) for v in probe))
    lines.append("y " + " ".join(hexf(v) for v in rolled))
    lines.append(f"expect_f64 dte {hexf(asym_dte(probe, rolled))}")
    lines.append("tol_rel dte 0x0000000000000000")

    emit(REPO / "crates/relam-transfer/tests/fixtures/transfer.fx", lines)


# --------------------------------------------------------------------------
# relam-capacity
# --------------------------------------------------------------------------

def gen_capacity() -> None:
    lines = head({"crate": "relam-capacity"})
    rng = np.random.default_rng(9090)
    for i, (nx, ny, bins) in enumerate([(5, 4, 8), (3, 3, 4), (8, 8, 8)]):
        x = rng.integers(0, nx, size=400).astype(np.int64)
        y = rng.integers(0, ny, size=400).astype(np.int64)
        lines.append(f"case symbols_{i}")
        lines.append("x " + " ".join(hexf(float(v)) for v in x))
        lines.append("y " + " ".join(hexf(float(v)) for v in y))
        lines.append(f"param_usize bins {bins}")
        lines.append(f"expect_f64 capacity {hexf(capacity_bits(x, y, bins=bins))}")
        p = channel_matrix(x, y, bins=bins)
        flat = [float(v) for row in p for v in row]
        lines.append("expect_f64s channel " + " ".join(hexf(v) for v in flat))
        cap, prior = arimoto_blahut(p, tol=1e-10, iters=2000)
        lines.append(f"expect_f64 blahut_cap {hexf(cap)}")
        lines.append("expect_f64s prior " + " ".join(hexf(float(v)) for v in prior))
        # The BLAS matmul inside Arimoto-Blahut is not bit-reproducible in
        # pure Rust, so these are the only non-zero tolerances here.
        lines.append(f"tol_rel capacity {hexf(TOL_BA)}")
        lines.append(f"tol_rel blahut_cap {hexf(TOL_BA)}")
        lines.append(f"tol_rel prior {hexf(TOL_BA)}")
        lines.append(f"tol_rel channel {hexf(0.0)}")   # bit-exact

    for i, n in enumerate([300, 700]):
        x = rng.normal(size=n)
        y = 0.7 * np.roll(x, 5) + 0.3 * rng.normal(size=n)
        lines.append(f"case values_{i}")
        lines.append("x " + " ".join(hexf(v) for v in x))
        lines.append("y " + " ".join(hexf(v) for v in y))
        lines.append("param_usize bins 8")
        cap = capacity_bits(x, y, bins=8)
        lines.append(f"expect_f64 capacity {hexf(cap)}")
        lines.append(f"tol_rel capacity {hexf(TOL_BA)}")

    # The capacity pipeline on a REAL chaotic trajectory: the Rust builds
    # the channel from a Python field and must land on the Python's number.
    for tag, L in [("L8pi", 8 * np.pi), ("L16pi", 16 * np.pi)]:
        ks = KS(L=L, N=256, h=0.1, seed=5)
        _, f = ks.run(600, sample_every=int(1.0 / 0.1), burn=200)
        a_in = f[:, 256 // 4]
        b_in = f[:, 3 * 256 // 4]
        a = symbols_from_probe(a_in)
        b = symbols_from_probe(b_in)
        m = channel_matrix(a[:-1], b[1:], bins=BINS)
        cap = arimoto_blahut(m, tol=1e-10, iters=2000)[0]
        lines.append(f"case ks_{tag}_tau1")
        lines.append("x " + " ".join(hexf(v) for v in a_in))
        lines.append("y " + " ".join(hexf(v) for v in b_in))
        lines.append(f"param_usize bins {BINS}")
        lines.append("param_usize tau 1")
        lines.append(f"expect_f64 capacity {hexf(cap)}")
        lines.append(f"tol_rel capacity {hexf(TOL_BA)}")

    emit(REPO / "crates/relam-capacity/tests/fixtures/capacity.fx", lines)


# --------------------------------------------------------------------------
# relam-ks
# --------------------------------------------------------------------------

def gen_ks() -> None:
    lines = head({"crate": "relam-ks"})

    # 1. The initial condition: bit-exact, because the PCG64 + ziggurat
    #    stream is reproduced exactly.
    for seed in [1, 5, 7]:
        g = np.random.default_rng(seed)
        u0 = 1e-3 * g.standard_normal(8)
        lines.append(f"case ic_seed{seed}")
        lines.append(f"param_u128 seed {seed}")
        lines.append("expect_f64s ic " + " ".join(hexf(v) for v in u0))
        for key in ["ic"]:
            lines.append(f"tol_rel {key} 0x0000000000000000")

    # 2. The ETDRK4 coefficients for a representative configuration.
    L, N, h, nu = 8 * np.pi, 256, 0.1, 1.0
    ks = KS(L=L, N=N, h=h, seed=7, nu=nu)
    idx = [0, 1, 2, 3, 5, 17, 64, 128]
    lines.append("case coeffs_L8pi")
    lines.append(f"param_f64 length {hexf(float(L))}")
    lines.append(f"param_usize grid {N}")
    lines.append(f"param_f64 dt {hexf(float(h))}")
    lines.append(f"param_f64 nu {hexf(float(nu))}")
    lines.append(f"param_u128 seed 7")
    lines.append("param_usizes sample_idx " + " ".join(str(i) for i in idx))
    for name, arr in [("e", ks.E), ("e2", ks.E2), ("q", ks.Q), ("f1", ks.f1), ("f2", ks.f2), ("f3", ks.f3)]:
        vals = [float(np.real(arr[i])) for i in idx]
        lines.append(f"expect_f64s {name}_re " + " ".join(hexf(v) for v in vals))
        # The contour-integral means and the complex division round
        # differently from NumPy by a few ULP; 1e-12 relative is a wide
        # margin over the measured deviation.
        lines.append(f"tol_rel {name}_re {hexf(TOL_KS)}")

    # 3. The field after a short integration: same algorithm, different
    #    rounding (the FFT differs from pocketfft).
    ks2 = KS(L=L, N=N, h=h, seed=7, nu=nu)
    ks2.step(10)
    field = ks2.u()
    lines.append("case field_t1")
    lines.append(f"param_f64 length {hexf(float(L))}")
    lines.append(f"param_usize grid {N}")
    lines.append(f"param_f64 dt {hexf(float(h))}")
    lines.append(f"param_f64 nu {hexf(float(nu))}")
    lines.append("param_u128 seed 7")
    lines.append("param_usize steps 10")
    lines.append("expect_f64s field " + " ".join(hexf(v) for v in field))
    lines.append(f"tol_rel field {hexf(TOL_KS)}")

    # 4. The energy, which is a scalar summary of the same trajectory.
    lines.append(f"expect_f64 energy {hexf(ks2.energy())}")
    lines.append(f"tol_rel energy {hexf(TOL_KS)}")

    emit(REPO / "crates/relam-ks/tests/fixtures/ks.fx", lines)


if __name__ == "__main__":
    gen_numeric()
    gen_entropy()
    gen_transfer()
    gen_capacity()
    gen_ks()
    print("all fixtures generated")
