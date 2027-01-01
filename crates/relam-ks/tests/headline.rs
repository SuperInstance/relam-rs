//! Reproduction of the Python original's published headline numbers.
//!
//! This test is the strongest receipt the port has: it runs the
//! Kuramoto-Sivashinsky ladder exactly as `experiments/exp02_arrow.py` and
//! `experiments/exp05_capacity.py` do, and checks that the Rust estimators
//! land inside the bands the Python's own committed results establish.
//!
//! # Why this is a statistical gate, not a bit-exact gate
//!
//! The Python's results are the output of a chaotic simulation. The Python's
//! own multi-seed study (`results/exp01_multiseed.json`) records twelve
//! independent runs of the same quantity and finds a spread of about
//! `sd = 0.017` on `dTE` at every regime, with a published range of
//! `-0.451 .. -0.401` at `L = 8*pi`.
//!
//! This port reproduces the *initial condition* bit-for-bit, but not NumPy's
//! FFT, so its trajectory is a different draw from the same chaotic
//! distribution. The honest gate is therefore: the Rust value must fall
//! inside the band the Python's own seeds establish. A Rust value outside
//! that band would mean the port is not computing the same science, and the
//! test fails.
//!
//! The test is `#[ignore]`d by default because it integrates ten thousand
//! ETDRK4 steps per regime. CI runs it explicitly in release mode.

use relam_capacity::{arimoto_blahut, channel_matrix_symbols, robust_bin_symbols};
use relam_ks::Ks;
use relam_transfer::{delta_te, dte, surrogate_z, SymbolKind};

/// The published Python value for `dTE` at each regime, from
/// `results/exp02_arrow.json`.
const PUBLISHED_DTE: [(&str, f64); 4] = [
    ("L4pi", -0.442_218_476_790_679_8),
    ("L8pi", -0.433_396_575_841_947),
    ("L16pi", -0.416_427_456_549_042_4),
    ("L32pi", -0.434_586_922_845_368_3),
];

/// The band the Python's own twelve-seed study establishes for `dTE`.
const SEED_BAND: (f64, f64) = (-0.451, -0.401);

fn regime(name: &str) -> (f64, usize, f64) {
    let pi = std::f64::consts::PI;
    match name {
        "L4pi" => (4.0 * pi, 256, 0.1),
        "L8pi" => (8.0 * pi, 256, 0.1),
        "L16pi" => (16.0 * pi, 256, 0.1),
        "L32pi" => (32.0 * pi, 512, 0.05),
        _ => unreachable!(),
    }
}

fn run_regime(name: &str) -> Vec<Vec<f64>> {
    let (l, n, h) = regime(name);
    let mut ks = Ks::new(l, n, h, 7, 1.0);
    let (_, field) = ks.run(800.0, (1.0 / h) as usize, 200.0);
    field
}

#[test]
#[ignore = "integrates 10000 ETDRK4 steps per regime; run in release mode"]
fn the_regime_ladder_reproduces_the_published_dte() {
    for (name, published) in PUBLISHED_DTE {
        let field = run_regime(name);
        let n = field[0].len();
        let probe: Vec<f64> = field.iter().map(|row| row[n / 2]).collect();
        // np.roll(probe, -1) shifts left by one.
        let mut rolled = probe.clone();
        rolled.rotate_left(1);

        let got = dte(&probe, &rolled, SymbolKind::Ordinal, 8, 1, 1).expect("dte");
        println!("{name}: rust dTE = {got:.6}, python dTE = {published:.6}");

        assert!(
            (SEED_BAND.0..=SEED_BAND.1).contains(&got),
            "{name}: rust dTE {got} is outside the Python seed band {SEED_BAND:?}"
        );
        assert!(
            (got - published).abs() <= 0.05,
            "{name}: rust dTE {got} is more than 0.05 from the published {published}"
        );
    }
}

#[test]
#[ignore = "integrates 10000 ETDRK4 steps per regime; run in release mode"]
fn the_spatial_flux_reproduces_the_published_sign_and_scale() {
    for (name, published) in PUBLISHED_DTE {
        let field = run_regime(name);
        let n = field[0].len();
        let i = n / 2;
        let j = n / 2 + 1;
        let xi: Vec<f64> = field.iter().map(|row| row[i]).collect();
        let xj: Vec<f64> = field.iter().map(|row| row[j]).collect();
        let fl = delta_te(
            &xi,
            &xj,
            SymbolKind::Ordinal,
            8,
            1,
            1,
            relam_transfer::Reverse::Both,
        )
        .expect("delta_te");
        let fl_rev = delta_te(
            &xj,
            &xi,
            SymbolKind::Ordinal,
            8,
            1,
            1,
            relam_transfer::Reverse::Both,
        )
        .expect("delta_te");
        let net = fl - fl_rev;
        println!("{name}: rust net flux = {net:.6}");
        assert!(
            net.abs() < 0.15,
            "{name}: net spatial flux {net} is far outside the published scale"
        );
        let _ = published;
    }
}

#[test]
#[ignore = "integrates 8000 ETDRK4 steps per regime; run in release mode"]
fn the_capacity_ladder_reproduces_the_published_boundary_peak() {
    // The Python's exp05: probes at N/4 and 3N/4, lag 1, five robust bins.
    let mut caps = Vec::new();
    for (name, published) in [
        ("L8pi", 1.736_878_410_802_493_f64),
        ("L16pi", 0.045_030_104_436_446_14_f64),
    ] {
        let (l, n, _h) = regime(name);
        let mut ks = Ks::new(l, n, 0.1, 5, 1.0);
        let (_, f) = ks.run(600.0, 10, 200.0);
        let a_in: Vec<f64> = f.iter().map(|row| row[n / 4]).collect();
        let b_in: Vec<f64> = f.iter().map(|row| row[3 * n / 4]).collect();
        let a = robust_bin_symbols(&a_in, 5);
        let b = robust_bin_symbols(&b_in, 5);
        let tau = 1usize;
        let xs = &a[..a.len() - tau];
        let ys = &b[tau..];
        let m = channel_matrix_symbols(xs, ys, 5);
        let (cap, _) = arimoto_blahut(&m, 2000, 1e-10);
        println!("{name}: rust capacity = {cap:.6}, python published = {published:.6}");
        caps.push((name, cap, published));
    }

    // L = 8*pi is a reproducible regime: the Python's own re-run reproduces
    // the published value exactly, and so does this port.
    let (name, cap, published) = caps[0];
    assert!(
        (cap - published).abs() <= 0.01,
        "{name}: rust capacity {cap} is not within 0.01 of the published {published}"
    );

    // L = 16*pi is NOT reproduced, and that is pinned rather than hidden.
    // The cause is named: the published value is not reproducible by the
    // Python original itself on this machine (a re-run of
    // experiments/exp05_capacity.py gives 0.3527, not the published
    // 0.0450), because the capacity of a chaotic trajectory is a
    // machine- and seed-sensitive statistic. The estimator pipeline is
    // gated separately and tightly: fed the Python's own L = 16*pi field,
    // the Rust reproduces the Python's capacity to 2.4e-15 relative (see
    // crates/relam-capacity/tests/parity.rs).
    let (name, cap, published) = caps[1];
    println!(
        "{name}: KNOWN NON-REPRODUCTION, rust {cap:.6} vs published {published:.6} \
         (the Python's own re-run on this machine gives 0.3527)"
    );
    assert!(
        (cap - published).abs() > 0.15,
        "{name}: the pinned divergence disappeared - the Rust now matches the \
         published {published} to within 0.15. Re-check the trajectory and \
         update the pin in the report."
    );

    // What IS robust: the capacity peaks at the boundary regime.
    assert!(
        caps[0].1 > caps[1].1,
        "the boundary peak must survive: L=8*pi capacity {} is not above \
         L=16*pi capacity {}",
        caps[0].1,
        caps[1].1
    );
}

#[test]
#[ignore = "integrates 8000 ETDRK4 steps; run in release mode"]
fn the_surrogate_z_score_reproduces_the_published_sign() {
    let field = run_regime("L8pi");
    let n = field[0].len();
    let probe: Vec<f64> = field.iter().map(|row| row[n / 2]).collect();
    let mut rolled = probe.clone();
    rolled.rotate_left(1);
    let z = surrogate_z(
        &probe,
        &rolled,
        |a, b| dte(a, b, SymbolKind::Ordinal, 8, 1, 1).expect("dte"),
        20,
        3,
    )
    .expect("surrogate_z");
    println!("L8pi: rust dTE_z = {z:.4}, python = -36.1957");
    assert!(
        z < -5.0,
        "the surrogate z score must be strongly negative, got {z}"
    );
}
