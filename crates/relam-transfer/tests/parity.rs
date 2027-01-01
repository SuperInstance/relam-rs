mod common;

use common::{assert_exact, load};
use relam_transfer::{
    as_symbols, delta_te, dte, ordinal, perm_rank, surrogate_z, te, Reverse, SymbolKind,
};

const FIXTURE: &str = "tests/fixtures/transfer.fx";

#[test]
fn transfer_entropy_is_bit_exact_against_numpy() {
    let fx = load(FIXTURE);
    let mut checked = 0;
    for case in &fx.cases {
        if !case.name.starts_with("te_") {
            continue;
        }
        let x = case.x();
        let y = case.y();
        assert_exact(
            &format!("{}: te_ordinal", case.name),
            te(&x, &y, SymbolKind::Ordinal, 8, 1, 1, false).expect("te"),
            case.expect("te_ordinal"),
        );
        assert_exact(
            &format!("{}: te_ordinal_rev", case.name),
            te(&x, &y, SymbolKind::Ordinal, 8, 1, 1, true).expect("te"),
            case.expect("te_ordinal_rev"),
        );
        assert_exact(
            &format!("{}: te_binned", case.name),
            te(&x, &y, SymbolKind::Binned, 8, 1, 1, false).expect("te"),
            case.expect("te_binned"),
        );
        assert_exact(
            &format!("{}: dte_both", case.name),
            dte(&x, &y, SymbolKind::Ordinal, 8, 1, 1).expect("dte"),
            case.expect("dte_both"),
        );
        assert_exact(
            &format!("{}: delta_te_y", case.name),
            delta_te(&x, &y, SymbolKind::Ordinal, 8, 1, 1, Reverse::Target).expect("delta_te"),
            case.expect("delta_te_y"),
        );
        assert_exact(
            &format!("{}: delta_te_both", case.name),
            delta_te(&x, &y, SymbolKind::Ordinal, 8, 1, 1, Reverse::Both).expect("delta_te"),
            case.expect("delta_te_both"),
        );
        assert_exact(
            &format!("{}: surrogate_z", case.name),
            surrogate_z(
                &x,
                &y,
                |a, b| dte(a, b, SymbolKind::Ordinal, 8, 1, 1).expect("dte"),
                20,
                3,
            )
            .expect("surrogate_z"),
            case.expect("surrogate_z"),
        );
        checked += 1;
    }
    assert!(
        checked >= 2,
        "expected the full transfer set, got {checked}"
    );
}

#[test]
fn the_arrow_of_time_estimator_is_bit_exact_on_a_real_trajectory() {
    // The probe series and its time shift come straight from the Python's
    // Kuramoto-Sivashinsky run, so this checks the estimator pipeline on a
    // genuinely chaotic field rather than on synthetic noise.
    let fx = load(FIXTURE);
    let mut checked = 0;
    for case in &fx.cases {
        if !case.name.starts_with("ks_") {
            continue;
        }
        let x = case.x();
        let y = case.y();
        assert_exact(
            &format!("{}: dte", case.name),
            dte(&x, &y, SymbolKind::Ordinal, 8, 1, 1).expect("dte"),
            case.expect("dte"),
        );
        checked += 1;
    }
    assert!(checked >= 1, "expected the trajectory case");
}

#[test]
fn ordinal_symbols_are_bit_exact_against_numpy() {
    let fx = load(FIXTURE);
    let mut checked = 0;
    for case in &fx.cases {
        if !case.name.starts_with("ordinal_") {
            continue;
        }
        let x = case.x();
        let syms = ordinal(&x, 3, 1).expect("ordinal");
        let want = case.u64s("symbols");
        assert_eq!(syms.len(), want.len(), "{}: symbol count", case.name);
        for (i, (g, w)) in syms.iter().zip(want.iter()).enumerate() {
            assert_eq!(*g as u64, *w, "{}: symbol[{i}]", case.name);
        }
        let max = syms.iter().copied().max().unwrap_or(0) as u64;
        assert_eq!(max, case.expect_u64("max_symbol"), "{}: max", case.name);
        let distinct = syms.iter().collect::<std::collections::BTreeSet<_>>().len() as u64;
        assert_eq!(
            distinct,
            case.expect_u64("distinct_symbols"),
            "{}: distinct",
            case.name
        );
        checked += 1;
    }
    assert!(checked >= 3, "expected the full ordinal set, got {checked}");
}

#[test]
fn perm_rank_preserves_the_upstream_quirk() {
    let fx = load(FIXTURE);
    let mut checked = 0;
    for case in &fx.cases {
        if !case.name.starts_with("permrank_") {
            continue;
        }
        let w = case.x();
        assert_eq!(
            perm_rank(&w) as u64,
            case.expect_u64("rank"),
            "{}: perm_rank",
            case.name
        );
        checked += 1;
    }
    assert_eq!(
        checked, 6,
        "all six permutations of length three must be checked"
    );

    // The quirk itself: the upstream rank is not a bijection, so only four
    // distinct ranks exist for three elements. This is preserved, not fixed.
    let perms = [
        [1.0, 2.0, 3.0],
        [1.0, 3.0, 2.0],
        [2.0, 1.0, 3.0],
        [2.0, 3.0, 1.0],
        [3.0, 1.0, 2.0],
        [3.0, 2.0, 1.0],
    ];
    let ranks: std::collections::BTreeSet<i64> = perms.iter().map(|p| perm_rank(p)).collect();
    assert_eq!(
        ranks.len(),
        4,
        "the upstream perm_rank must keep producing only four distinct ranks, got {ranks:?}"
    );
    assert_eq!(
        ranks.iter().copied().max().unwrap(),
        3,
        "the upstream perm_rank must never exceed 3 for three elements"
    );
}

#[test]
fn binned_symbols_are_clipped_into_range() {
    let x: Vec<f64> = (0..200).map(|i| i as f64 * 10.0).collect();
    let syms = as_symbols(&x, SymbolKind::Binned, 8).expect("binned symbols");
    assert_eq!(syms.len(), x.len());
    assert!(
        syms.iter().all(|&s| (0..8).contains(&s)),
        "binned symbols must be clipped into [0, bins)"
    );
}

#[test]
fn transfer_entropy_of_a_series_against_itself_is_small() {
    let x: Vec<f64> = (0..600).map(|i| ((i * 37) % 101) as f64 * 0.1).collect();
    let y: Vec<f64> = (0..600).map(|i| ((i * 53) % 97) as f64 * 0.1).collect();
    let v = te(&x, &y, SymbolKind::Ordinal, 8, 1, 1, false).expect("te");
    assert!(
        v.abs() < 0.05,
        "uncorrelated series must give a small transfer entropy, got {v}"
    );
}
