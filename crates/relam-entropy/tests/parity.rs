mod common;

use common::{assert_exact, load};
use relam_entropy::{increments, probs, renyi, shannon, tsallis};

const FIXTURE: &str = "tests/fixtures/entropy.fx";

#[test]
fn entropy_estimators_are_bit_exact_against_numpy() {
    let fx = load(FIXTURE);
    let mut checked = 0;
    for case in &fx.cases {
        if case.name.starts_with("increments_") {
            continue;
        }
        let x = case.x();
        let p = probs(&x, None).expect("probs must succeed");
        let want_p = case.f64s("probs");
        assert_eq!(p.len(), want_p.len(), "{}: probs length", case.name);
        for (i, (g, w)) in p.iter().zip(want_p.iter()).enumerate() {
            assert_exact(&format!("{}: probs[{i}]", case.name), *g, *w);
        }
        assert_exact(
            &format!("{}: shannon", case.name),
            shannon(&x, None, 2.0).expect("shannon"),
            case.expect("shannon"),
        );
        assert_exact(
            &format!("{}: renyi2", case.name),
            renyi(&x, 2.0, None, 2.0).expect("renyi2"),
            case.expect("renyi2"),
        );
        assert_exact(
            &format!("{}: renyi3", case.name),
            renyi(&x, 3.0, None, 2.0).expect("renyi3"),
            case.expect("renyi3"),
        );
        assert_exact(
            &format!("{}: renyi05", case.name),
            renyi(&x, 0.5, None, 2.0).expect("renyi05"),
            case.expect("renyi05"),
        );
        assert_exact(
            &format!("{}: tsallis2", case.name),
            tsallis(&x, 2.0, None).expect("tsallis2"),
            case.expect("tsallis2"),
        );
        assert_exact(
            &format!("{}: tsallis3", case.name),
            tsallis(&x, 3.0, None).expect("tsallis3"),
            case.expect("tsallis3"),
        );
        checked += 1;
    }
    assert!(checked >= 5, "expected the full entropy set, got {checked}");
}

#[test]
fn increments_match_numpy_bit_for_bit() {
    let fx = load(FIXTURE);
    for case in &fx.cases {
        if !case.name.starts_with("increments_") {
            continue;
        }
        let x = case.x();
        let got = increments(&x, 3);
        let want = case.f64s("increments");
        assert_eq!(got.len(), want.len(), "{}: increments length", case.name);
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert_exact(&format!("{}: increments[{i}]", case.name), *g, *w);
        }
    }
}

#[test]
fn probabilities_sum_to_one() {
    let x: Vec<f64> = (0..500)
        .map(|i| ((i * 37) % 101) as f64 * 0.1 - 3.0)
        .collect();
    let p = probs(&x, None).expect("probs");
    let total: f64 = p.iter().sum();
    assert!(
        (total - 1.0).abs() < 1e-12,
        "the plug-in distribution must be normalised, got {total}"
    );
}

#[test]
fn a_constant_series_has_zero_entropy() {
    let x = vec![1.25f64; 200];
    let h = shannon(&x, None, 2.0).expect("shannon");
    assert!(
        h.abs() < 1e-12,
        "a constant series occupies one bin and must carry zero bits, got {h}"
    );
}

#[test]
fn the_generalised_entropies_approach_shannon_at_order_one() {
    let x: Vec<f64> = (0..500)
        .map(|i| ((i * 37) % 101) as f64 * 0.1 - 3.0)
        .collect();
    let h_bits = shannon(&x, None, 2.0).expect("shannon");
    let h_nats = h_bits * std::f64::consts::LN_2;
    let q = 1.0 + 1e-6;
    let r = renyi(&x, q, None, 2.0).expect("renyi");
    let t = tsallis(&x, q, None).expect("tsallis");
    assert!(
        (r - h_bits).abs() < 1e-4,
        "renyi at order one must approach shannon, got {r} vs {h_bits}"
    );
    assert!(
        (t - h_nats).abs() < 1e-4,
        "tsallis at order one must approach the nats-valued shannon, got {t} vs {h_nats}"
    );
}

#[test]
fn an_alphabet_larger_than_the_cap_is_an_error() {
    let symbols: Vec<i64> = (0..100).collect();
    let err = relam_entropy::probs_from_symbols(&symbols).expect_err("the alphabet cap must bite");
    assert!(
        matches!(err, relam_entropy::EntropyError::AlphabetTooLarge { .. }),
        "expected the alphabet cap, got {err:?}"
    );
}
