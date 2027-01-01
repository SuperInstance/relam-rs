mod common;

use common::{assert_matches, load};
use relam_capacity::{
    arimoto_blahut, capacity_bits_symbols, capacity_bits_values, channel_matrix_symbols,
    channel_matrix_values, robust_bin_symbols,
};

const FIXTURE: &str = "tests/fixtures/capacity.fx";

fn rel_dev(actual: f64, expected: f64) -> f64 {
    if expected == 0.0 {
        actual.abs()
    } else {
        (actual - expected).abs() / expected.abs()
    }
}

#[test]
fn capacity_matches_numpy_within_the_measured_tolerance() {
    let fx = load(FIXTURE);
    let mut checked = 0;
    let mut worst = 0.0f64;
    for case in &fx.cases {
        if case.name.starts_with("symbols_") {
            let x: Vec<i64> = case.x().into_iter().map(|v| v as i64).collect();
            let y: Vec<i64> = case.y().into_iter().map(|v| v as i64).collect();
            let bins = case.param_usize("bins");

            let p = channel_matrix_symbols(&x, &y, bins);
            let flat: Vec<f64> = p.iter().flatten().copied().collect();
            let want = case.f64s("channel");
            assert_eq!(flat.len(), want.len(), "{}: channel shape", case.name);
            for (i, (g, w)) in flat.iter().zip(want.iter()).enumerate() {
                assert_matches(
                    &format!("{}: channel[{i}]", case.name),
                    *g,
                    *w,
                    case.tol("channel"),
                );
            }

            let cap = capacity_bits_symbols(&x, &y, bins);
            assert_matches(
                &format!("{}: capacity", case.name),
                cap,
                case.expect("capacity"),
                case.tol("capacity"),
            );
            worst = worst.max(rel_dev(cap, case.expect("capacity")));

            let (blahut_cap, prior) = arimoto_blahut(&p, 2000, 1e-10);
            assert_matches(
                &format!("{}: blahut_cap", case.name),
                blahut_cap,
                case.expect("blahut_cap"),
                case.tol("blahut_cap"),
            );
            let want_prior = case.f64s("prior");
            for (i, (g, w)) in prior.iter().zip(want_prior.iter()).enumerate() {
                assert_matches(
                    &format!("{}: prior[{i}]", case.name),
                    *g,
                    *w,
                    case.tol("prior"),
                );
            }
            checked += 1;
        } else if case.name.starts_with("ks_") {
            // The capacity pipeline on a real Python chaotic trajectory: the
            // Rust builds the channel from a Python field and must land on
            // the Python's own number.
            let x = case.x();
            let y = case.y();
            let bins = case.param_usize("bins");
            let tau = case.param_usize("tau");
            let a = robust_bin_symbols(&x, bins);
            let b = robust_bin_symbols(&y, bins);
            let m = channel_matrix_symbols(&a[..a.len() - tau], &b[tau..], bins);
            let (cap, _) = arimoto_blahut(&m, 2000, 1e-10);
            assert_matches(
                &format!("{}: capacity", case.name),
                cap,
                case.expect("capacity"),
                case.tol("capacity"),
            );
            worst = worst.max(rel_dev(cap, case.expect("capacity")));
            checked += 1;
        } else if case.name.starts_with("values_") {
            let x = case.x();
            let y = case.y();
            let bins = case.param_usize("bins");
            let p = channel_matrix_values(&x, &y, bins);
            assert_eq!(p.len(), bins, "{}: channel rows", case.name);
            let cap = capacity_bits_values(&x, &y, bins);
            assert_matches(
                &format!("{}: capacity", case.name),
                cap,
                case.expect("capacity"),
                case.tol("capacity"),
            );
            worst = worst.max(rel_dev(cap, case.expect("capacity")));
            checked += 1;
        }
    }
    assert!(
        checked >= 7,
        "expected the full capacity set, got {checked}"
    );
    println!("max relative capacity deviation: {worst:e}");
}

#[test]
fn an_identity_channel_has_capacity_log2_of_its_arity() {
    let n = 4usize;
    let mut p = vec![vec![0.0f64; n]; n];
    for (i, row) in p.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let (cap, prior) = arimoto_blahut(&p, 300, 1e-10);
    assert!(
        (cap - (n as f64).log2()).abs() < 1e-9,
        "an identity channel has capacity log2(n), got {cap}"
    );
    for v in &prior {
        assert!(
            (v - 1.0 / n as f64).abs() < 1e-9,
            "prior {v} is not uniform"
        );
    }
}

#[test]
fn a_noiseless_binary_channel_has_capacity_one_bit() {
    let p = vec![vec![1.0f64, 0.0], vec![0.0, 1.0]];
    let (cap, _) = arimoto_blahut(&p, 300, 1e-10);
    assert!(
        (cap - 1.0).abs() < 1e-9,
        "a noiseless binary channel has capacity one bit, got {cap}"
    );
}

#[test]
fn a_channel_rows_are_normalised() {
    let x: Vec<i64> = (0..100).map(|i| i % 3).collect();
    let y: Vec<i64> = (0..100).map(|i| (i * 7) % 4).collect();
    let p = channel_matrix_symbols(&x, &y, 8);
    for row in &p {
        let total: f64 = row.iter().sum();
        assert!(
            (total - 1.0).abs() < 1e-9,
            "every channel row must sum to one, got {total}"
        );
    }
}
