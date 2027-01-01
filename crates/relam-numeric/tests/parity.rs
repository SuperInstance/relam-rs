mod common;

use common::{assert_exact, load};
use relam_numeric::{
    bincount, digitize, linspace, mean, median, pairwise_sum, searchsorted_left, std, Pcg64,
};

const FIXTURE: &str = "tests/fixtures/numeric.fx";

#[test]
fn fixture_provenance_is_recorded() {
    let fx = load(FIXTURE);
    let commit = fx
        .meta
        .get("python_commit")
        .expect("fixture must record the python commit");
    assert_eq!(
        commit, "2a095f267206484dd901022885dac11759812c3b",
        "the fixture must be pinned to the audited Python commit"
    );
    assert_eq!(
        fx.meta.get("numpy_version").map(String::as_str),
        Some("1.26.4"),
        "the fixture must record the numpy version it was generated with"
    );
}

#[test]
fn reductions_are_bit_exact_against_numpy() {
    let fx = load(FIXTURE);
    let mut checked = 0;
    for case in &fx.cases {
        if !case.name.starts_with("reductions_") {
            continue;
        }
        let x = case.x();
        assert_exact(
            &format!("{}: sum", case.name),
            pairwise_sum(&x),
            case.expect("sum"),
        );
        assert_exact(
            &format!("{}: mean", case.name),
            mean(&x),
            case.expect("mean"),
        );
        assert_exact(&format!("{}: std", case.name), std(&x), case.expect("std"));
        assert_exact(
            &format!("{}: median", case.name),
            median(&x),
            case.expect("median"),
        );
        checked += 1;
    }
    assert!(
        checked >= 19,
        "expected the full length ladder, got {checked}"
    );
}

#[test]
fn linspace_is_bit_exact_against_numpy() {
    let fx = load(FIXTURE);
    let mut checked = 0;
    for case in &fx.cases {
        if !case.name.starts_with("linspace_") {
            continue;
        }
        let start = case.param_f64("start");
        let stop = case.param_f64("stop");
        let num = case.param_usize("num");
        let got = linspace(start, stop, num);
        let want = case.f64s("linspace");
        assert_eq!(got.len(), want.len(), "{}: length", case.name);
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert_exact(&format!("{}: linspace[{i}]", case.name), *g, *w);
        }
        checked += 1;
    }
    assert!(
        checked >= 5,
        "expected the full linspace set, got {checked}"
    );
}

#[test]
fn binning_primitives_are_bit_exact_against_numpy() {
    let fx = load(FIXTURE);
    let mut checked = 0;
    for case in &fx.cases {
        if !case.name.starts_with("digitize_") {
            continue;
        }
        let x = case.x();
        let bins = case.param_f64s("bins");
        let inner = &bins[1..bins.len() - 1];
        let d = digitize(&x, inner);
        let want = case.u64s("digitize");
        assert_eq!(d.len(), want.len());
        for (i, (g, w)) in d.iter().zip(want.iter()).enumerate() {
            assert_eq!(*g as u64, *w, "{}: digitize[{i}]", case.name);
        }
        let sl = searchsorted_left(inner, &x);
        for (i, (g, w)) in sl
            .iter()
            .zip(case.u64s("searchsorted_left").iter())
            .enumerate()
        {
            assert_eq!(*g as u64, *w, "{}: searchsorted_left[{i}]", case.name);
        }
        let counts = bincount(&d.iter().map(|&v| v as i64).collect::<Vec<_>>());
        for (i, (g, w)) in counts.iter().zip(case.u64s("bincount").iter()).enumerate() {
            assert_eq!(*g as u64, *w, "{}: bincount[{i}]", case.name);
        }
        checked += 1;
    }
    assert!(
        checked >= 4,
        "expected the full digitize set, got {checked}"
    );
}

#[test]
fn pcg64_stream_is_bit_exact_against_numpy() {
    let fx = load(FIXTURE);
    let mut checked = 0;
    for case in &fx.cases {
        if !case.name.starts_with("rng_seed") {
            continue;
        }
        let seed = case.param_u128("seed");

        let mut g = Pcg64::from_seed(seed);
        for (i, want) in case.u64s("raw").iter().enumerate() {
            assert_eq!(g.next_u64(), *want, "{}: raw[{i}]", case.name);
        }

        let mut g = Pcg64::from_seed(seed);
        for (i, want) in case.f64s("normals").iter().enumerate() {
            assert_exact(
                &format!("{}: normal[{i}]", case.name),
                g.standard_normal(),
                *want,
            );
        }

        let mut g = Pcg64::from_seed(seed);
        for (i, want) in case.u64s("ints").iter().enumerate() {
            assert_eq!(
                g.integers(1, 97) as u64,
                *want,
                "{}: integers[{i}]",
                case.name
            );
        }
        checked += 1;
    }
    assert!(checked >= 6, "expected the full seed set, got {checked}");
}

#[test]
fn pairwise_sum_preserves_negative_zero() {
    let z = [-0.0f64; 4];
    assert_eq!(
        pairwise_sum(&z).to_bits(),
        (-0.0f64).to_bits(),
        "a slice of -0.0 must sum to -0.0, as numpy does"
    );
}

#[test]
fn pairwise_sum_matches_a_hand_written_reference() {
    let x: Vec<f64> = (0..1000)
        .map(|i| ((i * 37) % 91) as f64 * 0.25 - 3.0)
        .collect();
    let mut acc = -0.0f64;
    for &v in &x {
        acc += v;
    }
    let got = pairwise_sum(&x);
    assert!(
        (got - acc).abs() < 1e-9,
        "pairwise sum must agree with a sequential sum to within rounding"
    );
}
