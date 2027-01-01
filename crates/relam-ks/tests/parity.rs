mod common;

use common::{assert_exact, assert_matches, load};
use relam_ks::Ks;
use relam_numeric::Pcg64;

const FIXTURE: &str = "tests/fixtures/ks.fx";

#[test]
fn the_initial_condition_is_bit_exact_against_numpy() {
    let fx = load(FIXTURE);
    let mut checked = 0;
    for case in &fx.cases {
        if !case.name.starts_with("ic_seed") {
            continue;
        }
        let seed = case.param_u128("seed");
        let mut rng = Pcg64::from_seed(seed);
        for (i, want) in case.f64s("ic").iter().enumerate() {
            let got = 1e-3 * rng.standard_normal();
            assert_exact(&format!("{}: ic[{i}]", case.name), got, *want);
        }
        checked += 1;
    }
    assert!(checked >= 3, "expected the full seed set, got {checked}");
}

#[test]
fn the_etdrk4_coefficients_match_numpy_within_the_measured_tolerance() {
    let fx = load(FIXTURE);
    let mut checked = 0;
    let mut worst: f64 = 0.0;
    for case in &fx.cases {
        if !case.name.starts_with("coeffs_") {
            continue;
        }
        let ks = Ks::new(
            case.param_f64("length"),
            case.param_usize("grid"),
            case.param_f64("dt"),
            case.param_u128("seed"),
            case.param_f64("nu"),
        );
        let c = ks.coefficients();
        let idx = case.param_usizes("sample_idx");
        let tables: [(&str, &[relam_ks::Complex]); 6] = [
            ("e", c.e),
            ("e2", c.e2),
            ("q", c.q),
            ("f1", c.f1),
            ("f2", c.f2),
            ("f3", c.f3),
        ];
        for (name, table) in tables {
            let want = case.f64s(&format!("{name}_re"));
            assert_eq!(want.len(), idx.len(), "{}: {name} length", case.name);
            for (j, &i) in idx.iter().enumerate() {
                assert_matches(
                    &format!("{}: {name}[{i}]", case.name),
                    table[i].re,
                    want[j],
                    case.tol(&format!("{name}_re")),
                );
                let dev = (table[i].re - want[j]).abs() / want[j].abs().max(1e-300);
                worst = worst.max(dev);
            }
        }
        checked += 1;
    }
    assert!(checked >= 1, "expected the coefficient case");
    println!("max relative ETDRK4 coefficient deviation: {worst:e}");
}

#[test]
fn the_field_matches_numpy_within_the_measured_tolerance() {
    let fx = load(FIXTURE);
    let mut checked = 0;
    let mut worst: f64 = 0.0;
    for case in &fx.cases {
        if !case.name.starts_with("field_") {
            continue;
        }
        let mut ks = Ks::new(
            case.param_f64("length"),
            case.param_usize("grid"),
            case.param_f64("dt"),
            case.param_u128("seed"),
            case.param_f64("nu"),
        );
        ks.step(case.param_usize("steps"));
        let field = ks.field();
        let want = case.f64s("field");
        assert_eq!(field.len(), want.len(), "{}: field length", case.name);
        for (i, (g, w)) in field.iter().zip(want.iter()).enumerate() {
            assert_matches(
                &format!("{}: field[{i}]", case.name),
                *g,
                *w,
                case.tol("field"),
            );
            worst = worst.max(((*g - *w).abs()) / w.abs().max(1e-300));
        }
        assert_matches(
            &format!("{}: energy", case.name),
            ks.energy(),
            case.expect("energy"),
            case.tol("energy"),
        );
        checked += 1;
    }
    assert!(checked >= 1, "expected the field case");
    println!("max relative field deviation at t=1: {worst:e}");
}

#[test]
fn the_energy_of_a_fresh_solver_is_vanishing() {
    let ks = Ks::new(8.0 * std::f64::consts::PI, 256, 0.1, 7, 1.0);
    let e = ks.energy();
    assert!(
        e < 1e-5,
        "the seeded initial condition is 1e-3 scaled, so the energy must be tiny, got {e}"
    );
}

#[test]
fn the_mean_mode_is_pinned_to_zero() {
    let mut ks = Ks::new(8.0 * std::f64::consts::PI, 256, 0.1, 7, 1.0);
    ks.step(50);
    let u = ks.field();
    let mean = u.iter().sum::<f64>() / u.len() as f64;
    assert!(
        mean.abs() < 1e-12,
        "the zero mode is pinned to zero every step, got mean {mean}"
    );
}

#[test]
fn the_two_thirds_rule_zeroes_the_high_modes() {
    let ks = Ks::new(8.0 * std::f64::consts::PI, 256, 0.1, 7, 1.0);
    let keep = ks.keep_mask();
    assert_eq!(keep.len(), 256);
    // Positions 0..127 carry modes 0..127 and positions 128..255 carry modes
    // -128..-1, so the retained band is |mode| <= 256/3 = 85.33.
    assert!(keep[0], "the zero mode must be kept");
    assert!(keep[10], "mode 10 is well inside the retained band");
    assert!(!keep[100], "mode 100 is above N/3 and must be discarded");
    assert!(!keep[130], "mode -126 is above N/3 and must be discarded");
}
