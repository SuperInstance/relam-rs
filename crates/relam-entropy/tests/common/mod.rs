//! Minimal reader for the committed parity fixtures.
//!
//! The fixture format is line oriented and deliberately trivial, so that the
//! Rust side needs no JSON or binary parser (this family ships with zero
//! runtime dependencies).
//!
//! * `#` starts a comment.
//! * `meta <key> <value>` records provenance.
//! * `case <name>` opens a case.
//! * `x` / `y` carry the input series as hex IEEE-754 bit patterns.
//! * `expect_f64 <key> <hex>` / `expect_f64s <key> <hex> ...` carry the
//!   values the Python original produced.
//! * `expect_u64 <key> <hex>` / `expect_u64s <key> <hex> ...` do the same
//!   for integers.
//! * `tol_rel <key> <hex>` sets the allowed relative deviation for a key.
//!   A tolerance of zero means "bit-exact".
//! * `param_f64 <key> <hex>`, `param_f64s <key> <hex> ...`,
//!   `param_usize <key> <n>`, `param_usizes <key> <n> ...` and
//!   `param_u128 <key> <n>` carry case parameters.

#![allow(dead_code)]

use std::collections::BTreeMap;

/// A parsed fixture file.
pub struct Fixture {
    /// Provenance metadata.
    pub meta: BTreeMap<String, String>,
    /// The cases, in file order.
    pub cases: Vec<Case>,
}

/// One fixture case.
pub struct Case {
    /// The case name.
    pub name: String,
    /// The keyword/value pairs inside the case.
    pub entries: Vec<(String, String)>,
}

/// Parse a hex word, with or without a `0x` prefix.
fn hex_u64(token: &str) -> u64 {
    u64::from_str_radix(token.trim_start_matches("0x"), 16).expect("hex uint64")
}

fn parse_f64s(s: &str) -> Vec<f64> {
    s.split_whitespace()
        .map(|t| f64::from_bits(hex_u64(t)))
        .collect()
}

fn parse_u64s(s: &str) -> Vec<u64> {
    s.split_whitespace().map(hex_u64).collect()
}

impl Case {
    fn raw(&self, keyword: &str) -> Option<&str> {
        self.entries
            .iter()
            .find(|(k, _)| k == keyword)
            .map(|(_, v)| v.as_str())
    }

    /// The payload of `<keyword> <key> ...`, with the key stripped off.
    fn keyed(&self, keyword: &str, key: &str) -> Option<String> {
        self.entries
            .iter()
            .find(|(k, v)| k == keyword && v.split_whitespace().next() == Some(key))
            .map(|(_, v)| v.split_whitespace().skip(1).collect::<Vec<_>>().join(" "))
    }

    /// The input series `x`.
    pub fn x(&self) -> Vec<f64> {
        self.raw("x").map(parse_f64s).unwrap_or_default()
    }

    /// The input series `y`.
    pub fn y(&self) -> Vec<f64> {
        self.raw("y").map(parse_f64s).unwrap_or_default()
    }

    /// A single expected float.
    pub fn expect(&self, key: &str) -> f64 {
        let v = self
            .keyed("expect_f64", key)
            .unwrap_or_else(|| panic!("case {}: missing expect_f64 {key}", self.name));
        parse_f64s(&v)
            .into_iter()
            .next()
            .unwrap_or_else(|| panic!("case {}: empty expect_f64 {key}", self.name))
    }

    /// A list of expected floats.
    pub fn f64s(&self, key: &str) -> Vec<f64> {
        self.keyed("expect_f64s", key)
            .map(|v| parse_f64s(&v))
            .unwrap_or_default()
    }

    /// A single expected integer.
    pub fn expect_u64(&self, key: &str) -> u64 {
        let v = self
            .keyed("expect_u64", key)
            .unwrap_or_else(|| panic!("case {}: missing expect_u64 {key}", self.name));
        parse_u64s(&v)
            .into_iter()
            .next()
            .unwrap_or_else(|| panic!("case {}: empty expect_u64 {key}", self.name))
    }

    /// A list of expected integers.
    pub fn u64s(&self, key: &str) -> Vec<u64> {
        self.keyed("expect_u64s", key)
            .map(|v| parse_u64s(&v))
            .unwrap_or_default()
    }

    /// The allowed relative deviation for `key`; zero means bit-exact.
    pub fn tol(&self, key: &str) -> f64 {
        self.keyed("tol_rel", key)
            .and_then(|v| {
                v.split_whitespace()
                    .next()
                    .map(|t| f64::from_bits(hex_u64(t)))
            })
            .unwrap_or(0.0)
    }

    /// A float parameter.
    pub fn param_f64(&self, key: &str) -> f64 {
        let v = self
            .keyed("param_f64", key)
            .unwrap_or_else(|| panic!("case {}: missing param_f64 {key}", self.name));
        f64::from_bits(hex_u64(v.trim()))
    }

    /// A list of float parameters.
    pub fn param_f64s(&self, key: &str) -> Vec<f64> {
        let v = self
            .keyed("param_f64s", key)
            .unwrap_or_else(|| panic!("case {}: missing param_f64s {key}", self.name));
        parse_f64s(&v)
    }

    /// An integer parameter.
    pub fn param_usize(&self, key: &str) -> usize {
        let v = self
            .keyed("param_usize", key)
            .unwrap_or_else(|| panic!("case {}: missing param_usize {key}", self.name));
        v.trim().parse().expect("usize")
    }

    /// A list of integer parameters.
    pub fn param_usizes(&self, key: &str) -> Vec<usize> {
        let v = self
            .keyed("param_usizes", key)
            .unwrap_or_else(|| panic!("case {}: missing param_usizes {key}", self.name));
        v.split_whitespace()
            .map(|t| t.parse().expect("usize"))
            .collect()
    }

    /// A wide integer parameter.
    pub fn param_u128(&self, key: &str) -> u128 {
        let v = self
            .keyed("param_u128", key)
            .unwrap_or_else(|| panic!("case {}: missing param_u128 {key}", self.name));
        v.trim().parse().expect("u128")
    }
}

/// Read and parse a fixture file.
pub fn load(path: &str) -> Fixture {
    let text =
        std::fs::read_to_string(path).unwrap_or_else(|e| panic!("cannot read fixture {path}: {e}"));
    let mut meta = BTreeMap::new();
    let mut cases: Vec<Case> = Vec::new();
    let mut current: Option<Case> = None;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.splitn(2, ' ');
        let keyword = parts.next().unwrap_or("").to_string();
        let rest = parts.next().unwrap_or("").trim().to_string();
        match keyword.as_str() {
            "meta" => {
                let mut kv = rest.splitn(2, ' ');
                let k = kv.next().unwrap_or("").to_string();
                let v = kv.next().unwrap_or("").to_string();
                meta.insert(k, v);
            }
            "case" => {
                if let Some(c) = current.take() {
                    cases.push(c);
                }
                current = Some(Case {
                    name: rest,
                    entries: Vec::new(),
                });
            }
            _ => {
                let c = current.as_mut().expect("fixture line outside of any case");
                c.entries.push((keyword, rest));
            }
        }
    }
    if let Some(c) = current.take() {
        cases.push(c);
    }
    Fixture { meta, cases }
}

/// Assert that a value matches the Python original to within `tol` relative.
pub fn assert_close(what: &str, actual: f64, expected: f64, tol: f64) {
    let allowed = tol * expected.abs().max(1.0);
    let dev = (actual - expected).abs();
    assert!(
        dev <= allowed,
        "{what}: deviation {dev:e} exceeds allowed {allowed:e} (rust {actual:e}, python {expected:e})"
    );
}

/// Assert that a value matches the Python original bit-for-bit.
pub fn assert_exact(what: &str, actual: f64, expected: f64) {
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "{what}: bit mismatch (rust {actual:e}, python {expected:e})"
    );
}

/// Assert a value against the fixture, exactly or within tolerance.
pub fn assert_matches(what: &str, actual: f64, expected: f64, tol: f64) {
    if tol == 0.0 {
        assert_exact(what, actual, expected);
    } else {
        assert_close(what, actual, expected, tol);
    }
}
