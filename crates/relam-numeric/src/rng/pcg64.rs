//! `SeedSequence` and PCG64 XSL-RR 128/64, transcribed from NumPy 1.26.4.

/// `INIT_A` from NumPy's `bit_generator.pyx`.
const INIT_A: u32 = 0x43b0_d7e5;
/// `MULT_A` from NumPy's `bit_generator.pyx`.
const MULT_A: u32 = 0x931e_8875;
/// `INIT_B` from NumPy's `bit_generator.pyx`.
const INIT_B: u32 = 0x8b51_f9dd;
/// `MULT_B` from NumPy's `bit_generator.pyx`.
const MULT_B: u32 = 0x58f3_8ded;
/// `MIX_MULT_L` from NumPy's `bit_generator.pyx`.
const MIX_MULT_L: u32 = 0xca01_f9dd;
/// `MIX_MULT_R` from NumPy's `bit_generator.pyx`.
const MIX_MULT_R: u32 = 0x4973_f715;
/// `XSHIFT` from NumPy's `bit_generator.pyx` (16 for 32-bit words).
const XSHIFT: u32 = 16;

/// NumPy's PCG64 multiplier: `PCG_DEFAULT_MULTIPLIER_128`.
const MULTIPLIER: u128 = (2_549_297_995_355_413_924u128 << 64) | 4_865_540_595_714_422_341u128;

/// The entropy pool size NumPy uses by default.
const POOL_SIZE: usize = 4;

/// NumPy's entropy mixer for a single 32-bit word.
fn hashmix(mut value: u32, hash_const: &mut u32) -> u32 {
    value ^= *hash_const;
    *hash_const = hash_const.wrapping_mul(MULT_A);
    value = value.wrapping_mul(*hash_const);
    value ^= value >> XSHIFT;
    value
}

/// NumPy's entropy mixer for two 32-bit words.
fn mix(x: u32, y: u32) -> u32 {
    let mut result = MIX_MULT_L
        .wrapping_mul(x)
        .wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    result ^= result >> XSHIFT;
    result
}

/// NumPy's entropy mixer: turns an integer seed into a 128-bit pool.
///
/// Transcribed from `SeedSequence` in NumPy's `bit_generator.pyx`. The
/// integer is first broken into 32-bit words, lowest first, exactly as
/// `_int_to_uint32_array` does — the *number* of words matters, because
/// NumPy's `mix_entropy` treats words past the pool size differently from
/// words inside it.
#[derive(Debug, Clone)]
pub struct SeedSequence {
    pool: [u32; POOL_SIZE],
}

impl SeedSequence {
    /// Build a seed sequence from an unsigned integer entropy.
    pub fn new(entropy: u128) -> Self {
        let words = int_to_uint32_array(entropy);
        let mut mixer = [0u32; POOL_SIZE];
        let mut hash_const = INIT_A;
        for (i, slot) in mixer.iter_mut().enumerate() {
            let word = if i < words.len() { words[i] } else { 0 };
            *slot = hashmix(word, &mut hash_const);
        }
        for i_src in 0..POOL_SIZE {
            // NumPy calls hashmix once per (i_src, i_dst) pair, so the hash
            // constant advances inside the inner loop. mixer[i_src] itself is
            // never written during this iteration (that is the one index
            // the inner loop skips), so its value can be copied out first
            // without changing the result.
            let src_value = mixer[i_src];
            for (i_dst, slot) in mixer.iter_mut().enumerate() {
                if i_src != i_dst {
                    *slot = mix(*slot, hashmix(src_value, &mut hash_const));
                }
            }
        }
        for &word in words.iter().skip(POOL_SIZE) {
            for slot in mixer.iter_mut() {
                *slot = mix(*slot, hashmix(word, &mut hash_const));
            }
        }
        SeedSequence { pool: mixer }
    }

    /// The 64-bit seed words NumPy hands to `PCG64`.
    ///
    /// NumPy asks for four `uint64` words, which it builds from eight
    /// `uint32` words combined little-endian.
    pub fn generate_state_u64(&self, n_words: usize) -> Vec<u64> {
        let mut hash_const = INIT_B;
        let mut words = vec![0u32; 2 * n_words];
        let mut pool_index = 0usize;
        for slot in words.iter_mut() {
            let mut data_val = self.pool[pool_index];
            pool_index = (pool_index + 1) % POOL_SIZE;
            data_val ^= hash_const;
            hash_const = hash_const.wrapping_mul(MULT_B);
            data_val = data_val.wrapping_mul(hash_const);
            data_val ^= data_val >> XSHIFT;
            *slot = data_val;
        }
        words
            .chunks_exact(2)
            .map(|c| (c[0] as u64) | ((c[1] as u64) << 32))
            .collect()
    }
}

/// NumPy's `_int_to_uint32_array`: an integer as 32-bit words, lowest first.
fn int_to_uint32_array(n: u128) -> Vec<u32> {
    let mut arr = Vec::new();
    let mut rest = n;
    while rest > 0 {
        arr.push((rest & 0xffff_ffff) as u32);
        rest >>= 32;
    }
    if arr.is_empty() {
        arr.push(0);
    }
    arr
}

/// NumPy's PCG64: O'Neill's XSL-RR 128/64 generator.
///
/// This is `numpy.random.PCG64`. The 32-bit output path caches the high
/// half of a 64-bit draw, so a `next_u32` call and a `next_u64` call
/// interleave differently — which is exactly how NumPy behaves, and which
/// `relam-transfer` depends on for its surrogate shifts.
#[derive(Debug, Clone)]
pub struct Pcg64 {
    state: u128,
    inc: u128,
    has_uint32: bool,
    uinteger: u32,
}

impl Pcg64 {
    /// Seed the generator exactly as `numpy.random.default_rng(seed)` does.
    pub fn from_seed(seed: u128) -> Self {
        let seq = SeedSequence::new(seed);
        let words = seq.generate_state_u64(4);
        let initstate = ((words[0] as u128) << 64) | words[1] as u128;
        let initseq = ((words[2] as u128) << 64) | words[3] as u128;

        let inc = (initseq << 1) | 1;
        let mut state = 0u128;
        step(&mut state, inc);
        state = state.wrapping_add(initstate);
        step(&mut state, inc);

        Pcg64 {
            state,
            inc,
            has_uint32: false,
            uinteger: 0,
        }
    }

    /// Advance the LCG once and return the XSL-RR output.
    pub fn next_u64(&mut self) -> u64 {
        step(&mut self.state, self.inc);
        output_xsl_rr_128_64(self.state)
    }

    /// Return the next 32-bit word, caching the unused half of a 64-bit draw.
    pub fn next_u32(&mut self) -> u32 {
        if self.has_uint32 {
            self.has_uint32 = false;
            return self.uinteger;
        }
        let next = self.next_u64();
        self.has_uint32 = true;
        self.uinteger = (next >> 32) as u32;
        next as u32
    }

    /// Return the next double in `[0, 1)`, as NumPy's `next_double` does.
    ///
    /// NumPy converts a 64-bit word by dropping 11 bits and scaling by
    /// `2^-53`, which gives 53 significand bits.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Return a standard normal deviate, bit-identical to NumPy's.
    pub fn standard_normal(&mut self) -> f64 {
        crate::rng::ziggurat_standard_normal(self)
    }

    /// Return an integer in `[low, high)`, as `Generator.integers` does.
    ///
    /// NumPy delegates to the 32-bit Lemire algorithm whenever the width of
    /// the interval fits in 32 bits, which is the case for every shift the
    /// Python original draws. Reproducing that delegation (rather than the
    /// 64-bit variant) is what makes the surrogate shifts match.
    pub fn integers(&mut self, low: i64, high: i64) -> i64 {
        if high <= low {
            return low;
        }
        let rng = (high - 1) - low;
        if rng == 0 {
            return low;
        }
        if rng <= 0xffff_ffff {
            if rng == 0xffff_ffff {
                return low + self.next_u32() as i64;
            }
            low + self.bounded_lemire_u32(rng as u32) as i64
        } else {
            low + self.bounded_lemire_u64(rng as u64) as i64
        }
    }

    /// Lemire's bounded 32-bit draw, as NumPy's `buffered_bounded_lemire_uint32`.
    fn bounded_lemire_u32(&mut self, rng: u32) -> u32 {
        let rng_excl = rng + 1;
        let mut m = (self.next_u32() as u64) * (rng_excl as u64);
        let mut leftover = (m & 0xffff_ffff) as u32;
        if leftover < rng_excl {
            let threshold = (0xffff_ffffu32 - rng) % rng_excl;
            while leftover < threshold {
                m = (self.next_u32() as u64) * (rng_excl as u64);
                leftover = (m & 0xffff_ffff) as u32;
            }
        }
        (m >> 32) as u32
    }

    /// Lemire's bounded 64-bit draw, as NumPy's `bounded_lemire_uint64`.
    fn bounded_lemire_u64(&mut self, rng: u64) -> u64 {
        let rng_excl = rng + 1;
        let mut m = (self.next_u64() as u128) * (rng_excl as u128);
        let mut leftover = m as u64;
        if leftover < rng_excl {
            let threshold = (u64::MAX - rng) % rng_excl;
            while leftover < threshold {
                m = (self.next_u64() as u128) * (rng_excl as u128);
                leftover = m as u64;
            }
        }
        (m >> 64) as u64
    }
}

/// One step of the PCG LCG: `state = state * MULTIPLIER + inc`.
fn step(state: &mut u128, inc: u128) {
    *state = state.wrapping_mul(MULTIPLIER).wrapping_add(inc);
}

/// The XSL-RR 128/64 output function: `rotr64(high ^ low, high >> 58)`.
fn output_xsl_rr_128_64(state: u128) -> u64 {
    let high = (state >> 64) as u64;
    let low = state as u64;
    (high ^ low).rotate_right((high >> 58) as u32)
}
