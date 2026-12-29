const CHACHA_CONSTANTS: [u32; 4] = [0x6170_7865, 0x3320_646e, 0x7962_2d32, 0x6b20_6574];

#[derive(Debug, Clone)]
pub struct ChaCha20Rng {
    state: [u32; 16],
    buffer: [u32; 16],
    idx: usize,
    spare_normal: Option<f32>,
}

#[inline]
fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn quarter_round(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    state[a] = state[a].wrapping_add(state[b]);
    state[d] ^= state[a];
    state[d] = state[d].rotate_left(16);

    state[c] = state[c].wrapping_add(state[d]);
    state[b] ^= state[c];
    state[b] = state[b].rotate_left(12);

    state[a] = state[a].wrapping_add(state[b]);
    state[d] ^= state[a];
    state[d] = state[d].rotate_left(8);

    state[c] = state[c].wrapping_add(state[d]);
    state[b] ^= state[c];
    state[b] = state[b].rotate_left(7);
}

fn chacha20_block(initial: &[u32; 16]) -> [u32; 16] {
    let mut working = *initial;
    for _ in 0..10 {
        quarter_round(&mut working, 0, 4, 8, 12);
        quarter_round(&mut working, 1, 5, 9, 13);
        quarter_round(&mut working, 2, 6, 10, 14);
        quarter_round(&mut working, 3, 7, 11, 15);

        quarter_round(&mut working, 0, 5, 10, 15);
        quarter_round(&mut working, 1, 6, 11, 12);
        quarter_round(&mut working, 2, 7, 8, 13);
        quarter_round(&mut working, 3, 4, 9, 14);
    }
    for i in 0..16 {
        working[i] = working[i].wrapping_add(initial[i]);
    }
    working
}

impl ChaCha20Rng {
    pub fn new(seed: u64) -> Self {
        let mut sm = seed;
        let mut state = [0u32; 16];
        state[0..4].copy_from_slice(&CHACHA_CONSTANTS);
        for pair in 0..4 {
            let word = splitmix64(&mut sm);
            state[4 + pair * 2] = word as u32;
            state[4 + pair * 2 + 1] = (word >> 32) as u32;
        }
        Self {
            state,
            buffer: [0u32; 16],
            idx: 16,
            spare_normal: None,
        }
    }

    fn refill(&mut self) {
        self.buffer = chacha20_block(&self.state);
        self.idx = 0;

        let (next_ctr, o_ctr) = self.state[12].overflowing_add(1);
        self.state[12] = next_ctr;
        if o_ctr {
            let (n0, o0) = self.state[13].overflowing_add(1);
            self.state[13] = n0;
            if o0 {
                let (n1, o1) = self.state[14].overflowing_add(1);
                self.state[14] = n1;
                if o1 {
                    self.state[15] = self.state[15].wrapping_add(1);
                }
            }
        }
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.idx >= 16 {
            self.refill();
        }
        let val = self.buffer[self.idx];
        self.idx += 1;
        val
    }

    pub fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / ((1u32 << 24) as f32))
    }

    pub fn next_normal_f32(&mut self) -> f32 {
        if let Some(spare) = self.spare_normal.take() {
            return spare;
        }
        let scale = 1.0 / ((1u32 << 24) as f64 + 1.0);
        let u1 = ((self.next_u32() >> 8) as f64 + 1.0) * scale;
        let u2 = self.next_f32() as f64;
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        self.spare_normal = Some((r * theta.sin()) as f32);
        (r * theta.cos()) as f32
    }

    pub fn gen_range(&mut self, upper: usize) -> usize {
        assert!(upper > 0, "ChaCha20Rng::gen_range requires upper > 0");
        if upper <= u32::MAX as usize {
            let bound = upper as u32;
            let threshold = bound.wrapping_neg() % bound;
            loop {
                let x = self.next_u32();
                if x >= threshold {
                    return (x % bound) as usize;
                }
            }
        } else {
            let bound = upper as u64;
            let threshold = bound.wrapping_neg() % bound;
            loop {
                let x = ((self.next_u32() as u64) << 32) | (self.next_u32() as u64);
                if x >= threshold {
                    return (x % bound) as usize;
                }
            }
        }
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chacha20_determinism_and_normal_moments() {
        let mut a = ChaCha20Rng::new(20261215);
        let mut b = ChaCha20Rng::new(20261215);
        for _ in 0..128 {
            assert_eq!(a.next_u32(), b.next_u32());
        }
        let mut c = ChaCha20Rng::new(20261216);
        assert_ne!(ChaCha20Rng::new(20261215).next_u32(), c.next_u32());

        for _ in 0..128 {
            let v = a.next_f32();
            assert!((0.0..1.0).contains(&v), "next_f32 out of [0,1): {v}");
            assert_eq!(v, b.next_f32());
        }

        let n = 10_000usize;
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        for _ in 0..n {
            let x = a.next_normal_f32();
            assert!(x.is_finite());
            assert_eq!(x, b.next_normal_f32());
            let xd = x as f64;
            sum += xd;
            sum_sq += xd * xd;
        }
        let mean = sum / n as f64;
        let var = sum_sq / n as f64 - mean * mean;
        let std = var.sqrt();
        assert!(mean.abs() < 0.05, "mean too far from 0: {mean}");
        assert!((std - 1.0).abs() < 0.05, "std too far from 1: {std}");

        let mut items: Vec<usize> = (0..16).collect();
        let mut items_b = items.clone();
        a.shuffle(&mut items);
        b.shuffle(&mut items_b);
        assert_eq!(items, items_b);
        let mut sorted = items.clone();
        sorted.sort();
        assert_eq!(sorted, (0..16).collect::<Vec<_>>());
    }

    #[test]
    fn test_chacha20_rfc8439_quarter_round() {
        // RFC 8439 Section 2.1.1 test vector
        let mut st = [0u32; 16];
        st[0] = 0x1111_1111;
        st[1] = 0x0102_0304;
        st[2] = 0x9b8d_6f43;
        st[3] = 0x0123_4567;
        quarter_round(&mut st, 0, 1, 2, 3);
        assert_eq!(st[0], 0xea2a_92f4);
        assert_eq!(st[1], 0xcb1c_f8ce);
        assert_eq!(st[2], 0x4581_472e);
        assert_eq!(st[3], 0x5881_c4bb);
    }

    #[test]
    fn test_chacha20_gen_range_and_shuffle_edge_cases() {
        let mut rng = ChaCha20Rng::new(42);
        assert_eq!(rng.gen_range(1), 0);
        for _ in 0..1000 {
            let v = rng.gen_range(7);
            assert!(v < 7);
        }
        let mut empty: [u32; 0] = [];
        rng.shuffle(&mut empty);
        let mut single = [99u32];
        rng.shuffle(&mut single);
        assert_eq!(single, [99]);
    }
}
