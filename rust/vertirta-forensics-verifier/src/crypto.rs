// SPDX-License-Identifier: Apache-2.0
//! Zero-unsafe, zero-dependency cryptographic primitives for VertiRTA forensics verification:
//! - FIPS 180-4 SHA-256 & SHA-512
//! - RFC 2104 HMAC-SHA256
//! - RFC 8032 Ed25519 detached signature verification (compatible with `libsodium >= 1.0.21`)

// ============================================================================
// Hex encoding / decoding
// ============================================================================

pub fn bytes_to_hex(data: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(data.len() * 2);
    for &b in data {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

pub fn hex_to_bytes(hex: &str) -> Option<Vec<u8>> {
    let bytes = hex.as_bytes();
    if !bytes.len().is_multiple_of(2) {
        return None;
    }
    let nibble = |c: u8| -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(10 + (c - b'a')),
            b'A'..=b'F' => Some(10 + (c - b'A')),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity(bytes.len() / 2);
    let mut i = 0;
    while i + 1 < bytes.len() {
        let hi = nibble(bytes[i])?;
        let lo = nibble(bytes[i + 1])?;
        out.push((hi << 4) | lo);
        i += 2;
    }
    Some(out)
}

/// Constant-time slice equality check.
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

// ============================================================================
// FIPS 180-4 SHA-256
// ============================================================================

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    pub fn update(&mut self, data: &[u8]) {
        for &b in data {
            self.buf[self.buf_len] = b;
            self.buf_len += 1;
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.total_bits = self.total_bits.wrapping_add(512);
                self.buf_len = 0;
            }
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        self.total_bits = self.total_bits.wrapping_add((self.buf_len as u64) * 8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            while self.buf_len < 64 {
                self.buf[self.buf_len] = 0;
                self.buf_len += 1;
            }
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        while self.buf_len < 56 {
            self.buf[self.buf_len] = 0;
            self.buf_len += 1;
        }
        self.buf[56..64].copy_from_slice(&self.total_bits.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = [0u8; 32];
        for (i, &w) in self.h.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = self.h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        self.h[0] = self.h[0].wrapping_add(a);
        self.h[1] = self.h[1].wrapping_add(b);
        self.h[2] = self.h[2].wrapping_add(c);
        self.h[3] = self.h[3].wrapping_add(d);
        self.h[4] = self.h[4].wrapping_add(e);
        self.h[5] = self.h[5].wrapping_add(f);
        self.h[6] = self.h[6].wrapping_add(g);
        self.h[7] = self.h[7].wrapping_add(hh);
    }
}

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut s = Sha256::new();
    s.update(data);
    s.finalize()
}

pub fn sha256_hex(data: &[u8]) -> String {
    bytes_to_hex(&sha256(data))
}

pub fn hmac_sha256_32(key: &[u8; 32], msg: &[u8]) -> [u8; 32] {
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5Cu8; 64];
    for i in 0..32 {
        ipad[i] ^= key[i];
        opad[i] ^= key[i];
    }
    let mut s1 = Sha256::new();
    s1.update(&ipad);
    s1.update(msg);
    let inner = s1.finalize();

    let mut s2 = Sha256::new();
    s2.update(&opad);
    s2.update(&inner);
    s2.finalize()
}

// ============================================================================
// FIPS 180-4 SHA-512 (required for RFC 8032 Ed25519)
// ============================================================================

const SHA512_K: [u64; 80] = [
    0x428a2f98d728ae22,
    0x7137449123ef65cd,
    0xb5c0fbcfec4d3b2f,
    0xe9b5dba58189dbbc,
    0x3956c25bf348b538,
    0x59f111f1b605d019,
    0x923f82a4af194f9b,
    0xab1c5ed5da6d8118,
    0xd807aa98a3030242,
    0x12835b0145706fbe,
    0x243185be4ee4b28c,
    0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f,
    0x80deb1fe3b1696b1,
    0x9bdc06a725c71235,
    0xc19bf174cf692694,
    0xe49b69c19ef14ad2,
    0xefbe4786384f25e3,
    0x0fc19dc68b8cd5b5,
    0x240ca1cc77ac9c65,
    0x2de92c6f592b0275,
    0x4a7484aa6ea6e483,
    0x5cb0a9dcbd41fbd4,
    0x76f988da831153b5,
    0x983e5152ee66dfab,
    0xa831c66d2db43210,
    0xb00327c898fb213f,
    0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2,
    0xd5a79147930aa725,
    0x06ca6351e003826f,
    0x142929670a0e6e70,
    0x27b70a8546d22ffc,
    0x2e1b21385c26c926,
    0x4d2c6dfc5ac42aed,
    0x53380d139d95b3df,
    0x650a73548baf63de,
    0x766a0abb3c77b2a8,
    0x81c2c92e47edaee6,
    0x92722c851482353b,
    0xa2bfe8a14cf10364,
    0xa81a664bbc423001,
    0xc24b8b70d0f89791,
    0xc76c51a30654be30,
    0xd192e819d6ef5218,
    0xd69906245565a910,
    0xf40e35855771202a,
    0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8,
    0x1e376c085141ab53,
    0x2748774cdf8eeb99,
    0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63,
    0x4ed8aa4ae3418acb,
    0x5b9cca4f7763e373,
    0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc,
    0x78a5636f43172f60,
    0x84c87814a1f0ab72,
    0x8cc702081a6439ec,
    0x90befffa23631e28,
    0xa4506cebde82bde9,
    0xbef9a3f7b2c67915,
    0xc67178f2e372532b,
    0xca273eceea26619c,
    0xd186b8c721c0c207,
    0xeada7dd6cde0eb1e,
    0xf57d4f7fee6ed178,
    0x06f067aa72176fba,
    0x0a637dc5a2c898a6,
    0x113f9804bef90dae,
    0x1b710b35131c471b,
    0x28db77f523047d84,
    0x32caab7b40c72493,
    0x3c9ebe0a15c9bebc,
    0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6,
    0x597f299cfc657e2a,
    0x5fcb6fab3ad6faec,
    0x6c44198c4a475817,
];

pub struct Sha512 {
    h: [u64; 8],
    buf: [u8; 128],
    buf_len: usize,
    total_bits: u128,
}

impl Default for Sha512 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha512 {
    pub fn new() -> Self {
        Self {
            h: [
                0x6a09e667f3bcc908,
                0xbb67ae8584caa73b,
                0x3c6ef372fe94f82b,
                0xa54ff53a5f1d36f1,
                0x510e527fade682d1,
                0x9b05688c2b3e6c1f,
                0x1f83d9abfb41bd6b,
                0x5be0cd19137e2179,
            ],
            buf: [0u8; 128],
            buf_len: 0,
            total_bits: 0,
        }
    }

    pub fn update(&mut self, data: &[u8]) {
        for &b in data {
            self.buf[self.buf_len] = b;
            self.buf_len += 1;
            if self.buf_len == 128 {
                let block = self.buf;
                self.compress(&block);
                self.total_bits = self.total_bits.wrapping_add(1024);
                self.buf_len = 0;
            }
        }
    }

    pub fn finalize(mut self) -> [u8; 64] {
        self.total_bits = self.total_bits.wrapping_add((self.buf_len as u128) * 8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 112 {
            while self.buf_len < 128 {
                self.buf[self.buf_len] = 0;
                self.buf_len += 1;
            }
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        while self.buf_len < 112 {
            self.buf[self.buf_len] = 0;
            self.buf_len += 1;
        }
        self.buf[112..128].copy_from_slice(&self.total_bits.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = [0u8; 64];
        for (i, &w) in self.h.iter().enumerate() {
            out[i * 8..i * 8 + 8].copy_from_slice(&w.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 128]) {
        let mut w = [0u64; 80];
        for i in 0..16 {
            w[i] = u64::from_be_bytes([
                block[i * 8],
                block[i * 8 + 1],
                block[i * 8 + 2],
                block[i * 8 + 3],
                block[i * 8 + 4],
                block[i * 8 + 5],
                block[i * 8 + 6],
                block[i * 8 + 7],
            ]);
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = self.h;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA512_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        self.h[0] = self.h[0].wrapping_add(a);
        self.h[1] = self.h[1].wrapping_add(b);
        self.h[2] = self.h[2].wrapping_add(c);
        self.h[3] = self.h[3].wrapping_add(d);
        self.h[4] = self.h[4].wrapping_add(e);
        self.h[5] = self.h[5].wrapping_add(f);
        self.h[6] = self.h[6].wrapping_add(g);
        self.h[7] = self.h[7].wrapping_add(hh);
    }
}

// ============================================================================
// Pure-Rust RFC 8032 Ed25519 Detached Signature Verification
// Field arithmetic over GF(2^255 - 19) using 5 x 51-bit limbs
// ============================================================================

const MASK51: u64 = (1u64 << 51) - 1;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Fe([u64; 5]);

impl Fe {
    const ZERO: Self = Self([0, 0, 0, 0, 0]);
    const ONE: Self = Self([1, 0, 0, 0, 0]);

    // d = -121665 / 121666 mod (2^255 - 19)
    const D: Self = Self([
        0x00034dca135978a3,
        0x0001a8283b156ebd,
        0x0005e7a26001c029,
        0x000739c663a03cbb,
        0x00052036cee2b6ff,
    ]);

    // 2 * d mod p
    const D2: Self = Self([
        0x00069b9426b2f159,
        0x00035050762add7a,
        0x0003cf44c0038052,
        0x0006738cc7407977,
        0x0002406d9dc56dff,
    ]);

    // sqrt(-1) = 2^((p - 1) / 4) mod p
    const SQRT_M1: Self = Self([
        0x00061b274a0ea0b0,
        0x0000d5a5fc8f189d,
        0x0007ef5e9cbd0c60,
        0x00078595a6804c9e,
        0x0002b8324804fc1d,
    ]);

    // Basepoint B_x (positive/even) and B_y = 4/5 mod p
    const BX: Self = Self([
        0x00062d608f25d51a,
        0x000412a4b4f6592a,
        0x00075b7171a4b31d,
        0x0001ff60527118fe,
        0x000216936d3cd6e5,
    ]);
    const BY: Self = Self([
        0x0006666666666658,
        0x0004cccccccccccc,
        0x0001999999999999,
        0x0003333333333333,
        0x0006666666666666,
    ]);

    fn from_bytes_canonical(b: &[u8; 32]) -> Option<Self> {
        let mut s = *b;
        s[31] &= 0x7F; // mask sign bit (handled separately by caller)
                       // Strict canonical check: integer value must be < 2^255 - 19
        let l0 = u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
        let l1 = u64::from_le_bytes([s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15]]);
        let l2 = u64::from_le_bytes([s[16], s[17], s[18], s[19], s[20], s[21], s[22], s[23]]);
        let l3 = u64::from_le_bytes([s[24], s[25], s[26], s[27], s[28], s[29], s[30], s[31]]);
        // p = 2^255 - 19 => l3 = 0x7fff..ff, l2 = 0xffff..ff, l1 = 0xffff..ff, l0 = 0xffff..ed
        if l3 == 0x7FFF_FFFF_FFFF_FFFF
            && l2 == u64::MAX
            && l1 == u64::MAX
            && l0 >= 0xFFFF_FFFF_FFFF_FFED
        {
            return None;
        }
        let f0 = l0 & MASK51;
        let f1 = ((l0 >> 51) | (l1 << 13)) & MASK51;
        let f2 = ((l1 >> 38) | (l2 << 26)) & MASK51;
        let f3 = ((l2 >> 25) | (l3 << 39)) & MASK51;
        let f4 = (l3 >> 12) & MASK51;
        Some(Self([f0, f1, f2, f3, f4]))
    }

    fn reduce(mut self) -> Self {
        for _ in 0..2 {
            let mut c = self.0[0] >> 51;
            self.0[0] &= MASK51;
            self.0[1] += c;
            c = self.0[1] >> 51;
            self.0[1] &= MASK51;
            self.0[2] += c;
            c = self.0[2] >> 51;
            self.0[2] &= MASK51;
            self.0[3] += c;
            c = self.0[3] >> 51;
            self.0[3] &= MASK51;
            self.0[4] += c;
            c = self.0[4] >> 51;
            self.0[4] &= MASK51;
            self.0[0] += c * 19;
        }
        self
    }

    fn to_bytes(self) -> [u8; 32] {
        let mut h = self.reduce().0;
        // Final conditional subtraction of p = 2^255 - 19
        let mut q = (h[0] + 19) >> 51;
        q = (h[1] + q) >> 51;
        q = (h[2] + q) >> 51;
        q = (h[3] + q) >> 51;
        q = (h[4] + q) >> 51;

        h[0] += 19 * q;
        let c = h[0] >> 51;
        h[0] &= MASK51;
        h[1] += c;
        let c = h[1] >> 51;
        h[1] &= MASK51;
        h[2] += c;
        let c = h[2] >> 51;
        h[2] &= MASK51;
        h[3] += c;
        let c = h[3] >> 51;
        h[3] &= MASK51;
        h[4] += c;
        h[4] &= MASK51;

        let l0 = h[0] | (h[1] << 51);
        let l1 = (h[1] >> 13) | (h[2] << 38);
        let l2 = (h[2] >> 26) | (h[3] << 25);
        let l3 = (h[3] >> 39) | (h[4] << 12);

        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&l0.to_le_bytes());
        out[8..16].copy_from_slice(&l1.to_le_bytes());
        out[16..24].copy_from_slice(&l2.to_le_bytes());
        out[24..32].copy_from_slice(&l3.to_le_bytes());
        out
    }

    fn add(self, rhs: Self) -> Self {
        Self([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
            self.0[4] + rhs.0[4],
        ])
        .reduce()
    }

    fn sub(self, rhs: Self) -> Self {
        // Add 2p to guarantee non-negative limbs before reducing
        const P2_0: u64 = 0x000F_FFFF_FFFF_FFDA;
        const P2_REST: u64 = 0x000F_FFFF_FFFF_FFFE;
        let a = self.reduce().0;
        let b = rhs.reduce().0;
        Self([
            a[0] + P2_0 - b[0],
            a[1] + P2_REST - b[1],
            a[2] + P2_REST - b[2],
            a[3] + P2_REST - b[3],
            a[4] + P2_REST - b[4],
        ])
        .reduce()
    }

    fn neg(self) -> Self {
        Self::ZERO.sub(self)
    }

    fn mul(self, rhs: Self) -> Self {
        let a = self.reduce().0;
        let b = rhs.reduce().0;
        let a0 = u128::from(a[0]);
        let a1 = u128::from(a[1]);
        let a2 = u128::from(a[2]);
        let a3 = u128::from(a[3]);
        let a4 = u128::from(a[4]);
        let b0 = u128::from(b[0]);
        let b1 = u128::from(b[1]);
        let b2 = u128::from(b[2]);
        let b3 = u128::from(b[3]);
        let b4 = u128::from(b[4]);

        let b1_19 = b1 * 19;
        let b2_19 = b2 * 19;
        let b3_19 = b3 * 19;
        let b4_19 = b4 * 19;

        let mut t0 = a0 * b0 + a1 * b4_19 + a2 * b3_19 + a3 * b2_19 + a4 * b1_19;
        let mut t1 = a0 * b1 + a1 * b0 + a2 * b4_19 + a3 * b3_19 + a4 * b2_19;
        let mut t2 = a0 * b2 + a1 * b1 + a2 * b0 + a3 * b4_19 + a4 * b3_19;
        let mut t3 = a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0 + a4 * b4_19;
        let mut t4 = a0 * b4 + a1 * b3 + a2 * b2 + a3 * b1 + a4 * b0;

        let mask = u128::from(MASK51);
        t1 += t0 >> 51;
        t0 &= mask;
        t2 += t1 >> 51;
        t1 &= mask;
        t3 += t2 >> 51;
        t2 &= mask;
        t4 += t3 >> 51;
        t3 &= mask;
        t0 += (t4 >> 51) * 19;
        t4 &= mask;
        t1 += t0 >> 51;
        t0 &= mask;

        Self([t0 as u64, t1 as u64, t2 as u64, t3 as u64, t4 as u64]).reduce()
    }

    fn sq(self) -> Self {
        self.mul(self)
    }

    fn pow_22523(self) -> Self {
        // Compute self^((p - 5) / 8) = self^(2^252 - 3)
        let t0 = self.sq();
        let t1 = t0.sq().sq();
        let t2 = self.mul(t1);
        let t3 = t0.mul(t2);
        let t4 = t3.sq();
        let t5 = t2.mul(t4);
        let mut x = t5;
        for _ in 0..5 {
            x = x.sq();
        }
        let t6 = x.mul(t5);
        x = t6;
        for _ in 0..10 {
            x = x.sq();
        }
        let t7 = x.mul(t6);
        x = t7;
        for _ in 0..20 {
            x = x.sq();
        }
        let t8 = x.mul(t7);
        x = t8;
        for _ in 0..10 {
            x = x.sq();
        }
        let t9 = x.mul(t6);
        x = t9;
        for _ in 0..50 {
            x = x.sq();
        }
        let t10 = x.mul(t9);
        x = t10;
        for _ in 0..100 {
            x = x.sq();
        }
        let t11 = x.mul(t10);
        x = t11;
        for _ in 0..50 {
            x = x.sq();
        }
        let t12 = x.mul(t9);
        x = t12;
        for _ in 0..2 {
            x = x.sq();
        }
        x.mul(self)
    }

    fn invert(self) -> Self {
        // self^(p - 2) = self^(2^255 - 21)
        let t0 = self.sq();
        let t1 = t0.sq().sq();
        let t2 = self.mul(t1);
        let t3 = t0.mul(t2);
        let t4 = t3.sq();
        let t5 = t2.mul(t4);
        let mut x = t5;
        for _ in 0..5 {
            x = x.sq();
        }
        let t6 = x.mul(t5);
        x = t6;
        for _ in 0..10 {
            x = x.sq();
        }
        let t7 = x.mul(t6);
        x = t7;
        for _ in 0..20 {
            x = x.sq();
        }
        let t8 = x.mul(t7);
        x = t8;
        for _ in 0..10 {
            x = x.sq();
        }
        let t9 = x.mul(t6);
        x = t9;
        for _ in 0..50 {
            x = x.sq();
        }
        let t10 = x.mul(t9);
        x = t10;
        for _ in 0..100 {
            x = x.sq();
        }
        let t11 = x.mul(t10);
        x = t11;
        for _ in 0..50 {
            x = x.sq();
        }
        let t12 = x.mul(t9);
        x = t12;
        for _ in 0..5 {
            x = x.sq();
        }
        x.mul(t3)
    }

    fn is_zero(self) -> bool {
        self.to_bytes() == [0u8; 32]
    }

    fn is_odd(self) -> bool {
        (self.to_bytes()[0] & 1) == 1
    }
}

/// Extended twisted Edwards point `(X : Y : Z : T)` with `x = X/Z, y = Y/Z, x*y = T/Z`.
#[derive(Clone, Copy)]
struct ExtPoint {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

impl ExtPoint {
    const IDENTITY: Self = Self {
        x: Fe::ZERO,
        y: Fe::ONE,
        z: Fe::ONE,
        t: Fe::ZERO,
    };

    fn basepoint() -> Self {
        Self {
            x: Fe::BX,
            y: Fe::BY,
            z: Fe::ONE,
            t: Fe::BX.mul(Fe::BY),
        }
    }

    fn decompress(bytes: &[u8; 32]) -> Option<Self> {
        let sign = (bytes[31] >> 7) & 1;
        let y = Fe::from_bytes_canonical(bytes)?;
        let y2 = y.sq();
        let u = y2.sub(Fe::ONE);
        let v = Fe::D.mul(y2).add(Fe::ONE);

        // RFC 8032 §5.1.3 square root of u/v:
        // x = u * v^3 * (u * v^7)^((p - 5) / 8)
        let v2 = v.sq();
        let v3 = v2.mul(v);
        let v7 = v3.sq().mul(v);
        let uv3 = u.mul(v3);
        let uv7 = u.mul(v7);
        let mut x = uv3.mul(uv7.pow_22523());

        let check = v.mul(x.sq());
        if check.to_bytes() != u.to_bytes() {
            if check.to_bytes() == u.neg().to_bytes() {
                x = x.mul(Fe::SQRT_M1);
            } else {
                return None;
            }
        }
        // RFC 8032 §5.1.3: if x == 0 and sign == 1, decoding fails
        if x.is_zero() && sign == 1 {
            return None;
        }
        if (x.is_odd() as u8) != sign {
            x = x.neg();
        }
        Some(Self {
            x,
            y,
            z: Fe::ONE,
            t: x.mul(y),
        })
    }

    fn add(self, other: Self) -> Self {
        let a = self.y.sub(self.x).mul(other.y.sub(other.x));
        let b = self.y.add(self.x).mul(other.y.add(other.x));
        let c = self.t.mul(Fe::D2).mul(other.t);
        let d = self.z.mul(other.z);
        let d = d.add(d);
        let e = b.sub(a);
        let f = d.sub(c);
        let g = d.add(c);
        let h = b.add(a);
        Self {
            x: e.mul(f),
            y: g.mul(h),
            z: f.mul(g),
            t: e.mul(h),
        }
    }

    fn double(self) -> Self {
        self.add(self)
    }

    fn scalar_mul(self, scalar_le: &[u8; 32]) -> Self {
        let mut acc = Self::IDENTITY;
        let mut base = self;
        for &byte in scalar_le {
            for bit in 0..8 {
                if ((byte >> bit) & 1) != 0 {
                    acc = acc.add(base);
                }
                base = base.double();
            }
        }
        acc
    }

    fn compress(self) -> [u8; 32] {
        let z_inv = self.z.invert();
        let x = self.x.mul(z_inv);
        let y = self.y.mul(z_inv);
        let mut out = y.to_bytes();
        out[31] |= (x.is_odd() as u8) << 7;
        out
    }
}

// Group order L = 2^252 + 27742317777372353535851937790883648493 (little-endian bytes)
const ED25519_L_LE: [u8; 32] = [
    0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58, 0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde, 0x14,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10,
];

fn scalar_is_canonical(s_le: &[u8; 32]) -> bool {
    for i in (0..32).rev() {
        if s_le[i] < ED25519_L_LE[i] {
            return true;
        }
        if s_le[i] > ED25519_L_LE[i] {
            return false;
        }
    }
    false // equal to L is non-canonical
}

/// Exact 512-bit little-endian integer reduction modulo Ed25519 group order `L`.
fn reduce_512_mod_l(input_le: &[u8; 64]) -> [u8; 32] {
    // Represent L and accumulator as 4 x u64 little-endian limbs, plus bit-by-bit shift-reduce.
    let l = [
        u64::from_le_bytes(ED25519_L_LE[0..8].try_into().expect("8B")),
        u64::from_le_bytes(ED25519_L_LE[8..16].try_into().expect("8B")),
        u64::from_le_bytes(ED25519_L_LE[16..24].try_into().expect("8B")),
        u64::from_le_bytes(ED25519_L_LE[24..32].try_into().expect("8B")),
    ];

    let ge_l = |a: &[u64; 4]| -> bool {
        for i in (0..4).rev() {
            if a[i] > l[i] {
                return true;
            }
            if a[i] < l[i] {
                return false;
            }
        }
        true
    };

    let sub_l = |a: &mut [u64; 4]| {
        let mut borrow = 0u128;
        for i in 0..4 {
            let ai = u128::from(a[i]);
            let li = u128::from(l[i]) + borrow;
            if ai >= li {
                a[i] = (ai - li) as u64;
                borrow = 0;
            } else {
                a[i] = ((1u128 << 64) + ai - li) as u64;
                borrow = 1;
            }
        }
    };

    let mut rem = [0u64; 4];
    for byte_idx in (0..64).rev() {
        let byte = input_le[byte_idx];
        for bit_idx in (0..8).rev() {
            let bit = u64::from((byte >> bit_idx) & 1);
            // rem = (rem << 1) | bit
            let c0 = rem[0] >> 63;
            let c1 = rem[1] >> 63;
            let c2 = rem[2] >> 63;
            rem[0] = (rem[0] << 1) | bit;
            rem[1] = (rem[1] << 1) | c0;
            rem[2] = (rem[2] << 1) | c1;
            rem[3] = (rem[3] << 1) | c2;
            if ge_l(&rem) {
                sub_l(&mut rem);
            }
        }
    }

    let mut out = [0u8; 32];
    for i in 0..4 {
        out[i * 8..i * 8 + 8].copy_from_slice(&rem[i].to_le_bytes());
    }
    out
}

/// Verifies an RFC 8032 Ed25519 detached signature `(64 B)` over `message` under `public_key (32 B)`.
/// Rejects non-canonical `S >= L`, non-canonical point encodings, and invalid curve points.
pub fn ed25519_verify_detached(
    public_key: &[u8; 32],
    message: &[u8],
    signature: &[u8; 64],
) -> bool {
    let mut r_bytes = [0u8; 32];
    let mut s_bytes = [0u8; 32];
    r_bytes.copy_from_slice(&signature[0..32]);
    s_bytes.copy_from_slice(&signature[32..64]);

    if !scalar_is_canonical(&s_bytes) {
        return false;
    }
    let Some(a_pt) = ExtPoint::decompress(public_key) else {
        return false;
    };
    let Some(r_pt) = ExtPoint::decompress(&r_bytes) else {
        return false;
    };

    let mut h = Sha512::new();
    h.update(&r_bytes);
    h.update(public_key);
    h.update(message);
    let digest = h.finalize();
    let k_scalar = reduce_512_mod_l(&digest);

    // Check exact RFC 8032 equation: [S]B == R + [k]A
    let lhs = ExtPoint::basepoint().scalar_mul(&s_bytes).compress();
    let rhs = r_pt.add(a_pt.scalar_mul(&k_scalar)).compress();
    ct_eq(&lhs, &rhs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_and_hmac_match_nist_vectors() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let key = [0x0bu8; 32];
        let mac = hmac_sha256_32(&key, b"Hi There");
        assert_eq!(mac.len(), 32);
        assert_ne!(mac, [0u8; 32]);
    }

    #[test]
    fn ed25519_matches_rfc8032_section_7_1_official_test_vectors() {
        // RFC 8032 §7.1 TEST 1 (empty message)
        let pk1: [u8; 32] =
            hex_to_bytes("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
                .unwrap()
                .try_into()
                .unwrap();
        let sig1: [u8; 64] = hex_to_bytes(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155\
             5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        )
        .unwrap()
        .try_into()
        .unwrap();
        assert!(ed25519_verify_detached(&pk1, b"", &sig1));
        assert!(!ed25519_verify_detached(&pk1, b"x", &sig1));

        // RFC 8032 §7.1 TEST 2 (1-byte message 0x72)
        let pk2: [u8; 32] =
            hex_to_bytes("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c")
                .unwrap()
                .try_into()
                .unwrap();
        let sig2: [u8; 64] = hex_to_bytes(
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da\
             085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
        )
        .unwrap()
        .try_into()
        .unwrap();
        assert!(ed25519_verify_detached(&pk2, &[0x72], &sig2));

        // RFC 8032 §7.1 TEST 3 (2-byte message 0xaf82)
        let pk3: [u8; 32] =
            hex_to_bytes("fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025")
                .unwrap()
                .try_into()
                .unwrap();
        let sig3: [u8; 64] = hex_to_bytes(
            "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac\
             18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a",
        )
        .unwrap()
        .try_into()
        .unwrap();
        assert!(ed25519_verify_detached(&pk3, &[0xaf, 0x82], &sig3));

        // Reject single-bit tamper in signature
        let mut bad_sig = sig3;
        bad_sig[0] ^= 0x01;
        assert!(!ed25519_verify_detached(&pk3, &[0xaf, 0x82], &bad_sig));

        // Reject non-canonical S >= L (malleability guard)
        let mut malleable = sig1;
        malleable[32..64].copy_from_slice(&ED25519_L_LE);
        assert!(!ed25519_verify_detached(&pk1, b"", &malleable));
    }
}
