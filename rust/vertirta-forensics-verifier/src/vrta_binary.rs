// SPDX-License-Identifier: Apache-2.0
//! Zero-unsafe parser and RFC 3720 Castagnoli CRC-32C verifier for VertiRTA's frozen
//! `VRTA0001` binary schema (`128 B` `VrtaFileHeader` + `N * 256 B` `VrtaFrame100Hz`).
//! Exact byte-layout parity with `core/flight_core/include/vertirta/core/vrta_recorder.hpp`.

use crate::crypto::sha256_hex;

pub const VRTA_HEADER_BYTES: usize = 128;
pub const VRTA_FRAME_BYTES: usize = 256;
pub const VRTA_MAGIC: &[u8; 8] = b"VRTA0001";

#[derive(Debug, Clone, PartialEq)]
pub struct VrtaFileHeader {
    pub magic: [u8; 8],
    pub schema_ver: u32,
    pub reserved0: u32,
    pub datum_lat_deg: f64,
    pub datum_lon_deg: f64,
    pub datum_amsl_m: f64,
    pub egm2008_n_m: f64,
    pub lut_sha256: [u8; 32],
    pub git_sha: [u8; 40],
    pub reserved1: [u8; 4],
    pub header_crc32c: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VrtaFrame100Hz {
    pub seq: u64,
    pub t_sim_us: u64,
    pub pos_enu: [f64; 3],
    pub vel_enu: [f32; 3],
    pub q_frd_ned: [f32; 4],
    pub omega_frd: [f32; 3],
    pub a_nom_enu: [f32; 3],
    pub a_safe_enu: [f32; 3],
    pub rotor_rpm: [f32; 8],
    pub v_term_v: f32,
    pub soc_pct: f32,
    pub cbvf_min_v: f32,
    pub ltfj_margin_m: f32,
    pub ltbx_margin_m: f32,
    pub chi2_residual: f32,
    pub agl_m: f32,
    pub active_motor_mask: u8,
    pub flight_regime: u8,
    pub tmr_state: u8,
    pub cel_latched: u8,
    pub flags: u32,
    pub crc32c: u32,
}

#[derive(Debug, Clone)]
pub struct VerifiedVrtaFile {
    pub header: VrtaFileHeader,
    pub frames: Vec<VrtaFrame100Hz>,
    pub file_sha256_hex: String,
}

/// Standard RFC 3720 / iSCSI Castagnoli CRC-32C (polynomial `0x82F63B78`).
pub fn crc32c(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0x82F6_3B78u32 & mask);
        }
    }
    !crc
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

#[inline]
fn read_f32_le(buf: &[u8], off: usize) -> f32 {
    f32::from_bits(read_u32_le(buf, off))
}

#[inline]
fn read_f64_le(buf: &[u8], off: usize) -> f64 {
    f64::from_bits(read_u64_le(buf, off))
}

pub fn parse_and_verify_header(buf: &[u8]) -> Result<VrtaFileHeader, String> {
    if buf.len() < VRTA_HEADER_BYTES {
        return Err(".vrta file shorter than 128 B header".to_string());
    }
    let h = &buf[..VRTA_HEADER_BYTES];
    let mut magic = [0u8; 8];
    magic.copy_from_slice(&h[0..8]);
    if &magic != VRTA_MAGIC {
        return Err("invalid .vrta header magic (expected VRTA0001)".to_string());
    }
    let schema_ver = read_u32_le(h, 8);
    let reserved0 = read_u32_le(h, 12);
    if schema_ver != 1 || reserved0 != 0 {
        return Err(format!(
            "unsupported .vrta schema_ver={schema_ver} reserved0={reserved0}"
        ));
    }
    let header_crc32c = read_u32_le(h, 124);
    let computed_crc = crc32c(&h[..124]);
    if header_crc32c != computed_crc {
        return Err(format!(
            "corrupt .vrta header CRC-32C: stored=0x{header_crc32c:08x} computed=0x{computed_crc:08x}"
        ));
    }

    let mut lut_sha256 = [0u8; 32];
    lut_sha256.copy_from_slice(&h[48..80]);
    let mut git_sha = [0u8; 40];
    git_sha.copy_from_slice(&h[80..120]);
    let mut reserved1 = [0u8; 4];
    reserved1.copy_from_slice(&h[120..124]);

    Ok(VrtaFileHeader {
        magic,
        schema_ver,
        reserved0,
        datum_lat_deg: read_f64_le(h, 16),
        datum_lon_deg: read_f64_le(h, 24),
        datum_amsl_m: read_f64_le(h, 32),
        egm2008_n_m: read_f64_le(h, 40),
        lut_sha256,
        git_sha,
        reserved1,
        header_crc32c,
    })
}

pub fn parse_and_verify_frame(buf: &[u8]) -> Result<VrtaFrame100Hz, String> {
    if buf.len() != VRTA_FRAME_BYTES {
        return Err(format!(
            "expected 256 B VrtaFrame100Hz, got {} B",
            buf.len()
        ));
    }
    let stored_crc = read_u32_le(buf, 252);
    let computed_crc = crc32c(&buf[..252]);
    if stored_crc != computed_crc {
        return Err(format!(
            "corrupt .vrta frame CRC-32C: stored=0x{stored_crc:08x} computed=0x{computed_crc:08x}"
        ));
    }

    let mut rotor_rpm = [0.0f32; 8];
    for (i, slot) in rotor_rpm.iter_mut().enumerate() {
        *slot = read_f32_le(buf, 104 + i * 4);
    }

    Ok(VrtaFrame100Hz {
        seq: read_u64_le(buf, 0),
        t_sim_us: read_u64_le(buf, 8),
        pos_enu: [
            read_f64_le(buf, 16),
            read_f64_le(buf, 24),
            read_f64_le(buf, 32),
        ],
        vel_enu: [
            read_f32_le(buf, 40),
            read_f32_le(buf, 44),
            read_f32_le(buf, 48),
        ],
        q_frd_ned: [
            read_f32_le(buf, 52),
            read_f32_le(buf, 56),
            read_f32_le(buf, 60),
            read_f32_le(buf, 64),
        ],
        omega_frd: [
            read_f32_le(buf, 68),
            read_f32_le(buf, 72),
            read_f32_le(buf, 76),
        ],
        a_nom_enu: [
            read_f32_le(buf, 80),
            read_f32_le(buf, 84),
            read_f32_le(buf, 88),
        ],
        a_safe_enu: [
            read_f32_le(buf, 92),
            read_f32_le(buf, 96),
            read_f32_le(buf, 100),
        ],
        rotor_rpm,
        v_term_v: read_f32_le(buf, 136),
        soc_pct: read_f32_le(buf, 140),
        cbvf_min_v: read_f32_le(buf, 144),
        ltfj_margin_m: read_f32_le(buf, 148),
        ltbx_margin_m: read_f32_le(buf, 152),
        chi2_residual: read_f32_le(buf, 156),
        agl_m: read_f32_le(buf, 160),
        active_motor_mask: buf[164],
        flight_regime: buf[165],
        tmr_state: buf[166],
        cel_latched: buf[167],
        flags: read_u32_le(buf, 168),
        crc32c: stored_crc,
    })
}

pub fn verify_vrta_bytes(bytes: &[u8]) -> Result<VerifiedVrtaFile, String> {
    let header = parse_and_verify_header(bytes)?;
    let payload_len = bytes.len() - VRTA_HEADER_BYTES;
    if payload_len == 0 || !payload_len.is_multiple_of(VRTA_FRAME_BYTES) {
        return Err(
            ".vrta payload size is not a positive multiple of 256 B VrtaFrame100Hz".to_string(),
        );
    }
    let n_frames = payload_len / VRTA_FRAME_BYTES;
    let mut frames = Vec::with_capacity(n_frames);
    for i in 0..n_frames {
        let start = VRTA_HEADER_BYTES + i * VRTA_FRAME_BYTES;
        let fr = parse_and_verify_frame(&bytes[start..start + VRTA_FRAME_BYTES])
            .map_err(|e| format!("frame index {i}: {e}"))?;
        frames.push(fr);
    }
    Ok(VerifiedVrtaFile {
        header,
        frames,
        file_sha256_hex: sha256_hex(bytes),
    })
}

/// Helper to build a valid 128 B `VrtaFileHeader` byte array (useful in tests/self-tests).
pub fn encode_default_header_bytes() -> [u8; VRTA_HEADER_BYTES] {
    let mut buf = [0u8; VRTA_HEADER_BYTES];
    buf[0..8].copy_from_slice(VRTA_MAGIC);
    buf[8..12].copy_from_slice(&1u32.to_le_bytes());
    buf[16..24].copy_from_slice(&40.8860f64.to_le_bytes());
    buf[24..32].copy_from_slice(&29.1880f64.to_le_bytes());
    buf[32..40].copy_from_slice(&12.0f64.to_le_bytes());
    buf[40..48].copy_from_slice(&36.7f64.to_le_bytes());
    let c = crc32c(&buf[..124]);
    buf[124..128].copy_from_slice(&c.to_le_bytes());
    buf
}

/// Helper to build a valid 256 B `VrtaFrame100Hz` byte array.
pub fn encode_frame_bytes(f: &VrtaFrame100Hz) -> [u8; VRTA_FRAME_BYTES] {
    let mut buf = [0u8; VRTA_FRAME_BYTES];
    buf[0..8].copy_from_slice(&f.seq.to_le_bytes());
    buf[8..16].copy_from_slice(&f.t_sim_us.to_le_bytes());
    for i in 0..3 {
        buf[16 + i * 8..24 + i * 8].copy_from_slice(&f.pos_enu[i].to_le_bytes());
        buf[40 + i * 4..44 + i * 4].copy_from_slice(&f.vel_enu[i].to_le_bytes());
        buf[68 + i * 4..72 + i * 4].copy_from_slice(&f.omega_frd[i].to_le_bytes());
        buf[80 + i * 4..84 + i * 4].copy_from_slice(&f.a_nom_enu[i].to_le_bytes());
        buf[92 + i * 4..96 + i * 4].copy_from_slice(&f.a_safe_enu[i].to_le_bytes());
    }
    for i in 0..4 {
        buf[52 + i * 4..56 + i * 4].copy_from_slice(&f.q_frd_ned[i].to_le_bytes());
    }
    for i in 0..8 {
        buf[104 + i * 4..108 + i * 4].copy_from_slice(&f.rotor_rpm[i].to_le_bytes());
    }
    buf[136..140].copy_from_slice(&f.v_term_v.to_le_bytes());
    buf[140..144].copy_from_slice(&f.soc_pct.to_le_bytes());
    buf[144..148].copy_from_slice(&f.cbvf_min_v.to_le_bytes());
    buf[148..152].copy_from_slice(&f.ltfj_margin_m.to_le_bytes());
    buf[152..156].copy_from_slice(&f.ltbx_margin_m.to_le_bytes());
    buf[156..160].copy_from_slice(&f.chi2_residual.to_le_bytes());
    buf[160..164].copy_from_slice(&f.agl_m.to_le_bytes());
    buf[164] = f.active_motor_mask;
    buf[165] = f.flight_regime;
    buf[166] = f.tmr_state;
    buf[167] = f.cel_latched;
    buf[168..172].copy_from_slice(&f.flags.to_le_bytes());
    let c = crc32c(&buf[..252]);
    buf[252..256].copy_from_slice(&c.to_le_bytes());
    buf
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32c_matches_rfc3720_standard_check_value() {
        // RFC 3720 standard check value for "123456789" is 0xE3069283
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
    }

    #[test]
    fn verifies_valid_vrta_and_rejects_single_bit_tamper() {
        let hdr = encode_default_header_bytes();
        let fr = VrtaFrame100Hz {
            seq: 100,
            t_sim_us: 1_000_000,
            pos_enu: [-400.0, 500.0, 60.0],
            vel_enu: [0.0, 4.0, 0.0],
            q_frd_ned: [1.0, 0.0, 0.0, 0.0],
            omega_frd: [0.0; 3],
            a_nom_enu: [0.0; 3],
            a_safe_enu: [0.0; 3],
            rotor_rpm: [1450.0; 8],
            v_term_v: 398.4,
            soc_pct: 78.5,
            cbvf_min_v: 14.2,
            ltfj_margin_m: 112.5,
            ltbx_margin_m: 540.0,
            chi2_residual: 1.8,
            agl_m: 60.0,
            active_motor_mask: 0xFF,
            flight_regime: 0,
            tmr_state: 0,
            cel_latched: 0,
            flags: 0,
            crc32c: 0,
        };
        let mut blob = Vec::new();
        blob.extend_from_slice(&hdr);
        blob.extend_from_slice(&encode_frame_bytes(&fr));

        let ok = verify_vrta_bytes(&blob).expect("valid .vrta");
        assert_eq!(ok.frames.len(), 1);
        assert_eq!(ok.frames[0].seq, 100);
        assert!((ok.frames[0].ltfj_margin_m - 112.5).abs() < 1e-6);

        // Single-bit flip in frame payload MUST fail CRC-32C check
        let mut tampered = blob.clone();
        tampered[VRTA_HEADER_BYTES + 148] ^= 0x01;
        assert!(verify_vrta_bytes(&tampered).is_err());
    }
}
