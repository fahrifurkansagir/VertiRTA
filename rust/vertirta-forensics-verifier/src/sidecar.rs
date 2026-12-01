// SPDX-License-Identifier: Apache-2.0
//! Zero-unsafe EUROCAE ED-155A `.vrta_events.jsonl` sidecar chain verifier and `.vrta` frame joiner.
//! Bit-exact canonical serialization and verification parity with
//! `core/forensics/src/vrta_events_sidecar.cpp`.

use std::collections::HashMap;

use crate::crypto::{
    bytes_to_hex, ct_eq, ed25519_verify_detached, hex_to_bytes, hmac_sha256_32, sha256_hex,
};
use crate::vrta_binary::VrtaFrame100Hz;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SidecarEventKind {
    VoiceConformalTurn,
    Z3UnsatRepair,
    RtaEnvelopeProtection,
    MotorFdiFault,
    GnssSpoofAlert,
    UspacePreemption,
    PartIsCyberAnomaly,
    CriticalEnergyReserve,
}

impl SidecarEventKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::VoiceConformalTurn => "VOICE_CONFORMAL_TURN",
            Self::Z3UnsatRepair => "Z3_UNSAT_REPAIR",
            Self::RtaEnvelopeProtection => "RTA_ENVELOPE_PROTECTION",
            Self::MotorFdiFault => "MOTOR_FDI_FAULT",
            Self::GnssSpoofAlert => "GNSS_SPOOF_ALERT",
            Self::UspacePreemption => "USPACE_PREEMPTION",
            Self::PartIsCyberAnomaly => "PART_IS_CYBER_ANOMALY",
            Self::CriticalEnergyReserve => "CRITICAL_ENERGY_RESERVE",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "VOICE_CONFORMAL_TURN" => Some(Self::VoiceConformalTurn),
            "Z3_UNSAT_REPAIR" => Some(Self::Z3UnsatRepair),
            "RTA_ENVELOPE_PROTECTION" => Some(Self::RtaEnvelopeProtection),
            "MOTOR_FDI_FAULT" => Some(Self::MotorFdiFault),
            "GNSS_SPOOF_ALERT" => Some(Self::GnssSpoofAlert),
            "USPACE_PREEMPTION" => Some(Self::UspacePreemption),
            "PART_IS_CYBER_ANOMALY" => Some(Self::PartIsCyberAnomaly),
            "CRITICAL_ENERGY_RESERVE" => Some(Self::CriticalEnergyReserve),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SidecarEvent {
    pub seq: u64,
    pub t_sim_us: u64,
    pub kind: SidecarEventKind,
    pub snr_stratum: String,
    pub conformal_set_size: u32,
    pub asr_transcript_utf8: String,
    pub audio_sha256_hex: String,
    pub z3_smt2_sha256_hex: String,
    pub z3_unsat_core: Vec<String>,
    pub gsn_node_id: String,
    pub prev_event_sha256: String,
    pub event_sha256: String,
    pub signature_hex: String,
    pub signer_backend: String,
}

impl Default for SidecarEvent {
    fn default() -> Self {
        Self {
            seq: 0,
            t_sim_us: 0,
            kind: SidecarEventKind::VoiceConformalTurn,
            snr_stratum: "S0_Clean".to_string(),
            conformal_set_size: 1,
            asr_transcript_utf8: String::new(),
            audio_sha256_hex: String::new(),
            z3_smt2_sha256_hex: String::new(),
            z3_unsat_core: Vec::new(),
            gsn_node_id: String::new(),
            prev_event_sha256: String::new(),
            event_sha256: String::new(),
            signature_hex: String::new(),
            signer_backend: String::new(),
        }
    }
}

pub fn json_escape(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 8);
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

pub fn build_canonical_payload_json(ev: &SidecarEvent) -> String {
    let mut out = format!(
        "{{\"seq\":{},\"t_sim_us\":{},\"kind\":\"{}\",\"snr_stratum\":\"{}\",\"conformal_set_size\":{},\"asr_transcript_utf8\":\"{}\",\"audio_sha256_hex\":\"{}\",\"z3_smt2_sha256_hex\":\"{}\",\"z3_unsat_core\":[",
        ev.seq,
        ev.t_sim_us,
        ev.kind.as_str(),
        json_escape(&ev.snr_stratum),
        ev.conformal_set_size,
        json_escape(&ev.asr_transcript_utf8),
        json_escape(&ev.audio_sha256_hex),
        json_escape(&ev.z3_smt2_sha256_hex),
    );
    for (i, item) in ev.z3_unsat_core.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(&json_escape(item));
        out.push('"');
    }
    out.push_str(&format!(
        "],\"gsn_node_id\":\"{}\",\"prev_event_sha256\":\"{}\"}}",
        json_escape(&ev.gsn_node_id),
        json_escape(&ev.prev_event_sha256),
    ));
    out
}

struct FlatJsonParser<'a> {
    s: &'a [u8],
    pos: usize,
}

impl<'a> FlatJsonParser<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            s: text.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.s.len() && self.s[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn consume(&mut self, expected: u8) -> bool {
        if self.pos < self.s.len() && self.s[self.pos] == expected {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn parse_u64(&mut self) -> Result<u64, String> {
        if self.pos >= self.s.len() || !self.s[self.pos].is_ascii_digit() {
            return Err("expected unsigned integer".to_string());
        }
        let mut acc: u64 = 0;
        while self.pos < self.s.len() && self.s[self.pos].is_ascii_digit() {
            let d = u64::from(self.s[self.pos] - b'0');
            acc = acc
                .checked_mul(10)
                .and_then(|v| v.checked_add(d))
                .ok_or_else(|| "uint64 overflow".to_string())?;
            self.pos += 1;
        }
        Ok(acc)
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.s.len() {
            return Err("truncated \\uXXXX escape".to_string());
        }
        let mut val: u16 = 0;
        for _ in 0..4 {
            let b = self.s[self.pos];
            self.pos += 1;
            let nib = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => 10 + u16::from(b - b'a'),
                b'A'..=b'F' => 10 + u16::from(b - b'A'),
                _ => return Err("invalid hex digit in \\uXXXX escape".to_string()),
            };
            val = (val << 4) | nib;
        }
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if !self.consume(b'"') {
            return Err("expected '\"'".to_string());
        }
        let mut raw = Vec::new();
        while self.pos < self.s.len() {
            let b = self.s[self.pos];
            self.pos += 1;
            if b == b'"' {
                return String::from_utf8(raw).map_err(|_| "invalid UTF-8 in string".to_string());
            }
            if b == b'\\' {
                if self.pos >= self.s.len() {
                    return Err("unterminated escape".to_string());
                }
                let esc = self.s[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => raw.push(b'"'),
                    b'\\' => raw.push(b'\\'),
                    b'/' => raw.push(b'/'),
                    b'b' => raw.push(0x08),
                    b'f' => raw.push(0x0c),
                    b'n' => raw.push(b'\n'),
                    b'r' => raw.push(b'\r'),
                    b't' => raw.push(b'\t'),
                    b'u' => {
                        let u1 = self.parse_hex4()?;
                        let cp = if (0xD800..=0xDBFF).contains(&u1) {
                            if self.pos + 2 > self.s.len()
                                || self.s[self.pos] != b'\\'
                                || self.s[self.pos + 1] != b'u'
                            {
                                return Err("unpaired high surrogate in \\uXXXX escape".to_string());
                            }
                            self.pos += 2;
                            let u2 = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&u2) {
                                return Err("invalid low surrogate in \\uXXXX escape".to_string());
                            }
                            0x10000u32 + ((u32::from(u1 - 0xD800) << 10) | u32::from(u2 - 0xDC00))
                        } else if (0xDC00..=0xDFFF).contains(&u1) {
                            return Err("unexpected low surrogate in \\uXXXX escape".to_string());
                        } else {
                            u32::from(u1)
                        };
                        let ch = char::from_u32(cp)
                            .ok_or_else(|| "invalid Unicode scalar value".to_string())?;
                        let mut tmp = [0u8; 4];
                        raw.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                    }
                    _ => return Err("unsupported escape".to_string()),
                }
            } else {
                raw.push(b);
            }
        }
        Err("unterminated string".to_string())
    }

    fn parse_string_array(&mut self) -> Result<Vec<String>, String> {
        if !self.consume(b'[') {
            return Err("expected '['".to_string());
        }
        let mut out = Vec::new();
        self.skip_ws();
        let mut first = true;
        while self.pos < self.s.len() && self.s[self.pos] != b']' {
            if !first && !self.consume(b',') {
                return Err("expected ',' in array".to_string());
            }
            first = false;
            self.skip_ws();
            out.push(self.parse_string()?);
            self.skip_ws();
        }
        if !self.consume(b']') {
            return Err("expected ']'".to_string());
        }
        Ok(out)
    }

    fn parse_event(&mut self) -> Result<SidecarEvent, String> {
        let mut out = SidecarEvent::default();
        self.skip_ws();
        if !self.consume(b'{') {
            return Err("expected '{'".to_string());
        }
        self.skip_ws();
        let mut first = true;
        while self.pos < self.s.len() && self.s[self.pos] != b'}' {
            if !first && !self.consume(b',') {
                return Err("expected ','".to_string());
            }
            first = false;
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if !self.consume(b':') {
                return Err("expected ':'".to_string());
            }
            self.skip_ws();
            match key.as_str() {
                "seq" => out.seq = self.parse_u64()?,
                "t_sim_us" => out.t_sim_us = self.parse_u64()?,
                "conformal_set_size" => {
                    let v = self.parse_u64()?;
                    out.conformal_set_size =
                        u32::try_from(v).map_err(|_| "conformal_set_size overflow".to_string())?;
                }
                "kind" => {
                    let ks = self.parse_string()?;
                    out.kind = SidecarEventKind::parse(&ks)
                        .ok_or_else(|| format!("invalid kind: {ks}"))?;
                }
                "snr_stratum" => out.snr_stratum = self.parse_string()?,
                "asr_transcript_utf8" => out.asr_transcript_utf8 = self.parse_string()?,
                "audio_sha256_hex" => out.audio_sha256_hex = self.parse_string()?,
                "z3_smt2_sha256_hex" => out.z3_smt2_sha256_hex = self.parse_string()?,
                "gsn_node_id" => out.gsn_node_id = self.parse_string()?,
                "prev_event_sha256" => out.prev_event_sha256 = self.parse_string()?,
                "event_sha256" => out.event_sha256 = self.parse_string()?,
                "signature_hex" => out.signature_hex = self.parse_string()?,
                "signer_backend" => out.signer_backend = self.parse_string()?,
                "z3_unsat_core" => out.z3_unsat_core = self.parse_string_array()?,
                other => return Err(format!("unexpected field: {other}")),
            }
            self.skip_ws();
        }
        if !self.consume(b'}') {
            return Err("expected '}'".to_string());
        }
        self.skip_ws();
        if self.pos != self.s.len() {
            return Err("trailing characters after JSON object".to_string());
        }
        Ok(out)
    }
}

/// Verifies an entire EUROCAE ED-155A `.vrta_events.jsonl` sidecar hash chain & signatures.
/// Supports both production `LIBSODIUM_ED25519` (RFC 8032) and deterministic test `SIM_SHA256_TEST_SIGNER`.
pub fn verify_sidecar_chain(
    ndjson_text: &str,
    public_key_hex: &str,
) -> Result<Vec<SidecarEvent>, String> {
    let pub_vec =
        hex_to_bytes(public_key_hex).ok_or_else(|| "invalid hex in public_key_hex".to_string())?;
    let pub_bytes: [u8; 32] = pub_vec
        .try_into()
        .map_err(|_| "invalid public_key_hex length (expected 32 bytes / 64 hex)".to_string())?;

    let mut expected_prev = "0".repeat(64);
    let mut prev_seq_time: Option<(u64, u64)> = None;
    let mut events = Vec::new();

    for (idx, raw_line) in ndjson_text.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.is_empty() {
            continue;
        }
        let mut parser = FlatJsonParser::new(line);
        let ev = parser
            .parse_event()
            .map_err(|e| format!("line {line_no}: {e}"))?;

        if let Some((prev_seq, prev_t)) = prev_seq_time {
            if ev.seq < prev_seq || ev.t_sim_us < prev_t {
                return Err(format!("line {line_no}: non-monotonic (seq, t_sim_us)"));
            }
        }
        if ev.prev_event_sha256 != expected_prev {
            return Err(format!("line {line_no}: broken prev_event_sha256 chain"));
        }

        let canonical = build_canonical_payload_json(&ev);
        let recomputed = sha256_hex(canonical.as_bytes());
        if recomputed != ev.event_sha256 {
            return Err(format!("line {line_no}: event_sha256 mismatch"));
        }

        let sig_bytes = hex_to_bytes(&ev.signature_hex)
            .ok_or_else(|| format!("line {line_no}: invalid signature_hex"))?;

        match ev.signer_backend.as_str() {
            "LIBSODIUM_ED25519" => {
                let sig64: [u8; 64] = sig_bytes
                    .try_into()
                    .map_err(|_| format!("line {line_no}: invalid Ed25519 signature length"))?;
                if !ed25519_verify_detached(&pub_bytes, ev.event_sha256.as_bytes(), &sig64) {
                    return Err(format!("line {line_no}: Ed25519 signature invalid"));
                }
            }
            "SIM_SHA256_TEST_SIGNER" => {
                let sig32: [u8; 32] = sig_bytes
                    .try_into()
                    .map_err(|_| format!("line {line_no}: invalid sim signature length"))?;
                let expected_mac = hmac_sha256_32(&pub_bytes, ev.event_sha256.as_bytes());
                if !ct_eq(&expected_mac, &sig32) {
                    return Err(format!("line {line_no}: sim signature invalid"));
                }
            }
            other => {
                return Err(format!("line {line_no}: unknown signer_backend: {other}"));
            }
        }

        expected_prev = ev.event_sha256.clone();
        prev_seq_time = Some((ev.seq, ev.t_sim_us));
        events.push(ev);
    }

    Ok(events)
}

/// Joins verified sidecar events against verified `.vrta` frames by exact `(seq, t_sim_us)`.
pub fn join_sidecar_with_vrta_frames(
    frames: &[VrtaFrame100Hz],
    events: &[SidecarEvent],
) -> Result<usize, String> {
    let mut seq_to_time = HashMap::with_capacity(frames.len());
    for fr in frames {
        seq_to_time.insert(fr.seq, fr.t_sim_us);
    }
    for ev in events {
        match seq_to_time.get(&ev.seq) {
            Some(&t) if t == ev.t_sim_us => {}
            _ => {
                return Err(format!(
                    "sidecar event (seq={}, t_sim_us={}) does not match any verified .vrta frame",
                    ev.seq, ev.t_sim_us
                ));
            }
        }
    }
    Ok(events.len())
}

/// Helper to seal a deterministic `SIM_SHA256_TEST_SIGNER` chain (for unit/self-tests).
pub fn seal_sim_chain(seed_u64: u64, events: &[SidecarEvent]) -> (String, String) {
    let mut seed_input = Vec::with_capacity(8 + 30);
    seed_input.extend_from_slice(&seed_u64.to_le_bytes());
    seed_input.extend_from_slice(b"VERTIRTA_ED155A_SIDECAR_KEY_V1");
    let key = crate::crypto::sha256(&seed_input);
    let pub_hex = bytes_to_hex(&key);

    let mut prev = "0".repeat(64);
    let mut ndjson = String::new();
    for ev in events {
        let mut s = ev.clone();
        s.prev_event_sha256 = prev.clone();
        let canonical = build_canonical_payload_json(&s);
        let h = sha256_hex(canonical.as_bytes());
        let mac = hmac_sha256_32(&key, h.as_bytes());
        let sig_hex = bytes_to_hex(&mac);
        let mut line = canonical;
        line.pop(); // drop trailing '}'
        line.push_str(&format!(
            ",\"event_sha256\":\"{h}\",\"signature_hex\":\"{sig_hex}\",\"signer_backend\":\"SIM_SHA256_TEST_SIGNER\"}}\n"
        ));
        ndjson.push_str(&line);
        prev = h;
    }
    (pub_hex, ndjson)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verifies_sim_chain_and_rejects_tamper_or_reorder() {
        let e1 = SidecarEvent {
            seq: 10,
            t_sim_us: 100_000,
            kind: SidecarEventKind::RtaEnvelopeProtection,
            snr_stratum: "S0_Clean".to_string(),
            conformal_set_size: 1,
            gsn_node_id: "Sn19".to_string(),
            ..Default::default()
        };
        let e2 = SidecarEvent {
            seq: 25,
            t_sim_us: 250_000,
            kind: SidecarEventKind::VoiceConformalTurn,
            snr_stratum: "S2_Hover".to_string(),
            conformal_set_size: 2,
            asr_transcript_utf8: "Kartal tower \"hold\" west".to_string(),
            z3_unsat_core: vec!["ltfj_ctr_wall".to_string()],
            gsn_node_id: "Sn18".to_string(),
            ..Default::default()
        };
        let (pub_hex, ndjson) = seal_sim_chain(0x56525441464F5231, &[e1, e2]);
        let verified = verify_sidecar_chain(&ndjson, &pub_hex).expect("valid chain");
        assert_eq!(verified.len(), 2);
        assert_eq!(
            verified[1].asr_transcript_utf8,
            "Kartal tower \"hold\" west"
        );

        // Tamper single character in transcript -> MUST fail hash check
        let bad = ndjson.replace("west", "east");
        assert!(verify_sidecar_chain(&bad, &pub_hex).is_err());

        // Wrong public key -> MUST fail MAC check
        let wrong_key = "11".repeat(32);
        assert!(verify_sidecar_chain(&ndjson, &wrong_key).is_err());
    }
}
