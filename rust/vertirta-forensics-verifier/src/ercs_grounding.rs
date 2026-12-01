// SPDX-License-Identifier: Apache-2.0
//! Zero-unsafe CDR (EU) 2020/2034 ERCS scorer, zero-digit narrative grounding verifier,
//! and EU 376/2014 Article 16 headline PII redactor.
//! Exact behavioral parity with `core/forensics/src/ercs_scorer.cpp` & `narrative_grounding.cpp`.

use std::collections::{BTreeSet, HashMap};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultDomain {
    RotorActuatorOrInverter,
    FlightControlOrSoftware,
    DatalinkOrUspaceCmu,
    NavigationGnssVio,
    PropulsionPowerplantOnly,
    AirborneSeparationLoss,
    BatteryThermalFire,
    CriticalEnergyReserve,
    LowAltitudeOrObstacle,
    AdverseWindTurbulence,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyRiskArea {
    LocIHighEnergy,
    MacHighEnergy,
    CfitHighEnergy,
    FireThermalHighEnergy,
    GroundDamageLowEnergy,
    ExcursionLowEnergy,
    OtherInjuryLowEnergy,
}

impl KeyRiskArea {
    pub fn is_high_energy(self) -> bool {
        matches!(
            self,
            Self::LocIHighEnergy
                | Self::MacHighEnergy
                | Self::CfitHighEnergy
                | Self::FireThermalHighEnergy
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OccurrenceClassDraft {
    DraftIncidentOnly,
    DraftNotDetermined,
}

#[derive(Debug, Clone, Copy)]
pub struct ErcsInput {
    pub fault_domain: FaultDomain,
    pub key_risk_area: KeyRiskArea,
    pub occupant_capacity: u32,
    pub stopping_barrier_idx: u8,
    pub barriers: [u8; 8],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ErcsResult {
    pub cictt_category: &'static str,
    pub severity_letter: char,
    pub probability_index: u8,
    pub ercs_matrix_code: String,
    pub effective_barrier_sum: u8,
    pub effective_barrier8_score: u8,
    pub occurrence_class_id_431: OccurrenceClassDraft,
    pub auto_classified_accident_or_serious_incident: bool,
    pub immediate_escalation_queue: bool,
    pub requires_safety_manager_review: bool,
    pub reporting_status: &'static str,
    pub ata_jasc_chapter: u32,
}

pub fn score_ercs_cdr_2020_2034(input: &ErcsInput) -> ErcsResult {
    const PROB_MAP: [u8; 19] = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9];

    let cictt_category = match input.fault_domain {
        FaultDomain::RotorActuatorOrInverter
        | FaultDomain::FlightControlOrSoftware
        | FaultDomain::DatalinkOrUspaceCmu
        | FaultDomain::NavigationGnssVio => "SCF-NP",
        FaultDomain::PropulsionPowerplantOnly => "SCF-PP",
        FaultDomain::AirborneSeparationLoss => "MAC",
        FaultDomain::BatteryThermalFire => "F-NI",
        FaultDomain::CriticalEnergyReserve => "FUEL",
        FaultDomain::LowAltitudeOrObstacle => "LALT",
        FaultDomain::AdverseWindTurbulence => "WSTRW",
    };

    let ata_jasc_chapter = match input.fault_domain {
        FaultDomain::RotorActuatorOrInverter => 62,
        FaultDomain::FlightControlOrSoftware => 27,
        FaultDomain::DatalinkOrUspaceCmu => 23,
        FaultDomain::NavigationGnssVio => 34,
        FaultDomain::PropulsionPowerplantOnly => 71,
        FaultDomain::AirborneSeparationLoss | FaultDomain::LowAltitudeOrObstacle => 22,
        FaultDomain::BatteryThermalFire => 26,
        FaultDomain::CriticalEnergyReserve => 24,
        FaultDomain::AdverseWindTurbulence => 31,
    };

    let start_idx = if (1..=8).contains(&input.stopping_barrier_idx) {
        usize::from(input.stopping_barrier_idx - 1)
    } else {
        0
    };

    let mut sum: u8 = 0;
    let mut effective_b8: u8 = 0;
    for i in start_idx..8 {
        let w = if i == 7 {
            let b8 = if input.key_risk_area.is_high_energy() {
                0
            } else {
                input.barriers[i].min(1)
            };
            effective_b8 = b8;
            b8
        } else {
            input.barriers[i].min(5)
        };
        sum = sum.saturating_add(w).min(18);
    }

    let probability_index = PROB_MAP[usize::from(sum)];
    let severity_letter = if !input.key_risk_area.is_high_energy() {
        if input.key_risk_area == KeyRiskArea::OtherInjuryLowEnergy {
            'E'
        } else {
            'A'
        }
    } else if input.key_risk_area == KeyRiskArea::MacHighEnergy {
        if input.occupant_capacity >= 2 {
            'S'
        } else {
            'M'
        }
    } else if input.occupant_capacity >= 2 {
        'M'
    } else {
        'I'
    };

    ErcsResult {
        cictt_category,
        severity_letter,
        probability_index,
        ercs_matrix_code: format!("{severity_letter}{probability_index}"),
        effective_barrier_sum: sum,
        effective_barrier8_score: effective_b8,
        occurrence_class_id_431: OccurrenceClassDraft::DraftIncidentOnly,
        auto_classified_accident_or_serious_incident: false,
        immediate_escalation_queue: probability_index <= 2 && input.key_risk_area.is_high_energy(),
        requires_safety_manager_review: true,
        reporting_status: "DRAFT_INTERNAL_PRE_SUBMISSION",
        ata_jasc_chapter,
    }
}

const ALLOWLISTED_SLOTS: [&str; 15] = [
    "EVENT_SEQ",
    "T_SIM_S",
    "MIN_LTFJ_MARGIN_M",
    "MIN_LTBX_MARGIN_M",
    "SOC_PCT",
    "V_TERM_V",
    "AGL_M",
    "PEAK_CHI2",
    "ROTOR_MASK_HEX",
    "SNR_STRATUM",
    "CONFORMAL_SET_SIZE",
    "ERCS_SCORE",
    "CICTT_CODE",
    "OCCURRENCE_PHASE",
    "FLIGHT_REGIME",
];

fn extract_numeric_literals(text: &str) -> Vec<String> {
    let b = text.as_bytes();
    let n = b.len();
    let mut nums = Vec::new();
    let mut i = 0;
    let is_ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    while i < n {
        if !b[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && b[i].is_ascii_digit() {
            i += 1;
        }
        if i + 1 < n && b[i] == b'.' && b[i + 1].is_ascii_digit() {
            i += 1;
            while i < n && b[i].is_ascii_digit() {
                i += 1;
            }
        }
        let left_ident = start > 0 && is_ident(b[start - 1]);
        let right_ident = i < n && is_ident(b[i]);
        if !left_ident && !right_ident {
            nums.push(text[start..i].to_string());
        }
    }
    nums
}

fn extract_any_digit_runs(prose: &str) -> Vec<String> {
    let b = prose.as_bytes();
    let n = b.len();
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        if !b[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && b[i].is_ascii_digit() {
            i += 1;
        }
        if i + 1 < n && b[i] == b'.' && b[i + 1].is_ascii_digit() {
            i += 1;
            while i < n && b[i].is_ascii_digit() {
                i += 1;
            }
        }
        runs.push(prose[start..i].to_string());
    }
    runs
}

/// Renders and verifies zero-digit GBNF narrative grounding (0.0% numeric hallucination).
pub fn render_and_verify_grounded_narrative(
    template_text: &str,
    slots: &HashMap<&str, String>,
) -> Result<String, String> {
    let bytes = template_text.as_bytes();
    let mut prose_only = String::with_capacity(template_text.len());
    let mut rendered = String::with_capacity(template_text.len() + 64);
    let mut i = 0;

    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'{' && bytes[i + 1] == b'{' {
            let rest = &template_text[i + 2..];
            let Some(rel_close) = rest.find("}}") else {
                return Err("unclosed '{{' placeholder in narrative template".to_string());
            };
            let slot_name = &rest[..rel_close];
            if !ALLOWLISTED_SLOTS.contains(&slot_name) {
                return Err(format!("non-allowlisted telemetry slot: {slot_name}"));
            }
            let Some(val) = slots.get(slot_name) else {
                return Err(format!("missing telemetry slot value: {slot_name}"));
            };
            rendered.push_str(val);
            prose_only.push(' ');
            i += 2 + rel_close + 2;
        } else if bytes[i] == b'{' || bytes[i] == b'}' {
            return Err("stray brace delimiter in narrative template".to_string());
        } else {
            let ch = template_text[i..].chars().next().expect("valid utf8");
            prose_only.push(ch);
            rendered.push(ch);
            i += ch.len_utf8();
        }
    }

    let raw_digits = extract_any_digit_runs(&prose_only);
    if !raw_digits.is_empty() {
        return Err(format!(
            "raw digit(s) forbidden outside allowlisted {{{{SLOT}}}} placeholders: {:?}",
            raw_digits
        ));
    }

    let mut grounded = BTreeSet::new();
    for val in slots.values() {
        for tok in extract_numeric_literals(val) {
            grounded.insert(tok);
        }
    }
    for tok in extract_numeric_literals(&rendered) {
        if !grounded.contains(&tok) {
            return Err(format!("ungrounded numeric token detected: {tok}"));
        }
    }
    Ok(rendered)
}

/// Deterministic Article 16 de-identification matching `sanitize_article16_headline`.
pub fn sanitize_article16_headline(raw_headline: &str) -> String {
    let mut tokens: Vec<(&str, bool)> = Vec::new();
    let bytes = raw_headline.as_bytes();
    let n = bytes.len();
    let is_sep_b = |c: u8| c.is_ascii_whitespace() || matches!(c, b'(' | b')' | b',' | b';');
    let mut i = 0;
    while i < n {
        if is_sep_b(bytes[i]) {
            tokens.push((&raw_headline[i..i + 1], true));
            i += 1;
        } else {
            let start = i;
            while i < n && !is_sep_b(bytes[i]) {
                i += 1;
            }
            tokens.push((&raw_headline[start..i], false));
        }
    }

    let looks_like_email = |tok: &str| -> bool {
        let Some(at) = tok.find('@') else {
            return false;
        };
        if at == 0 || at + 3 >= tok.len() {
            return false;
        }
        let Some(dot_rel) = tok[at + 1..].find('.') else {
            return false;
        };
        if at + 1 + dot_rel + 2 > tok.len() {
            return false;
        }
        tok.bytes().enumerate().all(|(idx, c)| {
            idx == at || c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'%' | b'+' | b'-')
        })
    };

    let is_reg = |tok: &str| -> bool {
        let b = tok.as_bytes();
        if (6..=9).contains(&b.len()) && tok.starts_with("TC-") {
            return b[3..]
                .iter()
                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit());
        }
        if (2..=7).contains(&b.len()) && b[0] == b'N' && b[1].is_ascii_digit() {
            let mut k = 1;
            while k < b.len() && b[k].is_ascii_digit() {
                k += 1;
            }
            while k < b.len() && b[k].is_ascii_uppercase() {
                k += 1;
            }
            return k == b.len();
        }
        false
    };

    let is_cap_name = |tok: &str| -> bool {
        let b = tok.as_bytes();
        b.len() >= 2 && b[0].is_ascii_uppercase() && b[1..].iter().all(u8::is_ascii_lowercase)
    };

    let is_crew_title = |tok: &str| -> bool {
        matches!(
            tok,
            "Pilot" | "Captain" | "Kaptan" | "Operator" | "PIC" | "FO" | "Controller"
        )
    };

    let mut out = String::with_capacity(raw_headline.len() + 32);
    let mut idx = 0;
    while idx < tokens.len() {
        let (tok, is_sep) = tokens[idx];
        if is_sep {
            out.push_str(tok);
            idx += 1;
            continue;
        }
        if looks_like_email(tok) {
            out.push_str("[REDACTED_EMAIL]");
        } else if is_reg(tok) {
            out.push_str("[REDACTED_REG]");
        } else if tok.len() >= 7 && tok.bytes().all(|c| c.is_ascii_digit()) {
            out.push_str("[REDACTED_ID]");
        } else if is_crew_title(tok) {
            out.push_str(tok);
            let mut look = idx + 1;
            let mut redacted = 0;
            while redacted < 3
                && look + 1 < tokens.len()
                && tokens[look].1
                && tokens[look].0 == " "
                && !tokens[look + 1].1
                && is_cap_name(tokens[look + 1].0)
            {
                look += 2;
                redacted += 1;
            }
            if redacted > 0 {
                out.push_str(" [REDACTED_PII]");
                idx = look;
                continue;
            }
        } else {
            out.push_str(tok);
        }
        idx += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ercs_locks_scf_np_barrier8_zero_and_draft_only() {
        let res = score_ercs_cdr_2020_2034(&ErcsInput {
            fault_domain: FaultDomain::RotorActuatorOrInverter,
            key_risk_area: KeyRiskArea::LocIHighEnergy,
            occupant_capacity: 1,
            stopping_barrier_idx: 2,
            barriers: [5, 5, 5, 0, 0, 0, 0, 1],
        });
        assert_eq!(res.cictt_category, "SCF-NP");
        assert_eq!(res.effective_barrier8_score, 0);
        assert_eq!(res.effective_barrier_sum, 10);
        assert_eq!(res.ercs_matrix_code, "I5");
        assert!(!res.auto_classified_accident_or_serious_incident);
        assert_eq!(
            res.occurrence_class_id_431,
            OccurrenceClassDraft::DraftIncidentOnly
        );
    }

    #[test]
    fn zero_digit_grounding_and_article16_redaction() {
        let mut slots = HashMap::new();
        slots.insert("EVENT_SEQ", "42".to_string());
        slots.insert("MIN_LTFJ_MARGIN_M", "112.5".to_string());
        let ok = render_and_verify_grounded_narrative(
            "Frame {{EVENT_SEQ}} kept LTFJ margin {{MIN_LTFJ_MARGIN_M}} m.",
            &slots,
        );
        assert!(ok.is_ok());

        // Raw digit outside {{SLOT}} MUST fail closed
        let bad =
            render_and_verify_grounded_narrative("Frame {{EVENT_SEQ}} had 99 m margin.", &slots);
        assert!(bad.is_err());

        let clean = sanitize_article16_headline(
            "Captain John Doe (TC-VRT01) reported via ops@vertirta.test id 123456789",
        );
        assert_eq!(
            clean,
            "Captain [REDACTED_PII] ([REDACTED_REG]) reported via [REDACTED_EMAIL] id [REDACTED_ID]"
        );
    }
}
