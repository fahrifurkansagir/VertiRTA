// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;

use vertirta_forensics_verifier::ercs_grounding::{
    score_ercs_cdr_2020_2034, ErcsInput, FaultDomain, KeyRiskArea,
};
use vertirta_forensics_verifier::sidecar::{
    join_sidecar_with_vrta_frames, seal_sim_chain, verify_sidecar_chain, SidecarEvent,
    SidecarEventKind,
};
use vertirta_forensics_verifier::vrta_binary::{
    encode_default_header_bytes, encode_frame_bytes, verify_vrta_bytes, VrtaFrame100Hz,
};

fn run_self_test() -> Result<(), String> {
    let hdr = encode_default_header_bytes();
    let mut blob = Vec::from(hdr);
    for i in 0..10u64 {
        let fr = VrtaFrame100Hz {
            seq: i,
            t_sim_us: i * 10_000,
            pos_enu: [-400.0, 500.0 + i as f64, 60.0],
            vel_enu: [0.0, 4.0, 0.0],
            q_frd_ned: [1.0, 0.0, 0.0, 0.0],
            omega_frd: [0.0; 3],
            a_nom_enu: [0.0; 3],
            a_safe_enu: [0.0; 3],
            rotor_rpm: [1450.0; 8],
            v_term_v: 398.0,
            soc_pct: 79.0,
            cbvf_min_v: 12.0,
            ltfj_margin_m: 110.0,
            ltbx_margin_m: 520.0,
            chi2_residual: 1.5,
            agl_m: 60.0,
            active_motor_mask: 0xFF,
            flight_regime: 0,
            tmr_state: 0,
            cel_latched: 0,
            flags: 0,
            crc32c: 0,
        };
        blob.extend_from_slice(&encode_frame_bytes(&fr));
    }
    let vrta = verify_vrta_bytes(&blob)?;
    let (pub_hex, ndjson) = seal_sim_chain(
        0x56525441464F5231,
        &[SidecarEvent {
            seq: 5,
            t_sim_us: 50_000,
            kind: SidecarEventKind::RtaEnvelopeProtection,
            gsn_node_id: "Sn19".to_string(),
            ..Default::default()
        }],
    );
    let events = verify_sidecar_chain(&ndjson, &pub_hex)?;
    let joined = join_sidecar_with_vrta_frames(&vrta.frames, &events)?;
    let ercs = score_ercs_cdr_2020_2034(&ErcsInput {
        fault_domain: FaultDomain::RotorActuatorOrInverter,
        key_risk_area: KeyRiskArea::LocIHighEnergy,
        occupant_capacity: 1,
        stopping_barrier_idx: 2,
        barriers: [5, 5, 5, 0, 0, 0, 0, 1],
    });
    println!("{{");
    println!("  \"schema_version\": \"vertirta.rust_forensics_verifier/v1.0.0\",");
    println!(
        "  \"license\": \"Apache-2.0 (Zero-GPL, Zero-Unsafe, Zero-Deps Rust + RFC 8032 Ed25519)\","
    );
    println!("  \"passed\": true,");
    println!("  \"frames_verified\": {},", vrta.frames.len());
    println!("  \"sidecar_events_joined\": {},", joined);
    println!("  \"vrta_sha256\": \"{}\",", vrta.file_sha256_hex);
    println!("  \"ercs_matrix_code\": \"{}\",", ercs.ercs_matrix_code);
    println!("  \"cictt_category\": \"{}\"", ercs.cictt_category);
    println!("}}");
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut vrta_path: Option<PathBuf> = None;
    let mut sidecar_path: Option<PathBuf> = None;
    let mut pubkey_hex: Option<String> = None;
    let mut self_test = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--vrta" if i + 1 < args.len() => {
                vrta_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--sidecar" if i + 1 < args.len() => {
                sidecar_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--pubkey" if i + 1 < args.len() => {
                pubkey_hex = Some(args[i + 1].clone());
                i += 2;
            }
            "--self-test" => {
                self_test = true;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    if self_test || vrta_path.is_none() {
        if let Err(e) = run_self_test() {
            eprintln!("self-test failed: {e}");
            std::process::exit(1);
        }
        return;
    }

    let vrta_p = vrta_path.expect("checked above");
    let vrta_bytes = match fs::read(&vrta_p) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("failed reading {}: {e}", vrta_p.display());
            std::process::exit(1);
        }
    };
    let vrta = match verify_vrta_bytes(&vrta_bytes) {
        Ok(v) => v,
        Err(e) => {
            eprintln!(".vrta verification failed: {e}");
            std::process::exit(1);
        }
    };

    let mut sidecar_verified = false;
    let mut sidecar_joined = 0usize;
    let mut signer_backend = String::from("NONE");

    if let Some(sc_path) = sidecar_path {
        let Some(pk) = pubkey_hex else {
            eprintln!("--pubkey <hex> is required when --sidecar is provided");
            std::process::exit(1);
        };
        let sc_text = match fs::read_to_string(&sc_path) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("failed reading sidecar {}: {e}", sc_path.display());
                std::process::exit(1);
            }
        };
        let events = match verify_sidecar_chain(&sc_text, &pk) {
            Ok(evs) => evs,
            Err(e) => {
                eprintln!("sidecar verification failed: {e}");
                std::process::exit(1);
            }
        };
        match join_sidecar_with_vrta_frames(&vrta.frames, &events) {
            Ok(n) => {
                sidecar_verified = true;
                sidecar_joined = n;
                if let Some(last) = events.last() {
                    signer_backend = last.signer_backend.clone();
                }
            }
            Err(e) => {
                eprintln!("sidecar join failed: {e}");
                std::process::exit(1);
            }
        }
    }

    let min_ltfj = vrta
        .frames
        .iter()
        .map(|f| f64::from(f.ltfj_margin_m))
        .fold(f64::INFINITY, f64::min);
    let min_ltbx = vrta
        .frames
        .iter()
        .map(|f| f64::from(f.ltbx_margin_m))
        .fold(f64::INFINITY, f64::min);

    println!("{{");
    println!("  \"schema_version\": \"vertirta.rust_forensics_verifier/v1.0.0\",");
    println!("  \"passed\": true,");
    println!("  \"frames_verified\": {},", vrta.frames.len());
    println!("  \"vrta_sha256\": \"{}\",", vrta.file_sha256_hex);
    println!("  \"min_ltfj_margin_m\": {:.3},", min_ltfj);
    println!("  \"min_ltbx_margin_m\": {:.3},", min_ltbx);
    println!("  \"sidecar_verified\": {},", sidecar_verified);
    println!("  \"sidecar_events_joined\": {},", sidecar_joined);
    println!("  \"signer_backend\": \"{}\"", signer_backend);
    println!("}}");
}
