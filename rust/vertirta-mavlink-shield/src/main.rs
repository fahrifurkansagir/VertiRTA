// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

use std::net::{SocketAddr, UdpSocket};
use std::thread;
use std::time::{Duration, Instant};

use vertirta_mavlink_shield::codec::{
    CHECKSUM_BYTES, HEADER_BYTES, INCOMPAT_FLAG_SIGNED, MAVLINK_V2_STX, MAX_FRAME_BYTES,
    SIGNATURE_BYTES,
};
use vertirta_mavlink_shield::shield::{OffboardRtaShield, ShieldConfig};
use vertirta_mavlink_shield::udp_proof::run_udp_loopback_stress_proof;

/// Splits a UDP datagram that may contain 1..N concatenated MAVLink v2 frames.
fn for_each_mavlink_frame<F: FnMut(&[u8])>(buf: &[u8], mut f: F) {
    let mut off = 0usize;
    while off < buf.len() {
        if buf[off] != MAVLINK_V2_STX {
            off += 1;
            continue;
        }
        if off + HEADER_BYTES > buf.len() {
            break;
        }
        let payload_len = usize::from(buf[off + 1]);
        let signed = (buf[off + 2] & INCOMPAT_FLAG_SIGNED) != 0;
        let frame_len =
            HEADER_BYTES + payload_len + CHECKSUM_BYTES + if signed { SIGNATURE_BYTES } else { 0 };
        if off + frame_len > buf.len() {
            break;
        }
        f(&buf[off..off + frame_len]);
        off += frame_len;
    }
}

fn format_proxy_stats_json(
    st: vertirta_mavlink_shield::shield::ShieldStats,
    elapsed_ms: f64,
) -> String {
    format!(
        "{{\n  \"mode\": \"live_udp_proxy\",\n  \"fcu_rx_valid\": {},\n  \"offboard_rx_valid\": {},\n  \"setpoints_passed\": {},\n  \"setpoints_clamped\": {},\n  \"setpoints_clamped_cbvf\": {},\n  \"setpoints_clamped_nfz\": {},\n  \"setpoints_clamped_plunge_speed\": {},\n  \"deadman_overrides\": {},\n  \"commands_denied\": {},\n  \"crc_rejected\": {},\n  \"elapsed_ms\": {:.3}\n}}\n",
        st.fcu_rx_valid,
        st.offboard_rx_valid,
        st.setpoints_passed,
        st.setpoints_clamped,
        st.setpoints_clamped_cbvf,
        st.setpoints_clamped_nfz,
        st.setpoints_clamped_plunge_speed,
        st.deadman_overrides,
        st.commands_denied,
        st.crc_rejected,
        elapsed_ms
    )
}

fn run_live_proxy(
    fcu_listen_port: u16,
    fcu_target: Option<String>,
    offboard_listen_port: u16,
    duration_s: f64,
    stats_out: Option<String>,
    cfg: ShieldConfig,
) {
    let fcu_sock =
        UdpSocket::bind(format!("0.0.0.0:{fcu_listen_port}")).expect("bind FCU listen UDP socket");
    let off_sock = UdpSocket::bind(format!("0.0.0.0:{offboard_listen_port}"))
        .expect("bind offboard listen UDP socket");
    fcu_sock.set_nonblocking(true).expect("fcu nonblocking");
    off_sock.set_nonblocking(true).expect("off nonblocking");

    let mut fcu_peer: Option<SocketAddr> = fcu_target
        .as_deref()
        .and_then(|s| s.parse::<SocketAddr>().ok());
    let mut off_peer: Option<SocketAddr> = None;

    let mut shield = OffboardRtaShield::new(cfg);
    let mut rx_buf = [0u8; 4096];
    let t0 = Instant::now();
    let mut last_flush = Instant::now();
    let deadline = if duration_s > 0.0 {
        Some(Duration::from_secs_f64(duration_s))
    } else {
        None
    };

    loop {
        if let Some(limit) = deadline {
            if t0.elapsed() >= limit {
                break;
            }
        }
        let mut did_work = false;
        while let Ok((n, src)) = fcu_sock.recv_from(&mut rx_buf) {
            did_work = true;
            if fcu_peer.is_none() {
                fcu_peer = Some(src);
            }
            let now_us = t0.elapsed().as_micros() as u64;
            for_each_mavlink_frame(&rx_buf[..n], |frame| {
                let out = shield.process_fcu_packet(frame, now_us);
                if let Some(peer) = off_peer {
                    for pkt in &out.to_offboard {
                        let _ = off_sock.send_to(pkt, peer);
                    }
                }
            });
        }
        while let Ok((n, src)) = off_sock.recv_from(&mut rx_buf) {
            did_work = true;
            off_peer = Some(src);
            let now_us = t0.elapsed().as_micros() as u64;
            let slice = &rx_buf[..n.min(MAX_FRAME_BYTES * 8)];
            for_each_mavlink_frame(slice, |frame| {
                let out = shield.process_offboard_packet(frame, now_us);
                if let Some(peer) = fcu_peer {
                    for pkt in &out.to_fcu {
                        let _ = fcu_sock.send_to(pkt, peer);
                    }
                }
                for pkt in &out.to_offboard {
                    let _ = off_sock.send_to(pkt, src);
                }
            });
        }
        if let Some(ref path) = stats_out {
            if last_flush.elapsed() >= Duration::from_millis(500) {
                let _ = std::fs::write(
                    path,
                    format_proxy_stats_json(shield.stats(), t0.elapsed().as_secs_f64() * 1000.0),
                );
                last_flush = Instant::now();
            }
        }
        if !did_work {
            thread::sleep(Duration::from_micros(200));
        }
    }

    let summary = format_proxy_stats_json(shield.stats(), t0.elapsed().as_secs_f64() * 1000.0);
    if let Some(ref path) = stats_out {
        let _ = std::fs::write(path, &summary);
    }
    print!("{summary}");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut packets: u32 = 2500;
    let mut proxy_mode = false;
    let mut fcu_listen_port: u16 = 14540;
    let mut fcu_target: Option<String> = None;
    let mut offboard_listen_port: u16 = 14581;
    let mut duration_s: f64 = 0.0;
    let mut stats_out: Option<String> = None;
    let mut min_agl_m: Option<f64> = None;
    let mut max_horiz_speed: Option<f64> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--packets" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse::<u32>() {
                    packets = v;
                }
                i += 2;
            }
            "--proxy" => {
                proxy_mode = true;
                i += 1;
            }
            "--fcu-listen-port" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse::<u16>() {
                    fcu_listen_port = v;
                }
                i += 2;
            }
            "--fcu-target" if i + 1 < args.len() => {
                fcu_target = Some(args[i + 1].clone());
                i += 2;
            }
            "--offboard-listen-port" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse::<u16>() {
                    offboard_listen_port = v;
                }
                i += 2;
            }
            "--duration-s" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse::<f64>() {
                    duration_s = v;
                }
                i += 2;
            }
            "--stats-out" if i + 1 < args.len() => {
                stats_out = Some(args[i + 1].clone());
                i += 2;
            }
            "--min-agl-m" if i + 1 < args.len() => {
                min_agl_m = args[i + 1].parse::<f64>().ok();
                i += 2;
            }
            "--max-horiz-speed" if i + 1 < args.len() => {
                max_horiz_speed = args[i + 1].parse::<f64>().ok();
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    if proxy_mode {
        let mut cfg = ShieldConfig::default();
        if let Some(m) = min_agl_m {
            cfg.min_agl_m = m;
        }
        if let Some(v) = max_horiz_speed {
            cfg.max_horiz_speed_mps = v;
        }
        run_live_proxy(
            fcu_listen_port,
            fcu_target,
            offboard_listen_port,
            duration_s,
            stats_out,
            cfg,
        );
        return;
    }

    let r = run_udp_loopback_stress_proof(packets);
    println!("{{");
    println!("  \"schema_version\": \"vertirta.rust_mavlink_v2_rta_pilot/v2.0.0\",");
    println!("  \"license\": \"Apache-2.0 (Zero-GPL, Zero-Unsafe, Zero-Deps Rust + Exact 5-Var CBVF-QP)\",");
    println!("  \"passed\": {},", r.passed);
    println!(
        "  \"total_offboard_packets_sent\": {},",
        r.total_offboard_packets_sent
    );
    println!(
        "  \"fcu_valid_packets_received\": {},",
        r.fcu_valid_packets_received
    );
    println!(
        "  \"fcu_unsafe_packets_leaked\": {},",
        r.fcu_unsafe_packets_leaked
    );
    println!(
        "  \"fcu_corrupted_packets_leaked\": {},",
        r.fcu_corrupted_packets_leaked
    );
    println!("  \"valid_packets_dropped\": {},", r.valid_packets_dropped);
    println!(
        "  \"setpoints_passed\": {},",
        r.shield_stats.setpoints_passed
    );
    println!(
        "  \"setpoints_clamped\": {},",
        r.shield_stats.setpoints_clamped
    );
    println!(
        "  \"setpoints_clamped_cbvf\": {},",
        r.shield_stats.setpoints_clamped_cbvf
    );
    println!(
        "  \"setpoints_clamped_nfz\": {},",
        r.shield_stats.setpoints_clamped_nfz
    );
    println!(
        "  \"setpoints_clamped_plunge_speed\": {},",
        r.shield_stats.setpoints_clamped_plunge_speed
    );
    println!(
        "  \"deadman_overrides\": {},",
        r.shield_stats.deadman_overrides
    );
    println!("  \"commands_denied\": {},", r.shield_stats.commands_denied);
    println!("  \"crc_rejected\": {},", r.shield_stats.crc_rejected);
    println!(
        "  \"planner_acks_denied_received\": {},",
        r.planner_acks_denied_received
    );
    println!("  \"latency_us\": {{");
    println!("    \"sample_count\": {},", r.latency_us.sample_count);
    println!("    \"min_us\": {:.3},", r.latency_us.min_us);
    println!("    \"p50_us\": {:.3},", r.latency_us.p50_us);
    println!("    \"p95_us\": {:.3},", r.latency_us.p95_us);
    println!("    \"p99_us\": {:.3},", r.latency_us.p99_us);
    println!("    \"max_us\": {:.3},", r.latency_us.max_us);
    println!("    \"mean_us\": {:.3}", r.latency_us.mean_us);
    println!("  }},");
    println!("  \"elapsed_ms\": {:.3}", r.elapsed_ms);
    println!("}}");

    if !r.passed {
        std::process::exit(1);
    }
}
