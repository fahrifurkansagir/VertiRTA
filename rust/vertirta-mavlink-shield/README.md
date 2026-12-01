# VertiRTA Rust MAVLink v2 Offboard RTA Shield (`rust/vertirta-mavlink-shield/`)

Clean-room **Apache-2.0**, **`#![forbid(unsafe_code)]`**, **zero-external-dependency** Rust implementation of VertiRTA's MAVLink v2 Offboard Run-Time Assurance (RTA) Shield (`tools/mavlink_rta_bridge/`).

## Enforced Safety, Mathematical & Memory-Safety Guarantees

- **`#![forbid(unsafe_code)]` & `0` external crates:** Guaranteed zero buffer overflows, zero dangling pointers, and zero transitive GPL/copyleft supply-chain exposure.
- **Compile-time `FiniteF64` / `Vec3Ned` newtypes (`src/finite.rs`):** Impossible for IEEE-754 `NaN` or `±Inf` wire fields to silently bypass geofence or barrier clamps.
- **Exact Zero-Heap 5-Variable Goldfarb-Idnani CBVF-QP (`src/cbvf_qp.rs`):** Full parity port of `core/rta_companion/src/cbvf_safety_filter.cpp` (`u = [a_N, a_E, a_D, yaw_rate, slack]`, diagonal Hessian `H = diag(1, 1, 2, 1, 1e4)`, active Istanbul LTFJ/Hospital/LTBX + terrain hazards, opposing-gradient clutter inflation `+1.5 m`, `v_cap` braking row, 8-gon horizontal disk, 4 tilt-thrust cone rows, and closed-form `u*_HJ` cone fallback when `min_V < -0.25 m` or infeasible).
- **Strict MAVLink v2 (`0xFD`) Codec (`src/codec.rs`):** Official `common.xml` X.25 `CRC-16/MCRF4XX` + `CRC_EXTRA` validation across 8 flight-critical message IDs; corrupted frames dropped fail-closed.
- **Hard Istanbul Geofences + Fail-Closed Command & Deadman Guards (`src/shield.rs`):** Exact WGS-84 ECEF + EGM2008 bilinear geoid patch (`src/geodesy.rs`), `LTFJ`/`LTBX`/Hospital NFZ walls, `MAV_FRAME_LOCAL_NED` + `FORCE_SET` rejection, airborne/unknown-altitude/`NaN` disarm denial with `COMMAND_ACK (MAV_RESULT_DENIED)`, and 500 ms deadman zero-velocity hover.

## Quickstart

```bash
# Format, clippy (-D warnings), and release unit + live 2,500-packet UDP tests
cargo fmt --manifest-path rust/Cargo.toml --all -- --check
cargo clippy --manifest-path rust/Cargo.toml --workspace --all-targets -- -D warnings
cargo test --manifest-path rust/Cargo.toml --workspace --release

# Run standalone 2,500-packet live UDP loopback adversarial proof
cargo run --manifest-path rust/Cargo.toml --release --bin vertirta-mavlink-shield -- --packets 2500

# Run as a live inline MAVLink v2 UDP proxy in front of PX4 SITL / FCU
cargo run --manifest-path rust/Cargo.toml --release --bin vertirta-mavlink-shield -- \
  --proxy --fcu-listen-port 14540 --offboard-listen-port 14581
```
