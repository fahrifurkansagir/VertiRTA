# VertiRTA Rust Forensics Verifier (`rust/vertirta-forensics-verifier/`)

Clean-room **Apache-2.0**, **`#![forbid(unsafe_code)]`**, **zero-external-dependency** Rust verifier for VertiRTA's regulatory flight-data recorder & accident-investigation pipeline (`core/forensics/`):

1. **Frozen `VRTA0001` Binary Recorder Verifier (`src/vrta_binary.rs`):** Bounds-checked little-endian parsing and RFC 3720 Castagnoli CRC-32C (`0x82F63B78`) verification of frozen `128 B` `VrtaFileHeader` + `N * 256 B` `VrtaFrame100Hz` binary frames (zero `unsafe` / zero raw `memcpy` UB).
2. **Pure-Rust FIPS 180-4 SHA-256/SHA-512 + RFC 2104 HMAC-SHA256 + RFC 8032 Ed25519 (`src/crypto.rs`):** Independently verifies `LIBSODIUM_ED25519` detached signatures (with strict canonical $S < L$ and canonical curve point checks) and deterministic `SIM_SHA256_TEST_SIGNER` HMAC chains — zero external crates, zero GPL risk.
3. **EUROCAE ED-155A `.vrta_events.jsonl` Sidecar Chain & Frame Join (`src/sidecar.rs`):** Strict flat-JSON parser, canonical payload re-hashing, monotonic `(seq, t_sim_us)` enforcement, hash-chain continuity, and exact `(seq, t_sim_us)` join against verified `.vrta` frames.
4. **CDR (EU) 2020/2034 ERCS + Zero-Digit Narrative Grounding + Article 16 PII Redaction (`src/ercs_grounding.rs`):** Exact parity with `core/forensics/src/ercs_scorer.cpp` & `narrative_grounding.cpp` (`SCF-NP` lock, Barrier #8 = `0` on high-energy KRAs, `DRAFT_INCIDENT_ONLY` statutory lock, zero raw digits outside allowlisted `{{SLOT}}` placeholders).

## Quickstart

```bash
# Lint & run unit + RFC 8032 Ed25519 tests across the Rust workspace
cargo clippy --manifest-path rust/Cargo.toml --workspace --all-targets -- -D warnings
cargo test --manifest-path rust/Cargo.toml --workspace --release

# Verify a real C++-generated .vrta binary recorder file (+ optional Ed25519 sidecar)
cargo run --manifest-path rust/Cargo.toml --release --bin vertirta-forensics-verifier -- \
  --vrta tests/fixtures/corridor_faults.vrta
```
