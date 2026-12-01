# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the clean-room MAVLink v2 wire codec in run_px4_gazebo_live_rta_proof.py."""

from __future__ import annotations

import struct

from scripts.realworld.run_px4_gazebo_live_rta_proof import (
    MAV_CMD_COMPONENT_ARM_DISARM,
    MAV_FRAME_LOCAL_NED,
    MSG_COMMAND_LONG,
    MSG_HEARTBEAT,
    MSG_SET_POSITION_TARGET_LOCAL_NED,
    TYPE_MASK_VELOCITY_ONLY,
    decode_mavlink_frames,
    make_command_long,
    make_heartbeat,
    make_setpoint_local_ned,
    zero_pad,
)


def test_mavlink_v2_codec_roundtrip_and_multi_frame_unpack_with_crc_guard() -> None:
    hb = make_heartbeat(seq=1)
    cmd = make_command_long(seq=2, command=MAV_CMD_COMPONENT_ARM_DISARM, p1=1.0, p2=0.0)
    sp = make_setpoint_local_ned(
        seq=3,
        time_boot_ms=12345,
        x=10.0,
        y=-20.0,
        z=-30.0,
        vx=5.0,
        vy=-2.0,
        vz=-1.0,
        type_mask=TYPE_MASK_VELOCITY_ONLY,
    )

    # Bundled multi-frame UDP datagram must unpack all 3 frames cleanly
    frames = decode_mavlink_frames(hb + cmd + sp)
    assert [f[0] for f in frames] == [
        MSG_HEARTBEAT,
        MSG_COMMAND_LONG,
        MSG_SET_POSITION_TARGET_LOCAL_NED,
    ]

    # Decode SET_POSITION_TARGET_LOCAL_NED fields
    sp_payload = zero_pad(frames[2][3], 53)
    t_ms, x, y, z, vx, vy, vz = struct.unpack_from("<Iffffff", sp_payload, 0)
    tmask, tsys, tcomp, cframe = struct.unpack_from("<HBBB", sp_payload, 48)
    assert t_ms == 12345
    assert abs(vx - 5.0) < 1e-6 and abs(vz - (-1.0)) < 1e-6
    assert tmask == TYPE_MASK_VELOCITY_ONLY
    assert tsys == 1 and tcomp == 1 and cframe == MAV_FRAME_LOCAL_NED

    # Single-bit corruption in CRC must be dropped fail-closed
    bad_cmd = bytearray(cmd)
    bad_cmd[-1] ^= 0x5A
    assert decode_mavlink_frames(bytes(bad_cmd)) == []
