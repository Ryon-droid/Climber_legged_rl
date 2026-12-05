#!/usr/bin/env python3
"""Generate C assets for the dual-policy reference controller.

Inputs are the exported deployment contracts and actor weights; no training
code, MuJoCo model or network access is required. Run with the same Python
environment that produced the exports (numpy is the only dependency).

    python generate_assets.py \
        --motion-weights assets/motion_weights.npz \
        --motion-interface assets/motion_interface.json \
        --getup-weights assets/getup_weights.npz \
        --getup-interface assets/getup_interface.json \
        --output generated/deployment_assets.c \
        --header generated/deployment_assets.h

The centre folded pose is used for the GETUP guided reference. Its table is
what the firmware replays; regenerate the assets whenever the model or the
pose bank changes.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def fmt(value):
    text = format(float(value), ".9g")
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"
    if "e" in text or "E" in text:
        mantissa, exponent = text.split("e")
        if "." not in mantissa:
            mantissa += ".0"
        text = mantissa + "e" + exponent
    return text + "f"


def emit_array(name, values, per_line=6, static=True):
    prefix = "static const float " if static else "const float "
    lines = [prefix + name + "[] = {"]
    row = []
    for value in values:
        row.append(fmt(value))
        if len(row) == per_line:
            lines.append("    " + ", ".join(row) + ",")
            row = []
    if row:
        lines.append("    " + ", ".join(row) + ",")
    lines.append("};")
    return "\n".join(lines)


def dense_layers(npz, structure, key_prefix, name_prefix):
    blocks = []
    dense = []
    for index, (kind, wshape, bshape) in enumerate(structure):
        if kind != "linear":
            continue
        weight = np.asarray(npz[f"{key_prefix}_{index}_linear_W"], dtype=np.float32)
        bias = np.asarray(npz[f"{key_prefix}_{index}_linear_b"], dtype=np.float32)
        assert weight.shape == (wshape[0], wshape[1]), (key_prefix, index, weight.shape)
        assert bias.shape == (bshape[0],), (key_prefix, index, bias.shape)
        w_name = f"{name_prefix}_{index}_linear_W"
        b_name = f"{name_prefix}_{index}_linear_b"
        blocks.append(emit_array(w_name, weight.reshape(-1)))
        blocks.append(emit_array(b_name, bias.reshape(-1)))
        dense.append((w_name, b_name, int(weight.shape[1]), int(weight.shape[0])))
    return blocks, dense


def dense_table(name, dense):
    lines = [f"static const dpc_dense_t {name}[] = {{"]
    for w_name, b_name, in_dim, out_dim in dense:
        lines.append(f"    {{ {w_name}, {b_name}, {in_dim}, {out_dim} }},")
    lines.append("};")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-weights", type=Path, required=True)
    parser.add_argument("--motion-interface", type=Path, required=True)
    parser.add_argument("--getup-weights", type=Path, required=True)
    parser.add_argument("--getup-interface", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--header", type=Path, required=True)
    parser.add_argument("--fall-tilt-rad", type=float, default=0.9)
    parser.add_argument("--fall-hold-s", type=float, default=0.3)
    parser.add_argument("--fall-leg-length-m", type=float, default=0.25)
    parser.add_argument("--settle-tilt-rad", type=float, default=0.3)
    parser.add_argument("--settle-leg-length-m", type=float, default=0.02)
    parser.add_argument("--wheel-slew-limit", type=float, default=0.05)
    parser.add_argument("--getup-reference-offset-s", type=float, default=0.0)
    args = parser.parse_args()

    motion_iface = json.loads(args.motion_interface.read_text())
    getup_iface = json.loads(args.getup_interface.read_text())
    motion = np.load(args.motion_weights)
    getup = np.load(args.getup_weights)

    motion_structure = json.loads(str(motion["structure"]))
    motion_residual_structure = json.loads(str(motion["residual_structure"]))
    getup_structure = json.loads(str(getup["structure"]))
    motion_limit = float(motion["residual_limit"])
    getup_limit = float(getup["residual_limit"])

    motion_blocks, motion_dense = dense_layers(
        motion, motion_structure, "layer", "motion_layer")
    motion_res_blocks, motion_res_dense = dense_layers(
        motion, motion_residual_structure, "residual_layer", "motion_residual_layer")
    getup_blocks, getup_dense = dense_layers(getup, getup_structure, "layer", "getup_layer")

    schedule = getup_iface["getup_reference_schedule"]
    envelope = schedule["policy_control"]
    dynamic = schedule["dynamic_control"]
    gains = getup_iface["control_gains"]
    nominal = getup_iface["nominal_leg_q_rad"]
    limits = [getup_iface["leg_joint_limits_rad"][name]
              for name in getup_iface["action_order"][:4]]
    poses = getup_iface["folded_pose_bank"]["poses"]
    pose_index = len(poses) // 2
    pose = poses[pose_index]
    progress = [float(v) for v in pose["rise_reference_progress"]]
    leg_q = [float(v) for v in np.asarray(pose["rise_leg_references_rad"]).reshape(-1)]
    assert len(leg_q) == 4 * len(progress)
    assert all(progress[i] <= progress[i + 1] for i in range(len(progress) - 1))
    assert abs(progress[-1] - 1.0) < 1e-9

    params = {
        "control_period_s": getup_iface["control_period_s"],
        "chassis_axes": getup_iface["chassis_axes_in_base"],
        "nominal_leg_q_rad": nominal,
        "leg_low_rad": [row[0] for row in limits],
        "leg_high_rad": [row[1] for row in limits],
        "leg_action_scale_rad": getup_iface["leg_action_scale_rad"],
        "wheel_action_scale_rad_s": getup_iface["wheel_action_scale_rad_s"],
        "wheel_action_sign": getup_iface["wheel_action_sign"],
        "leg_kp": gains["leg_kp"],
        "leg_kd": gains["leg_kd"],
        "wheel_kv": gains["wheel_kv"],
        "leg_torque_limit_nm": gains["leg_torque_limit_Nm"],
        "wheel_torque_limit_nm": gains["wheel_torque_limit_Nm"],
        "leg_speed_limit_rad_s": gains["leg_speed_limit_rad_s"],
        "wheel_speed_limit_rad_s": gains["wheel_speed_limit_rad_s"],
        "rise_leg_kp": gains["leg_kp"],
        "rise_leg_kd": gains["leg_kd"],
        "standing_leg_kp": envelope["standing_leg_kp"],
        "standing_leg_kd": envelope["standing_leg_kd"],
        "getup_peak_torque_limit_nm": gains["leg_torque_limit_Nm"],
        "getup_rated_torque_limit_nm": envelope["rated_torque_Nm"],
        "getup_peak_window_s": envelope["peak_window_seconds"],
        "getup_rise_gain_s": envelope["rise_gain_seconds"],
        "getup_leg_target_scale_rad": dynamic["incremental_target_scale_rad"],
        "getup_phase_seconds": envelope["phase_seconds"],
        "getup_rise_seconds": schedule["rise_seconds"],
        "getup_settle_seconds": schedule["settle_seconds"],
        "getup_deadline_seconds": schedule["deadline_seconds"],
        "getup_reference_offset_s": args.getup_reference_offset_s,
        "target_leg_length_m": getup_iface["target_virtual_leg_length_m"],
        "target_hip_height_m": getup_iface["target_hip_height_m"],
        "fall_tilt_rad": args.fall_tilt_rad,
        "fall_hold_s": args.fall_hold_s,
        "fall_leg_length_m": args.fall_leg_length_m,
        "settle_tilt_rad": args.settle_tilt_rad,
        "settle_leg_length_m": args.settle_leg_length_m,
        "wheel_slew_limit": args.wheel_slew_limit,
    }
    if abs(motion_limit) <= 0.0:
        raise SystemExit("Motion weights have no yaw residual branch")
    if abs(getup_limit) > 0.0:
        raise SystemExit("Get-up actor unexpectedly carries a residual branch")
    if motion_iface["model_sha256"] != getup_iface["model_sha256"]:
        raise SystemExit("Motion and get-up actors were exported against different XML models")
    if motion_iface["control_period_s"] != getup_iface["control_period_s"]:
        raise SystemExit("Actors use different control periods")

    provenance = (
        "motion_checkpoint={}; getup_checkpoint={}; model={}; pose_index={} "
        "rearward={:.6f} m; generated_by=generate_assets.py"
    ).format(motion_iface["checkpoint_sha256"], getup_iface["checkpoint_sha256"],
             getup_iface["model_sha256"], pose_index, pose["rearward_offset_m"])

    header = f"""/* Generated by generate_assets.py. Do not edit. */
#ifndef DPC_GENERATED_ASSETS_H
#define DPC_GENERATED_ASSETS_H

#include "../dual_policy_controller.h"

extern const char dpc_assets_provenance[];

#endif
"""

    lines = ["/* Generated by generate_assets.py. Do not edit. */",
             '#include "deployment_assets.h"', ""]
    lines.extend(motion_blocks)
    lines.append("")
    lines.extend(motion_res_blocks)
    lines.append("")
    lines.append(dense_table("dpc_motion_parent_layers", motion_dense))
    lines.append(dense_table("dpc_motion_residual_layers", motion_res_dense))
    lines.append("")
    lines.extend(getup_blocks)
    lines.append("")
    lines.append(dense_table("dpc_getup_layers", getup_dense))
    lines.append("")
    lines.append(emit_array("dpc_getup_progress", progress, static=False))
    lines.append(emit_array("dpc_getup_leg_q", leg_q, static=False))
    lines.append("")
    lines.append("const dpc_reference_t dpc_getup_reference = {")
    lines.append("    dpc_getup_progress, dpc_getup_leg_q, %d" % len(progress))
    lines.append("};")
    lines.append("")
    lines.append("const dpc_actor_t dpc_motion_actor = {")
    lines.append("    { %d, dpc_motion_parent_layers }," % len(motion_dense))
    lines.append("    dpc_motion_residual_layers, %d, %s" % (len(motion_res_dense), fmt(motion_limit)))
    lines.append("};")
    lines.append("")
    lines.append("const dpc_actor_t dpc_getup_actor = {")
    lines.append("    { %d, dpc_getup_layers }, 0, 0, 0.0f" % len(getup_dense))
    lines.append("};")
    lines.append("")
    lines.append("const dpc_params_t dpc_default_params = {")
    for key, value in params.items():
        if isinstance(value, list):
            if value and isinstance(value[0], list):
                text = "{ " + ", ".join("{" + ", ".join(fmt(v) for v in row) + "}"
                                        for row in value) + " }"
                lines.append(f"    .{key} = {text},")
            else:
                lines.append(f"    .{key} = {{ {', '.join(fmt(v) for v in value)} }},")
        elif isinstance(value, (int, float)):
            lines.append(f"    .{key} = {fmt(value)},")
        else:
            raise TypeError(key)
    lines.append("};")
    lines.append("")
    lines.append('const char dpc_assets_provenance[] = "%s";' % provenance)
    lines.append("")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.header.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines))
    args.header.write_text(header)
    print("wrote", args.output, len(lines), "lines")
    print("provenance:", provenance)
    print("motion layers", len(motion_dense), "residual", len(motion_res_dense),
          "getup layers", len(getup_dense), "pose", pose_index, "ref points", len(progress))


if __name__ == "__main__":
    main()
