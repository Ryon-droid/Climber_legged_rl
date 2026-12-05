#!/usr/bin/env python3
"""Build the training MJCF for the 2R serial proxy from the exported URDF.

The proxy keeps the closed model's base orientation, joint origins and link
inertials, so its world frame and wheel geometry match the closed CAD model at
the standing keyframe.  Only wheel and base geoms can touch the ground; the leg
visual meshes are inert, mirroring the closed model's ``wheels_only`` contact.

Input : assets/climber/climber_proxy.urdf + climber_closed.xml + config
Output: assets/climber/climber_proxy.xml (+ outputs/proxy/proxy_mjcf_report.json)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/robot/proxy_2r.yaml"
DEFAULT_CLOSED = ROOT / "assets/climber/climber_closed.xml"
EXPECTED_TOTAL_MASS = 16.463457

CHILDREN = {
    "base": [("left_link1", "left_link1_joint"), ("right_link1", "right_link1_joint")],
    "left_link1": [("left_link2", "left_link2_joint")],
    "left_link2": [("left_link_3", "left_link_3_joint")],
    "right_link1": [("right_link2", "right_link2_joint")],
    "right_link2": [("right_link_3", "right_link_3_joint")],
}
WHEEL_BODY = {"left_link_3": "left_link 3", "right_link_3": "right_link 3"}


def fmt(values) -> str:
    return " ".join(f"{float(v):.12g}" for v in np.ravel(values))


def rpy_to_quat(rpy) -> np.ndarray:
    roll, pitch, yaw = (float(v) for v in rpy)
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])


def parse_floats(text, fallback="0 0 0"):
    return np.array([float(v) for v in (text or fallback).split()])


def body_name(link: str) -> str:
    return WHEEL_BODY.get(link, link)


def mesh_basename(link: str, collision: bool) -> str:
    return f"{link}_collision.stl" if collision else f"{link}.stl"


def add_mesh(asset, used, filename, mesh_name):
    if mesh_name in used:
        return
    path = (ROOT / "assets/climber/urdf_meshes" / filename).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    # Absolute paths survive the copy into the trainer's model/run directories,
    # matching the repaired CAD model's asset convention.
    ET.SubElement(asset, "mesh", name=mesh_name, file=str(path))
    used.add(mesh_name)


def add_inertial(body, link, urdf_link):
    inertial = urdf_link.find("inertial")
    if inertial is None:
        raise RuntimeError(f"Missing inertial for {link}")
    origin = inertial.find("origin")
    pos = parse_floats(origin.get("xyz") if origin is not None else None)
    quat = rpy_to_quat(parse_floats(origin.get("rpy") if origin is not None else None, "0 0 0"))
    mass = float(inertial.find("mass").get("value"))
    it = inertial.find("inertia")
    diag = np.array([float(it.get(k)) for k in ("ixx", "iyy", "izz")])
    ET.SubElement(body, "inertial", pos=fmt(pos), quat=fmt(quat),
                  mass=f"{mass:.12g}", diaginertia=fmt(diag))
    return mass


def add_geoms(body, link, asset, used):
    if link == "base":
        # The full CAD base mesh exceeds MuJoCo's 200k-face STL limit; the
        # simplified collision shell is used for both display and diagnostics.
        ET.SubElement(body, "geom", name="base_visual", type="mesh",
                      mesh="coll_base", group="0", contype="0", conaffinity="0",
                      rgba="0.72 0.74 0.76 1")
        ET.SubElement(body, "geom", name="base_collision", type="mesh",
                      mesh="coll_base", group="0", contype="0", conaffinity="0",
                      condim="3", friction="0.8 0.005 0.0001")
        add_mesh(asset, used, "base_collision.stl", "coll_base")
    else:
        ET.SubElement(body, "geom", name=f"{body_name(link)}_visual", type="mesh",
                      mesh=f"vis_{link}", group="0", contype="0", conaffinity="0",
                      rgba="0.72 0.74 0.76 1")
        add_mesh(asset, used, mesh_basename(link, False), f"vis_{link}")
    if link in WHEEL_BODY:
        side = "left" if link.startswith("left") else "right"
        ET.SubElement(body, "geom", name=f"{side}_wheel_collision", type="mesh",
                      mesh=f"coll_{link}", group="0", contype="2", conaffinity="1",
                      condim="3", friction="0.8 0.005 0.0001", solref=".01 1")
        add_mesh(asset, used, mesh_basename(link, True), f"coll_{link}")


def add_body(root_body, parent, link, joint_name, urdf, asset, used, nominal):
    joint = urdf["joints"][joint_name]
    origin = joint.find("origin")
    pos = parse_floats(origin.get("xyz") if origin is not None else None)
    quat = rpy_to_quat(parse_floats(origin.get("rpy") if origin is not None else None, "0 0 0"))
    body = ET.SubElement(parent, "body", name=body_name(link), pos=fmt(pos), quat=fmt(quat))
    add_inertial(body, link, urdf["links"][link])
    add_geoms(body, link, asset, used)
    axis = joint.find("axis")
    axis = parse_floats(axis.get("xyz") if axis is not None else None, "0 0 1")
    limit = joint.find("limit")
    if joint_name.endswith("link_3_joint"):
        armature, damping = 0.002, 0.05
        ET.SubElement(body, "joint", name=joint_name, type="hinge", pos="0 0 0",
                      axis=fmt(axis), armature=str(armature), damping=str(damping))
    else:
        armature, damping = (0.004, 0.10) if joint_name.endswith("link1_joint") else (0.0062, 0.20)
        low = float(limit.get("lower")) if limit is not None else -1.5
        high = float(limit.get("upper")) if limit is not None else 1.5
        ET.SubElement(body, "joint", name=joint_name, type="hinge", pos="0 0 0",
                      axis=fmt(axis), limited="true", range=f"{low:.12g} {high:.12g}",
                      armature=str(armature), damping=str(damping))
    for child_link, child_joint in CHILDREN.get(link, []):
        add_body(root_body, body, child_link, child_joint, urdf, asset, used, nominal)


def free_joint(model):
    return next(j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE)


def mesh_lowest_z(model, data, geom_name):
    geom = model.geom(geom_name).id
    mesh = int(model.geom_dataid[geom])
    start = int(model.mesh_vertadr[mesh])
    points = model.mesh_vert[start:start + int(model.mesh_vertnum[mesh])]
    world = points @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
    return float(world[:, 2].min())


def build(config_path: Path) -> dict:
    config_path = Path(config_path).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    proxy = config["proxy"]
    physics = config["physics"]
    urdf_path = ROOT / proxy["urdf"]
    output_path = ROOT / proxy["mjcf"]

    urdf_root = ET.parse(urdf_path).getroot()
    urdf = {
        "links": {link.get("name"): link for link in urdf_root.findall("link")},
        "joints": {joint.get("name"): joint for joint in urdf_root.findall("joint")},
    }
    closed = mujoco.MjModel.from_xml_path(str(DEFAULT_CLOSED))
    closed_data = mujoco.MjData(closed)
    mujoco.mj_resetDataKeyframe(closed, closed_data, 0)
    mujoco.mj_forward(closed, closed_data)
    base_quat = closed_data.qpos[3:7].copy()
    nominal = {name: float(closed_data.qpos[closed.joint(name).qposadr[0]])
               for name in config["control"]["leg_joints"]}

    root = ET.Element("mujoco", model="climber_proxy_2r")
    ET.SubElement(root, "compiler", angle="radian",
                  autolimits="true", balanceinertia="false", boundinertia="0")
    ET.SubElement(root, "option", gravity="0 0 -9.81",
                  timestep=str(physics["timestep"]), integrator="implicitfast",
                  iterations=str(physics["solver_iterations"]), solver="Newton",
                  jacobian="dense")
    asset = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "geom", name="ground", type="plane", size="10 10 0.1",
                  contype="1", conaffinity="2", condim="3",
                  friction=".8 .005 .0001", rgba="0.55 0.6 0.65 1")
    ET.SubElement(world, "light", name="sun", pos="0 0 3", dir="0 0 -1",
                  directional="true")
    base_body = ET.SubElement(world, "body", name="base", pos="0 0 0.2", quat=fmt(base_quat))
    ET.SubElement(base_body, "freejoint", name="floating_base")
    add_inertial(base_body, "base", urdf["links"]["base"])
    used = set()
    add_geoms(base_body, "base", asset, used)
    for link, joint in CHILDREN["base"]:
        add_body(root, base_body, link, joint, urdf, asset, used, nominal)

    actuator = ET.SubElement(root, "actuator")
    control = config["control"]
    for i, name in enumerate(control["leg_joints"] + control["wheel_joints"]):
        limit = control["leg_torque_limit_Nm"] if i < 4 else control["wheel_torque_limit_Nm"]
        ET.SubElement(actuator, "motor", name=f"motor_{i}", joint=name, gear="1",
                      ctrllimited="true", ctrlrange=f"{-limit} {limit}")

    # First pass without keyframe: lift the base so the tire bottoms sit at the
    # configured clearance, exactly like the closed-model builder.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root)
    ET.ElementTree(root).write(output_path, encoding="utf-8", xml_declaration=True)
    model = mujoco.MjModel.from_xml_path(str(output_path))
    data = mujoco.MjData(model)
    free = free_joint(model)
    qadr, dadr = int(model.jnt_qposadr[free]), int(model.jnt_dofadr[free])
    qpos = np.zeros(model.nq)
    qpos[qadr + 3:qadr + 7] = base_quat
    for name, value in nominal.items():
        qpos[int(model.joint(name).qposadr[0])] = value
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    lowest = min(mesh_lowest_z(model, data, f"{side}_wheel_collision")
                 for side in ("left", "right"))
    z = float(physics["reset_clearance_m"] - lowest)
    base_body.set("pos", f"0 0 {z:.12g}")
    qpos[qadr:qadr + 3] = [0.0, 0.0, z]

    keyframe = ET.SubElement(root, "keyframe")
    ET.SubElement(keyframe, "key", name="standing", qpos=" ".join(f"{v:.14g}" for v in qpos))
    ET.indent(root)
    ET.ElementTree(root).write(output_path, encoding="utf-8", xml_declaration=True)

    # Verify the written model end to end.
    model = mujoco.MjModel.from_xml_path(str(output_path))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    names = control["leg_joints"] + control["wheel_joints"]
    if model.nu != 6 or model.neq != 0:
        raise RuntimeError("Proxy must have six motors and no equality constraints")
    if any(model.actuator(i).trnid[0] != model.joint(n).id for i, n in enumerate(names)):
        raise RuntimeError("Proxy actuator order must match the control joint order")
    if abs(float(model.body_mass.sum()) - EXPECTED_TOTAL_MASS) > 1e-5:
        raise RuntimeError(f"Proxy mass {model.body_mass.sum():.9f} != {EXPECTED_TOTAL_MASS}")
    clearance = min(mesh_lowest_z(model, data, f"{side}_wheel_collision")
                    for side in ("left", "right"))
    if abs(clearance - physics["reset_clearance_m"]) > 1e-6:
        raise RuntimeError(f"Tire clearance {clearance:.6f} != {physics['reset_clearance_m']}")
    # The floating proxy at its keyframe must reproduce the closed chain's
    # base-relative wheel-centre positions.
    base_world = data.xpos[model.body("base").id]
    base_closed = closed_data.xpos[closed.body("base").id]
    wheel_error = 0.0
    for side in ("left", "right"):
        proxy_rel = data.xpos[model.body(f"{side}_link 3").id] - base_world
        closed_rel = closed_data.xpos[closed.body(f"{side}_link 3").id] - base_closed
        wheel_error = max(wheel_error, float(np.linalg.norm(proxy_rel - closed_rel)))
    if wheel_error > 1e-6:
        raise RuntimeError(f"Proxy keyframe wheel offset differs by {wheel_error:.3e} m")

    hip = float(np.mean(data.xpos[[model.body(f"{s}_link1").id for s in ("left", "right")], 2]))
    report = dict(
        simulation_only=True,
        generated_utc=datetime.now(timezone.utc).isoformat(),
        config=str(config_path),
        urdf=str(urdf_path),
        model=str(output_path),
        model_sha256=hashlib.sha256(output_path.read_bytes()).hexdigest(),
        mass_kg=float(model.body_mass.sum()),
        nq=int(model.nq), nv=int(model.nv), nu=int(model.nu), neq=int(model.neq),
        keyframe_qpos=qpos.tolist(),
        base_position_m=[0.0, 0.0, z],
        base_quaternion=base_quat.tolist(),
        nominal_joint_rad=nominal,
        tire_clearance_m=clearance,
        hip_height_m=hip,
        wheel_offset_error_vs_closed_m=wheel_error,
        ground_contact="wheels_only",
        armature=dict(hip=0.004, knee=0.0062, wheel=0.002),
        damping=dict(hip=0.10, knee=0.20, wheel=0.05),
    )
    report_path = ROOT / "outputs/proxy/proxy_mjcf_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    print(json.dumps(build(args.config), indent=2))
