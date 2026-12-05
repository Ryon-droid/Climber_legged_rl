#!/usr/bin/env python3
"""Build the six-actuator 2R proxy URDF from the closed CAD model.

The closed Climber leg keeps two actuated hinges that are coaxial at the hip:
link1_joint (front chain) and link_rear_1_joint (rear four-bar).  The rear
four-bar only feeds the knee, so the front chain is exactly a serial chain

    base --(q1)--> link1 --(q2)--> link2 --(wheel)--> wheel

with q2 supplied by the fitted closure map.  This script writes that serial
chain with the CAD joint origins, axes and limits, and merges every passive
rear/spring body into link1 or link2 at the standing keyframe so the total mass
and the standing inertia stay close to the CAD model.

Input : assets/climber/climber_closed.xml, assets/climber/climber_open.urdf
Output: assets/climber/climber_proxy.urdf
"""
from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "assets/climber/climber_closed.xml"
DEFAULT_OPEN_URDF = ROOT / "assets/climber/climber_open.urdf"
DEFAULT_OUT = ROOT / "assets/climber/climber_proxy.urdf"
EXPECTED_TOTAL_MASS = 16.463457

PROXY_LINKS = {
    "base": dict(primary="base", group=["base"]),
    "left_link1": dict(
        primary="left_link1",
        group=["left_link1", "left_link_rear_1", "left_gas_cylinder"],
    ),
    "left_link2": dict(
        primary="left_link2",
        group=[
            "left_link2", "base_linkother2", "left_link_rear3", "left_link_rear4",
            "base_linkother", "left_gas_rod", "left_link_reear2",
        ],
    ),
    "left_link_3": dict(primary="left_link 3", group=["left_link 3"]),
    "right_link1": dict(
        primary="right_link1",
        group=["right_link1", "right_rear_link1", "right_gas_cylinder"],
    ),
    "right_link2": dict(
        primary="right_link2",
        group=[
            "right_link2", "right_other 2_link", "right_rear_link3",
            "right_rear_link 4", "right_other 1_link", "right_gas_rod",
            "right_rear_link2",
        ],
    ),
    "right_link_3": dict(primary="right_link 3", group=["right_link 3"]),
}

PROXY_JOINTS = {
    "left_link1_joint": ("base", "left_link1"),
    "left_link2_joint": ("left_link1", "left_link2"),
    "left_link_3_joint": ("left_link2", "left_link_3"),
    "right_link1_joint": ("base", "right_link1"),
    "right_link2_joint": ("right_link1", "right_link2"),
    "right_link_3_joint": ("right_link2", "right_link_3"),
}


def sanitize(name: str) -> str:
    return name.replace(" ", "_").replace("/", "_")


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def mat_to_rpy(r: np.ndarray) -> tuple[float, float, float]:
    pitch = float(np.arcsin(np.clip(-r[2, 0], -1.0, 1.0)))
    if abs(np.cos(pitch)) > 1e-9:
        roll = float(np.arctan2(r[2, 1], r[2, 2]))
        yaw = float(np.arctan2(r[1, 0], r[0, 0]))
    else:
        roll = 0.0
        yaw = float(np.arctan2(-r[0, 1], r[1, 1]))
    return roll, pitch, yaw


def fmt(values) -> str:
    return " ".join(f"{float(v):.12g}" for v in np.ravel(values))


def merged_inertial(model, data, body_names, primary_name):
    """Mass, COM and inertia of a body group expressed in the primary frame."""
    primary = model.body(primary_name).id
    rotation = data.xmat[primary].reshape(3, 3)
    origin = data.xpos[primary]
    masses = []
    coms = []
    inertias = []
    for name in body_names:
        body = model.body(name).id
        mass = float(model.body_mass[body])
        inertial_rotation = data.ximat[body].reshape(3, 3)
        inertia_world = (
            inertial_rotation @ np.diag(model.body_inertia[body]) @ inertial_rotation.T
        )
        masses.append(mass)
        coms.append(np.asarray(data.xipos[body], dtype=np.float64))
        inertias.append(inertia_world)
    total = float(sum(masses))
    com = sum(m * p for m, p in zip(masses, coms)) / total
    inertia_world = np.zeros((3, 3))
    for mass, point, inertia in zip(masses, coms, inertias):
        r = point - com
        inertia_world += inertia + mass * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
    com_link = rotation.T @ (com - origin)
    inertia_link = rotation.T @ inertia_world @ rotation
    inertia_link = 0.5 * (inertia_link + inertia_link.T)
    values, vectors = np.linalg.eigh(inertia_link)
    if np.linalg.det(vectors) < 0:
        vectors[:, 0] *= -1.0
    return total, com_link, values, mat_to_rpy(vectors)


def copy_visual_meshes(link, name, mesh_dir, output_dir):
    for tag, suffix in (("visual", ""), ("collision", "_collision")):
        source = mesh_dir / f"{name}{suffix}.stl"
        if not source.is_file():
            raise FileNotFoundError(source)
        element = ET.SubElement(link, tag)
        ET.SubElement(element, "origin", xyz="0 0 0", rpy="0 0 0")
        geometry = ET.SubElement(element, "geometry")
        ET.SubElement(
            geometry, "mesh", filename=f"urdf_meshes/{name}{suffix}.stl"
        )
        if tag == "visual":
            material = ET.SubElement(element, "material", name=f"{name}_grey")
            ET.SubElement(material, "color", rgba="0.72 0.74 0.76 1")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--open-urdf", type=Path, default=DEFAULT_OPEN_URDF)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(args.model))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    open_root = ET.parse(args.open_urdf).getroot()
    open_joints = {joint.get("name"): joint for joint in open_root.findall("joint")}
    mesh_dir = args.open_urdf.parent / "urdf_meshes"

    robot = ET.Element("robot", name="climber_proxy")
    robot.append(
        ET.Comment(
            " 2R serial proxy: base -> link1(q1) -> link2(q2=f(q1-q4)) -> wheel. "
            "Passive rear four-bar and gas-spring bodies merged at the standing "
            "keyframe; total mass preserved."
        )
    )
    total_mass = 0.0
    for name, spec in PROXY_LINKS.items():
        link = ET.SubElement(robot, "link", name=name)
        mass, com, inertia, rpy = merged_inertial(
            model, data, spec["group"], spec["primary"]
        )
        total_mass += mass
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "origin", xyz=fmt(com), rpy=fmt(rpy))
        ET.SubElement(inertial, "mass", value=f"{mass:.12g}")
        ET.SubElement(
            inertial,
            "inertia",
            ixx=f"{inertia[0]:.12g}",
            ixy="0",
            ixz="0",
            iyy=f"{inertia[1]:.12g}",
            iyz="0",
            izz=f"{inertia[2]:.12g}",
        )
        copy_visual_meshes(link, sanitize(spec["primary"]), mesh_dir, args.out.parent)

    for joint_name, (parent, child) in PROXY_JOINTS.items():
        source = open_joints[joint_name]
        joint = ET.SubElement(
            robot, "joint", name=joint_name, type=source.get("type", "revolute")
        )
        ET.SubElement(joint, "parent", link=parent)
        ET.SubElement(joint, "child", link=child)
        origin = source.find("origin")
        ET.SubElement(
            joint,
            "origin",
            xyz=origin.get("xyz") if origin is not None else "0 0 0",
            rpy=origin.get("rpy") if origin is not None else "0 0 0",
        )
        axis = source.find("axis")
        ET.SubElement(joint, "axis", xyz=axis.get("xyz") if axis is not None else "0 0 1")
        limit = source.find("limit")
        if limit is not None:
            ET.SubElement(
                joint,
                "limit",
                lower=limit.get("lower", "0"),
                upper=limit.get("upper", "0"),
                effort=limit.get("effort", "80"),
                velocity=limit.get("velocity", "20"),
            )
        ET.SubElement(joint, "dynamics", damping="0.05", friction="0")

    if abs(total_mass - EXPECTED_TOTAL_MASS) > 1e-5:
        raise RuntimeError(f"Merged mass {total_mass:.9f} != {EXPECTED_TOTAL_MASS}")

    ET.indent(robot)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(robot).write(args.out, encoding="utf-8", xml_declaration=True)
    print(f"total mass {total_mass:.9f} kg")
    for name, spec in PROXY_LINKS.items():
        mass, com, inertia, rpy = merged_inertial(
            model, data, spec["group"], spec["primary"]
        )
        print(
            f"{name:14s} mass {mass:8.5f}  com {fmt(com)}  inertia {fmt(inertia)}  rpy {fmt(rpy)}"
        )
    print(f"WROTE {args.out}")


if __name__ == "__main__":
    main()
