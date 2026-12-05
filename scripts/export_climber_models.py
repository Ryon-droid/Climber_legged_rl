#!/usr/bin/env python3
"""Export the Climber CAD training model as a portable URDF/MJCF asset pair.

Input : outputs/mujoco_runs/<run>/robot_experiment.xml (six closures, six motors)
Output: assets/climber/
        climber_closed.xml   closed-chain MJCF (6 equality + 2 gas springs)
        climber_open.urdf    open-chain URDF (full kinematic tree, no equality)
        meshes/*.stl         per-part CAD meshes used by the closed MJCF
        urdf_meshes/*.stl    one merged mesh per link used by the URDF
        README.md            asset contract and usage notes
"""
from __future__ import annotations

import argparse
import json
import shutil
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "outputs/mujoco_runs/speed_06_20261205_162853/robot_experiment.xml"
DEFAULT_MESHES = ROOT / "sim2sim/climber_mjcf/meshes"
DEFAULT_OUT = ROOT / "assets/climber"
SPRING_FORCE_N = 450.0

ACTIVE_LEG_JOINTS = (
    "left_link1_joint",
    "left_link_rear_1_joint",
    "right_link1_joint",
    "right_rear_link1_joint",
)
WHEEL_JOINTS = ("left_link 3_joint", "right_link 3_joint")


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


def read_binary_stl(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    if raw[:5] == b"solid":
        raise ValueError(f"ASCII STL is not supported: {path}")
    count = struct.unpack_from("<I", raw, 80)[0]
    expected = 84 + 50 * count
    if len(raw) != expected:
        raise ValueError(f"Malformed binary STL {path}: {len(raw)} != {expected}")
    record = np.dtype([("normal", "<3f4"), ("vertices", "<9f4"), ("attr", "<u2")])
    triangles = np.frombuffer(raw, dtype=record, count=count, offset=84)["vertices"]
    return triangles.reshape(-1, 3, 3).astype(np.float64)


def write_binary_stl(path: Path, triangles: np.ndarray, header: str) -> None:
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    normal = np.divide(normal, length, out=np.zeros_like(normal), where=length > 0)
    record = np.zeros(
        len(triangles), dtype=[("normal", "<3f4"), ("vertices", "<9f4"), ("attr", "<u2")]
    )
    record["normal"] = normal
    record["vertices"] = triangles.reshape(-1, 9)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(header.encode("ascii")[:80].ljust(80, b" "))
        handle.write(struct.pack("<I", len(triangles)))
        handle.write(record.tobytes())


def convex_hull_triangles(triangles: np.ndarray) -> np.ndarray:
    """PyBullet/PhysX use convex hulls for articulated collision meshes anyway."""
    points = np.unique(triangles.reshape(-1, 3), axis=0)
    hull = ConvexHull(points)
    faces = points[hull.simplices]
    centre = points.mean(axis=0)
    normal = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    flip = np.einsum("ij,ij->i", normal, faces.mean(axis=1) - centre) < 0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    return faces


def body_mesh_geoms(model: mujoco.MjModel, body_id: int) -> list[int]:
    start = int(model.body_geomadr[body_id])
    count = int(model.body_geomnum[body_id])
    return [
        geom
        for geom in range(start, start + count)
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
    ]


def merged_body_triangles(model: mujoco.MjModel, geoms: list[int]) -> np.ndarray:
    chunks = []
    for geom in geoms:
        mesh_id = int(model.geom_dataid[geom])
        start = int(model.mesh_vertadr[mesh_id])
        count = int(model.mesh_vertnum[mesh_id])
        vertices = model.mesh_vert[start:start + count].astype(np.float64)
        face_start = int(model.mesh_faceadr[mesh_id])
        face_count = int(model.mesh_facenum[mesh_id])
        faces = model.mesh_face[face_start:face_start + face_count]
        triangles = vertices[faces]
        rotation = quat_to_mat(model.geom_quat[geom])
        chunks.append(triangles @ rotation.T + model.geom_pos[geom])
    if not chunks:
        raise ValueError("Body has no mesh geometry")
    return np.concatenate(chunks, axis=0)


def load_source_model(source: Path) -> tuple[mujoco.MjModel, ET.Element]:
    """Load the training XML even though its mesh paths point at the build host."""
    root = ET.parse(source).getroot()
    for mesh in root.findall("./asset/mesh"):
        mesh.set("file", str(DEFAULT_MESHES / Path(mesh.get("file")).name))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    return model, root


def copy_referenced_meshes(source_root: ET.Element, mesh_dir: Path, destination: Path) -> int:
    destination.mkdir(parents=True, exist_ok=True)
    copied = 0
    for mesh in source_root.findall("./asset/mesh"):
        name = Path(mesh.get("file")).name
        source = mesh_dir / name
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copyfile(source, destination / name)
        mesh.set("file", name)
        copied += 1
    compiler = source_root.find("compiler")
    compiler.set("meshdir", destination.name)
    return copied


def add_gas_spring_actuators(root: ET.Element) -> None:
    actuators = root.find("actuator")
    if actuators is None:
        raise ValueError("Source model has no actuator block")
    for side in ("left", "right"):
        ET.SubElement(
            actuators,
            "general",
            name=f"gas_spring_{side}",
            joint=f"{side}_gas_slide_joint",
            dyntype="none",
            gaintype="fixed",
            gainprm="0",
            biastype="affine",
            biasprm=f"{SPRING_FORCE_N:g} 0 0",
        )


def write_closed_mjcf(source_root: ET.Element, out_dir: Path, provenance: str) -> Path:
    root = ET.fromstring(ET.tostring(source_root))
    copied = copy_referenced_meshes(root, DEFAULT_MESHES, out_dir / "meshes")
    add_gas_spring_actuators(root)
    root.insert(0, ET.Comment(f" {provenance} | gas springs {SPRING_FORCE_N:g} N | {copied} meshes "))
    path = out_dir / "climber_closed.xml"
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


def build_urdf(model: mujoco.MjModel, out_dir: Path, provenance: str) -> tuple[Path, dict]:
    base_id = int(model.body("base").id)
    link_name = {i: sanitize(model.body(i).name) for i in range(1, model.nbody)}
    # The CAD exporter also dumps every leg part into the base body. Drop those
    # duplicates so the base link only carries the chassis.
    non_base_meshes = set()
    for body in range(1, model.nbody):
        if body == base_id:
            continue
        for geom in body_mesh_geoms(model, body):
            non_base_meshes.add(int(model.geom_dataid[geom]))

    robot = ET.Element("robot", name="climber")
    robot.append(ET.Comment(f" {provenance} "))
    mesh_dir = out_dir / "urdf_meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    merged_stats = {}

    for body in range(1, model.nbody):
        name = link_name[body]
        link = ET.SubElement(robot, "link", name=name)
        inertial = ET.SubElement(link, "inertial")
        rotation = quat_to_mat(model.body_iquat[body])
        inertia = rotation @ np.diag(model.body_inertia[body]) @ rotation.T
        ET.SubElement(
            inertial,
            "origin",
            xyz=fmt(model.body_ipos[body]),
            rpy=fmt(mat_to_rpy(rotation)),
        )
        ET.SubElement(inertial, "mass", value=f"{float(model.body_mass[body]):.12g}")
        ET.SubElement(
            inertial,
            "inertia",
            ixx=f"{inertia[0, 0]:.12g}",
            ixy=f"{inertia[0, 1]:.12g}",
            ixz=f"{inertia[0, 2]:.12g}",
            iyy=f"{inertia[1, 1]:.12g}",
            iyz=f"{inertia[1, 2]:.12g}",
            izz=f"{inertia[2, 2]:.12g}",
        )
        geoms = body_mesh_geoms(model, body)
        if body == base_id:
            geoms = [g for g in geoms if int(model.geom_dataid[g]) not in non_base_meshes]
        triangles = merged_body_triangles(model, geoms)
        write_binary_stl(
            mesh_dir / f"{name}.stl",
            triangles,
            f"Climber link {name} merged from {len(geoms)} CAD parts",
        )
        hull = convex_hull_triangles(triangles)
        write_binary_stl(
            mesh_dir / f"{name}_collision.stl",
            hull,
            f"Climber link {name} convex hull",
        )
        for tag in ("visual", "collision"):
            element = ET.SubElement(link, tag)
            ET.SubElement(element, "origin", xyz="0 0 0", rpy="0 0 0")
            geometry = ET.SubElement(element, "geometry")
            mesh_name = name if tag == "visual" else f"{name}_collision"
            ET.SubElement(geometry, "mesh", filename=f"urdf_meshes/{mesh_name}.stl")
            if tag == "visual":
                material = ET.SubElement(element, "material", name=f"{name}_grey")
                ET.SubElement(material, "color", rgba="0.72 0.74 0.78 1")
        merged_stats[name] = {
            "cad_parts": len(geoms),
            "triangles": int(len(triangles)),
            "collision_hull_faces": int(len(hull)),
        }

    for body in range(1, model.nbody):
        if body == base_id:
            continue
        if int(model.body_jntnum[body]) != 1:
            raise ValueError(f"Body {model.body(body).name} must own exactly one joint")
        joint_id = int(model.body_jntadr[body])
        joint_name = sanitize(model.joint(joint_id).name)
        if np.linalg.norm(model.jnt_pos[joint_id]) > 1e-9:
            raise ValueError("URDF export assumes joint anchors at the child body origin")
        joint_type = model.jnt_type[joint_id]
        if joint_type == mujoco.mjtJoint.mjJNT_HINGE:
            tag = "revolute" if model.jnt_limited[joint_id] else "continuous"
        elif joint_type == mujoco.mjtJoint.mjJNT_SLIDE:
            tag = "prismatic"
        else:
            raise ValueError(f"Unsupported joint type for {joint_name}")
        joint = ET.SubElement(robot, "joint", name=joint_name, type=tag)
        ET.SubElement(
            joint,
            "origin",
            xyz=fmt(model.body_pos[body]),
            rpy=fmt(mat_to_rpy(quat_to_mat(model.body_quat[body]))),
        )
        ET.SubElement(joint, "parent", link=link_name[int(model.body_parentid[body])])
        ET.SubElement(joint, "child", link=link_name[body])
        ET.SubElement(joint, "axis", xyz=fmt(model.jnt_axis[joint_id]))
        ET.SubElement(joint, "dynamics", damping=f"{float(model.dof_damping[model.jnt_dofadr[joint_id]]):.12g}", friction="0")
        if tag != "continuous":
            lower, upper = model.jnt_range[joint_id]
            if tag == "prismatic":
                effort = SPRING_FORCE_N
                velocity = 1.0
            elif sanitize(model.joint(joint_id).name) in [sanitize(n) for n in WHEEL_JOINTS]:
                effort = 4.9
                velocity = 100.0
            else:
                effort = 40.0
                velocity = 100.0
            ET.SubElement(
                joint,
                "limit",
                lower=f"{float(lower):.12g}",
                upper=f"{float(upper):.12g}",
                effort=f"{effort:g}",
                velocity=f"{velocity:g}",
            )
        elif sanitize(model.joint(joint_id).name) in [sanitize(n) for n in WHEEL_JOINTS]:
            ET.SubElement(joint, "limit", effort="4.9", velocity="100")

    path = out_dir / "climber_open.urdf"
    ET.indent(robot)
    ET.ElementTree(robot).write(path, encoding="utf-8", xml_declaration=True)
    return path, merged_stats


def urdf_forward_kinematics(urdf: ET.Element, qpos: dict[str, float], base_pose: np.ndarray):
    links = {link.get("name"): link for link in urdf.findall("link")}
    children = {joint.find("child").get("link"): joint for joint in urdf.findall("joint")}
    parents = {}
    for child, joint in children.items():
        parents[child] = joint.find("parent").get("link")
    transforms = {}

    def local(joint):
        origin = joint.find("origin")
        xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
        rotation = (
            np.array(
                [
                    [1, 0, 0],
                    [0, np.cos(rpy[0]), -np.sin(rpy[0])],
                    [0, np.sin(rpy[0]), np.cos(rpy[0])],
                ]
            )
            @ np.array(
                [
                    [np.cos(rpy[1]), 0, np.sin(rpy[1])],
                    [0, 1, 0],
                    [-np.sin(rpy[1]), 0, np.cos(rpy[1])],
                ]
            )
            @ np.array(
                [
                    [np.cos(rpy[2]), -np.sin(rpy[2]), 0],
                    [np.sin(rpy[2]), np.cos(rpy[2]), 0],
                    [0, 0, 1],
                ]
            )
        )
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = xyz
        axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
        axis = axis / np.linalg.norm(axis)
        angle = qpos.get(joint.get("name"), 0.0)
        motion = np.eye(4)
        if joint.get("type") == "prismatic":
            motion[:3, 3] = axis * angle
        else:
            cross = np.array(
                [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
            )
            motion[:3, :3] = np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross
        return transform @ motion

    def world(link):
        if link in transforms:
            return transforms[link]
        if link not in children:
            transforms[link] = base_pose
        else:
            transforms[link] = world(parents[link]) @ local(children[link])
        return transforms[link]

    return {link: world(link) for link in links}


def verify(model: mujoco.MjModel, closed_path: Path, urdf_path: Path, source_mass: float):
    closed = mujoco.MjModel.from_xml_path(str(closed_path))
    data = mujoco.MjData(closed)
    mujoco.mj_resetDataKeyframe(closed, data, 0)
    mujoco.mj_forward(closed, data)
    closure_error = 0.0
    for equality in range(closed.neq):
        if closed.eq_type[equality] != mujoco.mjtEq.mjEQ_CONNECT:
            raise ValueError("Expected only connect equalities")
        site1 = int(closed.eq_obj1id[equality])
        site2 = int(closed.eq_obj2id[equality])
        closure_error = max(
            closure_error, float(np.linalg.norm(data.site_xpos[site1] - data.site_xpos[site2]))
        )
    spring_force = [
        float(data.qfrc_actuator[int(closed.joint(f"{side}_gas_slide_joint").dofadr[0])])
        for side in ("left", "right")
    ]

    # The exported closed model must reproduce the training model exactly.
    source_data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, source_data, 0)
    leg_names = list(ACTIVE_LEG_JOINTS)
    qi = [int(model.joint(name).qposadr[0]) for name in leg_names]
    vi = [int(model.joint(name).dofadr[0]) for name in leg_names]
    slides = [int(model.joint(f"{side}_gas_slide_joint").dofadr[0]) for side in ("left", "right")]
    target = source_data.qpos[qi].copy()
    trajectory_error = 0.0
    for _ in range(200):
        torque = 80.0 * (target - source_data.qpos[qi]) - 2.0 * source_data.qvel[vi]
        source_data.ctrl[:] = np.r_[torque, 0.0, 0.0]
        source_data.qfrc_applied[:] = 0.0
        source_data.qfrc_applied[slides] = SPRING_FORCE_N
        data.ctrl[:6] = np.r_[torque, 0.0, 0.0]
        data.qfrc_applied[:] = 0.0
        mujoco.mj_step(model, source_data)
        mujoco.mj_step(closed, data)
        trajectory_error = max(
            trajectory_error,
            float(np.max(np.abs(source_data.qpos - data.qpos))),
            float(np.max(np.abs(source_data.qvel - data.qvel))),
        )
    mujoco.mj_forward(closed, data)

    urdf_root = ET.parse(urdf_path).getroot()
    links = urdf_root.findall("link")
    joints = urdf_root.findall("joint")
    urdf_mass = sum(float(link.find("inertial/mass").get("value")) for link in links)
    missing_meshes = [
        filename.get("filename")
        for filename in urdf_root.findall(".//geometry/mesh")
        if not (urdf_path.parent / filename.get("filename")).is_file()
    ]

    joint_qpos = {}
    for joint_id in range(closed.njnt):
        name = closed.joint(joint_id).name
        if closed.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        joint_qpos[sanitize(name)] = float(data.qpos[closed.jnt_qposadr[joint_id]])
    free_joint = next(
        j for j in range(closed.njnt)
        if closed.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
    )
    free_adr = int(closed.jnt_qposadr[free_joint])
    base_pose = np.eye(4)
    base_pose[:3, :3] = quat_to_mat(np.asarray(data.qpos[free_adr + 3:free_adr + 7]))
    base_pose[:3, 3] = data.qpos[free_adr:free_adr + 3]
    fk = urdf_forward_kinematics(urdf_root, joint_qpos, base_pose)
    position_error = 0.0
    rotation_error = 0.0
    for body in range(1, closed.nbody):
        transform = fk[sanitize(closed.body(body).name)]
        position_error = max(
            position_error, float(np.linalg.norm(transform[:3, 3] - data.xpos[body]))
        )
        rotation_error = max(
            rotation_error,
            float(np.max(np.abs(transform[:3, :3] - data.xmat[body].reshape(3, 3)))),
        )

    report = {
        "source_model": str(SOURCE_REPORT["path"]),
        "closed_mjcf": {
            "bodies": int(closed.nbody),
            "joints": int(closed.njnt),
            "equalities": int(closed.neq),
            "actuators": int(closed.nu),
            "motors": 6,
            "gas_springs": 2,
            "mass_kg": round(float(closed.body_mass.sum()), 6),
            "keyframe_max_closure_error_m": closure_error,
            "gas_spring_force_N": spring_force,
            "source_equivalence_0p2s_max_qpos_qvel_error": trajectory_error,
        },
        "open_urdf": {
            "links": len(links),
            "joints": len(joints),
            "mass_kg": round(urdf_mass, 6),
            "missing_meshes": missing_meshes,
        },
        "urdf_vs_mjcf_at_keyframe": {
            "max_position_error_m": position_error,
            "max_rotation_matrix_error": rotation_error,
        },
    }
    if abs(closed.body_mass.sum() - source_mass) > 1e-6:
        raise AssertionError("Closed model mass changed")
    if abs(urdf_mass - source_mass) > 1e-6:
        raise AssertionError("URDF mass does not match the source model")
    if missing_meshes:
        raise AssertionError("URDF references missing meshes")
    if closure_error > 1e-4:
        raise AssertionError(f"Keyframe closure error {closure_error} m")
    if max(abs(f - SPRING_FORCE_N) for f in spring_force) > 1e-6:
        raise AssertionError("Gas spring force was not applied")
    if trajectory_error > 1e-9:
        raise AssertionError("Exported closed model diverges from the training model")
    if position_error > 1e-6 or rotation_error > 1e-6:
        raise AssertionError("URDF forward kinematics does not match the MJCF tree")
    return report


def write_readme(out_dir: Path, report: dict, merged_stats: dict) -> Path:
    text = f"""# Climber Isaac Gym / MuJoCo 模型资产

由 `scripts/export_climber_models.py` 从 CAD 动力学训练模型导出。

- 源模型：`{Path(report['source_model']).relative_to(ROOT)}`
- `climber_closed.xml`：保留 6 个 `connect` 闭链（4 条腿 + 2 个气弹簧），6 个电机，
  另加 2 个恒力气弹簧执行器（每个 {SPRING_FORCE_N:g} N，`nu=8`，前 6 个才是策略能控的电机）。
- `climber_open.urdf`：同一棵 body 树的纯开链版本，去掉全部 `equality`，保留
  {report['open_urdf']['links']} links / {report['open_urdf']['joints']} joints。
- `meshes/`：闭链 MJCF 使用的原始 CAD 分件网格。
- `urdf_meshes/`：每个 link 合并后的单个网格；`*_collision.stl` 是预计算的凸包
  （Isaac Gym/PhysX 对可动 link 本来也只保留凸包，这里提前算好，避免 base 的
  40 万三角面在加载时现场 cook）。

## 关键契约

总质量 {report['closed_mjcf']['mass_kg']:.6f} kg（与训练模型一致）。
策略动作顺序（6 维，训练/部署一致）：

```
0 left_link1_joint          1 left_link_rear_1_joint
2 right_link1_joint         3 right_rear_link1_joint
4 left_link_3_joint         5 right_link_3_joint
```

注意：MuJoCo 原始名字里含空格（`left_link 3_joint`），URDF 中统一替换为下划线。
关节限位、damping=0.05、armature 与训练模型一致；URDF 不表达 armature，Isaac Gym
侧需在 asset options 或 DOF 属性里补。

Isaac Gym 会按树遍历重排 DOF（实测顺序不是 URDF 书写顺序），训练代码必须用
`dof_names` 按名字建索引，不能假设 0..5 就是动作顺序。

如果外部 runner 已经每步把 `450 N` 写进两个 gas slide 的 `qfrc_applied`，请先删除
`climber_closed.xml` 里的 `gas_spring_left/right` 两个 actuator，否则弹簧力会叠加成
`900 N`。

## 开链 URDF 的闭链注意事项

`climber_open.urdf` 去掉了 6 个等式约束，因此被动连杆（`left_link2`、后连杆组、
气弹簧缸/杆）在 Isaac Gym 里是自由关节。直接训练时它们会因重力塌陷，必须二选一：

1. 在环境侧对被动关节施加高刚度 PD，用闭链解算出的目标角驱动（等价于约束投影）；
2. 或把腿进一步抽象成“虚拟腿”串行链，训练后通过五连杆 IK 映射到 4 个曲柄电机。

闭链动力学请以 `climber_closed.xml` 为准（sim2sim、回放、力矩校验）。

## 验证结果

- 闭链关键帧最大约束误差：{report['closed_mjcf']['keyframe_max_closure_error_m']:.3e} m
- 导出闭链模型 vs 源训练模型 0.2 s 逐步轨迹最大误差：
  {report['closed_mjcf']['source_equivalence_0p2s_max_qpos_qvel_error']:.3e}
- 气弹簧实际广义力：{report['closed_mjcf']['gas_spring_force_N']} N
- URDF 与 MJCF 同一 qpos 下 FK 最大位置误差：
  {report['urdf_vs_mjcf_at_keyframe']['max_position_error_m']:.3e} m，
  最大旋转矩阵误差：{report['urdf_vs_mjcf_at_keyframe']['max_rotation_matrix_error']:.3e}
- URDF 网格缺失：{report['open_urdf']['missing_meshes'] or '无'}

## 重新生成

```bash
python scripts/export_climber_models.py \\
  --source outputs/mujoco_runs/speed_06_20261205_162853/robot_experiment.xml
```

## 每个 link 的网格规模

{chr(10).join(f"- `{name}`: {value['cad_parts']} 个 CAD 分件, {value['triangles']} 三角面, 碰撞凸包 {value['collision_hull_faces']} 面" for name, value in merged_stats.items())}
"""
    path = out_dir / "README.md"
    path.write_text(text, encoding="utf-8")
    return path


SOURCE_REPORT = {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    source = args.source.resolve()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    SOURCE_REPORT["path"] = str(source)

    source_model, source_root = load_source_model(source)
    source_mass = float(source_model.body_mass.sum())
    if source_model.neq != 6 or source_model.nu != 6:
        raise ValueError("Source model must have six closures and six motors")

    closed_path = write_closed_mjcf(
        source_root, out_dir, "Generated from Climber CAD training model"
    )
    urdf_path, merged_stats = build_urdf(
        source_model, out_dir, "Generated from Climber CAD training model"
    )
    report = verify(source_model, closed_path, urdf_path, source_mass)
    write_readme(out_dir, report, merged_stats)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nWROTE {closed_path}\nWROTE {urdf_path}\nWROTE {out_dir / 'README.md'}")


if __name__ == "__main__":
    main()
