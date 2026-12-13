#!/usr/bin/env python3
"""Generate fully chassis-aligned 2R serial proxy URDF for Climber & sync closed MJCF.

1. Rotates EVERY link (meshes, COM, and 6-component inertia) and EVERY joint frame
   into the canonical physical chassis orientation (+X forward, +Y left, +Z up) so
   ALL 6 joints and ALL 7 <inertial> tags have rpy="0 0 0".
2. Sets all 4 leg joint axes to <axis xyz="0 -1 0"/> (preserving q1, q2, closure_map,
   and proxy_gravity_comp identically) and both wheel axes to <axis xyz="0 1 0"/>
   (+dq rolls forward on both sides).
3. Syncs left/right mirror-symmetric leg & wheel inertials into
   mujoco/assets/climber_closed.xml (leaving its CAD body frames untouched).
"""
from __future__ import annotations

import math
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URDF_DIR = ROOT / "resources" / "robots" / "climber" / "urdf"
RAW_URDF = URDF_DIR / "climber_proxy_raw.urdf"
ALIGNED_URDF = URDF_DIR / "climber_proxy_aligned.urdf"
MESH_DIR = URDF_DIR / "urdf_meshes"
CLOSED_MJCF = ROOT / "mujoco" / "assets" / "climber_closed.xml"

TREE_JOINTS = (
    "left_link1_joint",
    "left_link2_joint",
    "left_link_3_joint",
    "right_link1_joint",
    "right_link2_joint",
    "right_link_3_joint",
)


def _norm(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    if n <= 0.0:
        raise ValueError("Zero-length vector")
    return [x / n for x in v]


def _cross(a: list[float], b: list[float]) -> list[float]:
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def build_chassis_rotation() -> tuple[list[list[float]], list[list[float]]]:
    """Return (R_cad_from_chassis, R_chassis_from_cad)."""
    fwd = _norm([-0.3792616, 0.0, -0.9252895])
    left_raw = [0.0, -1.0, 0.0]
    proj = _dot(left_raw, fwd)
    left = _norm([left_raw[i] - proj * fwd[i] for i in range(3)])
    up = _norm(_cross(fwd, left))
    r_cad_from_chassis = [
        [fwd[0], left[0], up[0]],
        [fwd[1], left[1], up[1]],
        [fwd[2], left[2], up[2]],
    ]
    r_chassis_from_cad = [
        [r_cad_from_chassis[j][i] for j in range(3)] for i in range(3)
    ]
    return r_cad_from_chassis, r_chassis_from_cad


def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [
        [sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def transpose(a: list[list[float]]) -> list[list[float]]:
    return [[a[j][i] for j in range(3)] for i in range(3)]


def matvec(a: list[list[float]], v: list[float]) -> list[float]:
    return [sum(a[i][k] * v[k] for k in range(3)) for i in range(3)]


def rpy_to_mat(roll: float, pitch: float, yaw: float) -> list[list[float]]:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def roty(q: float) -> list[list[float]]:
    c, s = math.cos(q), math.sin(q)
    return [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]


def parse_vec(text: str | None) -> list[float]:
    if not text:
        return [0.0, 0.0, 0.0]
    return [float(x) for x in text.split()]


def fmt_vec(vals: list[float] | tuple[float, ...]) -> str:
    return " ".join(f"{v:.12g}" for v in vals)


def rotate_binary_stl(src: Path, dst: Path, rot: list[list[float]]) -> int:
    raw = src.read_bytes()
    if raw[:5] == b"solid":
        raise ValueError(f"ASCII STL is not supported: {src}")
    count = struct.unpack_from("<I", raw, 80)[0]
    expected = 84 + 50 * count
    if len(raw) != expected:
        raise ValueError(f"Malformed binary STL {src}: {len(raw)} != {expected}")

    out = bytearray(84 + 50 * count)
    header = f"Climber chassis-aligned STL ({dst.name})".encode("ascii")[:80].ljust(
        80, b" "
    )
    out[:80] = header
    struct.pack_into("<I", out, 80, count)

    r00, r01, r02 = rot[0]
    r10, r11, r12 = rot[1]
    r20, r21, r22 = rot[2]

    for i in range(count):
        in_off = 84 + 50 * i
        _, _, _, x1, y1, z1, x2, y2, z2, x3, y3, z3, attr = struct.unpack_from(
            "<12fH", raw, in_off
        )
        vx1 = r00 * x1 + r01 * y1 + r02 * z1
        vy1 = r10 * x1 + r11 * y1 + r12 * z1
        vz1 = r20 * x1 + r21 * y1 + r22 * z1

        vx2 = r00 * x2 + r01 * y2 + r02 * z2
        vy2 = r10 * x2 + r11 * y2 + r12 * z2
        vz2 = r20 * x2 + r21 * y2 + r22 * z2

        vx3 = r00 * x3 + r01 * y3 + r02 * z3
        vy3 = r10 * x3 + r11 * y3 + r12 * z3
        vz3 = r20 * x3 + r21 * y3 + r22 * z3

        ux, uy, uz = vx2 - vx1, vy2 - vy1, vz2 - vz1
        wx, wy, wz = vx3 - vx1, vy3 - vy1, vz3 - vz1
        nx = uy * wz - uz * wy
        ny = uz * wx - ux * wz
        nz = ux * wy - uy * wx
        nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nlen > 1e-12:
            nx /= nlen
            ny /= nlen
            nz /= nlen
        else:
            nx = ny = nz = 0.0

        struct.pack_into(
            "<12fH",
            out,
            in_off,
            nx,
            ny,
            nz,
            vx1,
            vy1,
            vz1,
            vx2,
            vy2,
            vz2,
            vx3,
            vy3,
            vz3,
            attr,
        )

    dst.write_bytes(out)
    return count


def compute_mesh_inertia(
    stl_path: Path, target_mass: float
) -> tuple[list[float], list[list[float]]]:
    """Exact signed-tetrahedron volume, COM, and inertia tensor of a closed binary STL."""
    raw = stl_path.read_bytes()
    if raw[:5] == b"solid":
        raise ValueError(f"ASCII STL is not supported: {stl_path}")
    count = struct.unpack_from("<I", raw, 80)[0]
    vol6 = 0.0
    cx = cy = cz = 0.0
    cov = [[0.0] * 3 for _ in range(3)]
    for i in range(count):
        vals = struct.unpack_from("<12fH", raw, 84 + 50 * i)
        p0, p1, p2 = vals[3:6], vals[6:9], vals[9:12]
        v6 = (
            p0[0] * (p1[1] * p2[2] - p1[2] * p2[1])
            - p0[1] * (p1[0] * p2[2] - p1[2] * p2[0])
            + p0[2] * (p1[0] * p2[1] - p1[1] * p2[0])
        )
        vol6 += v6
        cx += v6 * (p0[0] + p1[0] + p2[0])
        cy += v6 * (p0[1] + p1[1] + p2[1])
        cz += v6 * (p0[2] + p1[2] + p2[2])
        w = v6 / 120.0
        for a in range(3):
            for b in range(a, 3):
                cov[a][b] += w * (
                    2.0 * (p0[a] * p0[b] + p1[a] * p1[b] + p2[a] * p2[b])
                    + p0[a] * p1[b]
                    + p1[a] * p0[b]
                    + p0[a] * p2[b]
                    + p2[a] * p0[b]
                    + p1[a] * p2[b]
                    + p2[a] * p1[b]
                )
    vol = vol6 / 6.0
    if abs(vol) < 1e-12:
        raise RuntimeError(f"Degenerate STL volume in {stl_path}")
    com = [cx / (4.0 * vol6), cy / (4.0 * vol6), cz / (4.0 * vol6)]
    for a in range(3):
        for b in range(a):
            cov[a][b] = cov[b][a]
    rho = target_mass / vol
    cov_com = [
        [rho * (cov[a][b] - vol * com[a] * com[b]) for b in range(3)]
        for a in range(3)
    ]
    tr = cov_com[0][0] + cov_com[1][1] + cov_com[2][2]
    inertia = [
        [(tr if a == b else 0.0) - cov_com[a][b] for b in range(3)]
        for a in range(3)
    ]
    return com, inertia


def symmetrize_tensor_lr_raw(
    i_left: list[list[float]], i_right: list[list[float]]
) -> tuple[list[list[float]], list[list[float]]]:
    """Enforce exact mirror symmetry across local lateral Z axis in raw link frame."""
    ixx = 0.5 * (i_left[0][0] + i_right[0][0])
    iyy = 0.5 * (i_left[1][1] + i_right[1][1])
    izz = 0.5 * (i_left[2][2] + i_right[2][2])
    ixy = 0.5 * (i_left[0][1] + i_right[0][1])
    ixz_l = 0.5 * (i_left[0][2] - i_right[0][2])
    iyz_l = 0.5 * (i_left[1][2] - i_right[1][2])
    left_sym = [
        [ixx, ixy, ixz_l],
        [ixy, iyy, iyz_l],
        [ixz_l, iyz_l, izz],
    ]
    right_sym = [
        [ixx, ixy, -ixz_l],
        [ixy, iyy, -iyz_l],
        [-ixz_l, -iyz_l, izz],
    ]
    return left_sym, right_sym


def read_urdf_inertial_in_link_frame(
    link_elem: ET.Element,
) -> tuple[float, list[float], list[list[float]]]:
    ine = link_elem.find("inertial")
    if ine is None:
        raise ValueError(f"Link {link_elem.get('name')} missing inertial")
    mass = float(ine.find("mass").get("value"))
    xyz = parse_vec(ine.find("origin").get("xyz"))
    rpy = parse_vec(ine.find("origin").get("rpy"))
    iel = ine.find("inertia")
    i_princ = [
        [float(iel.get("ixx")), float(iel.get("ixy", "0")), float(iel.get("ixz", "0"))],
        [float(iel.get("ixy", "0")), float(iel.get("iyy")), float(iel.get("iyz", "0"))],
        [float(iel.get("ixz", "0")), float(iel.get("iyz", "0")), float(iel.get("izz"))],
    ]
    r = rpy_to_mat(*rpy)
    i_link = matmul(matmul(r, i_princ), transpose(r))
    return mass, xyz, i_link


def write_full_inertia(
    link_elem: ET.Element,
    mass: float,
    com: list[float],
    i_mat: list[list[float]],
) -> None:
    ine = link_elem.find("inertial")
    if ine is None:
        raise ValueError(f"Link {link_elem.get('name')} missing inertial")
    origin = ine.find("origin")
    origin.set("xyz", fmt_vec(com))
    origin.set("rpy", "0 0 0")
    ine.find("mass").set("value", f"{mass:.12g}")
    iel = ine.find("inertia")
    iel.set("ixx", f"{i_mat[0][0]:.12g}")
    iel.set("ixy", f"{i_mat[0][1]:.12g}")
    iel.set("ixz", f"{i_mat[0][2]:.12g}")
    iel.set("iyy", f"{i_mat[1][1]:.12g}")
    iel.set("iyz", f"{i_mat[1][2]:.12g}")
    iel.set("izz", f"{i_mat[2][2]:.12g}")


def sync_closed_mjcf_inertials(mjcf_path: Path, urdf_mesh_dir: Path) -> None:
    """Fix and symmetrize leg & wheel inertials inside climber_closed.xml."""
    if not mjcf_path.is_file():
        raise FileNotFoundError(mjcf_path)
    tree = ET.parse(mjcf_path)
    root = tree.getroot()
    bodies = {b.get("name"): b for b in root.findall(".//body")}

    # 1. link1: average L/R mass (0.226667 kg) & mesh-derived symmetric fullinertia
    m1_l = float(bodies["left_link1"].find("inertial").get("mass"))
    m1_r = float(bodies["right_link1"].find("inertial").get("mass"))
    m1_sym = 0.5 * (m1_l + m1_r)
    _, i1_l = compute_mesh_inertia(urdf_mesh_dir / "left_link1.stl", m1_sym)
    _, i1_r = compute_mesh_inertia(urdf_mesh_dir / "right_link1.stl", m1_sym)
    i1_l_sym, i1_r_sym = symmetrize_tensor_lr_raw(i1_l, i1_r)

    p1_l = parse_vec(bodies["left_link1"].find("inertial").get("pos"))
    p1_r = parse_vec(bodies["right_link1"].find("inertial").get("pos"))
    p1_xy = [0.5 * (p1_l[0] + p1_r[0]), 0.5 * (p1_l[1] + p1_r[1])]
    for bname, pos, imat in (
        ("left_link1", [p1_xy[0], p1_xy[1], p1_l[2]], i1_l_sym),
        ("right_link1", [p1_xy[0], p1_xy[1], p1_r[2]], i1_r_sym),
    ):
        ine = bodies[bname].find("inertial")
        ine.set("mass", f"{m1_sym:.12g}")
        ine.set("pos", fmt_vec(pos))
        for attr in ("quat", "diaginertia"):
            if attr in ine.attrib:
                del ine.attrib[attr]
        ine.set(
            "fullinertia",
            fmt_vec([imat[0][0], imat[1][1], imat[2][2], imat[0][1], imat[0][2], imat[1][2]]),
        )

    # 2. link2: keep 0.89 kg mass, symmetrize planar COM & mesh-derived fullinertia
    m2 = 0.89
    _, i2_l = compute_mesh_inertia(urdf_mesh_dir / "left_link2.stl", m2)
    _, i2_r = compute_mesh_inertia(urdf_mesh_dir / "right_link2.stl", m2)
    i2_l_sym, i2_r_sym = symmetrize_tensor_lr_raw(i2_l, i2_r)

    p2_l = parse_vec(bodies["left_link2"].find("inertial").get("pos"))
    p2_r = parse_vec(bodies["right_link2"].find("inertial").get("pos"))
    p2_xy = [0.5 * (p2_l[0] + p2_r[0]), 0.5 * (p2_l[1] + p2_r[1])]
    for bname, pos, imat in (
        ("left_link2", [p2_xy[0], p2_xy[1], p2_l[2]], i2_l_sym),
        ("right_link2", [p2_xy[0], p2_xy[1], p2_r[2]], i2_r_sym),
    ):
        ine = bodies[bname].find("inertial")
        ine.set("mass", f"{m2:.12g}")
        ine.set("pos", fmt_vec(pos))
        for attr in ("quat", "diaginertia"):
            if attr in ine.attrib:
                del ine.attrib[attr]
        ine.set(
            "fullinertia",
            fmt_vec([imat[0][0], imat[1][1], imat[2][2], imat[0][1], imat[0][2], imat[1][2]]),
        )

    # 3. wheels (left_link 3 / right_link 3)
    mw = 0.54
    com_wl, iwl = compute_mesh_inertia(urdf_mesh_dir / "left_link_3.stl", mw)
    com_wr, iwr = compute_mesh_inertia(urdf_mesh_dir / "right_link_3.stl", mw)
    iw_diag = [
        0.5 * (iwl[0][0] + iwr[0][0]),
        0.5 * (iwl[1][1] + iwr[1][1]),
        0.5 * (iwl[2][2] + iwr[2][2]),
    ]
    for bname, z_com in (
        ("left_link 3", com_wl[2]),
        ("right_link 3", com_wr[2]),
    ):
        ine = bodies[bname].find("inertial")
        ine.set("mass", f"{mw:.12g}")
        ine.set("pos", fmt_vec([0.0, 0.0, z_com]))
        ine.set("quat", "1 0 0 0")
        if "fullinertia" in ine.attrib:
            del ine.attrib["fullinertia"]
        ine.set("diaginertia", fmt_vec(iw_diag))

    ET.indent(tree, space="  ")
    tree.write(mjcf_path, encoding="utf-8", xml_declaration=True)
    print(f"Synced symmetric leg & wheel inertials to {mjcf_path}")


def verify_aligned_urdf(
    urdf_path: Path,
    r_chassis_from_cad: list[list[float]],
    r_ch_link: dict[str, list[list[float]]],
) -> None:
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    links = {l.get("name"): l for l in root.findall("link")}
    joints = {j.get("name"): j for j in root.findall("joint")}

    total_mass = 0.0
    for link in links.values():
        ine = link.find("inertial")
        if ine is not None:
            total_mass += float(ine.find("mass").get("value", "0"))
            rpy = parse_vec(ine.find("origin").get("rpy"))
            if any(abs(v) > 1e-9 for v in rpy):
                raise RuntimeError(f"{link.get('name')} inertial rpy not zero: {rpy}")
    print(f"total mass {total_mass:.9f} kg")
    if abs(total_mass - 16.463457) > 1e-4:
        raise RuntimeError(f"Unexpected total mass: {total_mass}")

    for jname, j in joints.items():
        rpy = parse_vec(j.find("origin").get("rpy"))
        if any(abs(v) > 1e-9 for v in rpy):
            raise RuntimeError(f"Joint {jname} rpy not zero: {rpy}")
        axis = parse_vec(j.find("axis").get("xyz"))
        expected = [0.0, 1.0, 0.0] if "link_3" in jname else [0.0, -1.0, 0.0]
        if any(abs(a - b) > 1e-9 for a, b in zip(axis, expected)):
            raise RuntimeError(f"Joint {jname} axis {axis} != {expected}")

    # Verify chassis-Y mirror symmetry in unified chassis frame
    for lname, rname in (
        ("left_link1", "right_link1"),
        ("left_link2", "right_link2"),
        ("left_link_3", "right_link_3"),
    ):
        ml, coml, il = read_urdf_inertial_in_link_frame(links[lname])
        mr, comr, ir = read_urdf_inertial_in_link_frame(links[rname])
        if abs(ml - mr) > 1e-7:
            raise RuntimeError(f"Mass mismatch {lname}={ml} vs {rname}={mr}")
        for a in range(3):
            if abs(il[a][a] - ir[a][a]) > 1e-7:
                raise RuntimeError(f"Diag inertia mismatch {lname} vs {rname}")
        if abs(il[0][2] - ir[0][2]) > 1e-7:
            raise RuntimeError(f"ixz mismatch {lname} vs {rname}")
        if abs(il[0][1] + ir[0][1]) > 1e-7 or abs(il[1][2] + ir[1][2]) > 1e-7:
            raise RuntimeError(f"ixy/iyz mirror mismatch {lname} vs {rname}")
        print(
            f"  sym {lname:10s}/{rname:11s}: m={ml:.6f}kg "
            f"comL={[round(v,4) for v in coml]} comR={[round(v,4) for v in comr]} "
            f"diag=[{il[0][0]:.6f}, {il[1][1]:.6f}, {il[2][2]:.6f}]"
        )

    # Standing FK using unified [0, -1, 0] leg axes (rotation by roty(-q))
    for side, pw_raw in (
        ("left", [0.0, 0.0, -0.00625]),
        ("right", [0.0, 0.0, 0.00275]),
    ):
        p_hip = parse_vec(joints[f"{side}_link1_joint"].find("origin").get("xyz"))
        p12 = parse_vec(joints[f"{side}_link2_joint"].find("origin").get("xyz"))
        p23 = parse_vec(joints[f"{side}_link_3_joint"].find("origin").get("xyz"))
        pw = matvec(r_ch_link[f"{side}_link_3"], pw_raw)

        q1 = -0.25621800057774
        q2 = -0.196419055234899
        r1 = roty(-q1)
        p_knee = [p_hip[i] + matvec(r1, p12)[i] for i in range(3)]
        r2 = matmul(r1, roty(-q2))
        p_wj = [p_knee[i] + matvec(r2, p23)[i] for i in range(3)]
        p_wc = [p_wj[i] + matvec(r2, pw)[i] for i in range(3)]

        mm_y = -0.106931 if side == "left" else 0.106931
        mm_cad = [-0.02815, mm_y, 0.031921]
        mm_ch = matvec(r_chassis_from_cad, mm_cad)
        l_mm = math.hypot(p_wc[0] - mm_ch[0], p_wc[2] - mm_ch[2])
        base_z = -p_wc[2] + 0.056

        print(
            f"{side:5s}: hip={tuple(round(v, 5) for v in p_hip)}, "
            f"wheel_c={tuple(round(v, 5) for v in p_wc)}, "
            f"L_mm={l_mm:.5f}m, base_z={base_z:.5f}m"
        )
        if abs(l_mm - 0.1350) > 1e-3:
            raise RuntimeError(f"{side} L_mm mismatch: {l_mm}")
        if abs(base_z - 0.1526) > 1e-3:
            raise RuntimeError(f"{side} base_z mismatch: {base_z}")
        if abs(abs(p_wc[1]) - 0.2108) > 1e-3:
            raise RuntimeError(f"{side} half-track mismatch: {p_wc[1]}")


def build_aligned_urdf() -> None:
    if not RAW_URDF.is_file():
        raise FileNotFoundError(RAW_URDF)

    _, r_chassis_from_cad = build_chassis_rotation()

    tree = ET.parse(RAW_URDF)
    root = tree.getroot()
    root.set("name", "climber_proxy_aligned")
    links = {l.get("name"): l for l in root.findall("link")}
    joints = {j.get("name"): j for j in root.findall("joint")}

    # 1. Compute chassis-aligned rotation R_ch_link[name] for all 7 links at q=0
    r_ch_link: dict[str, list[list[float]]] = {"base": r_chassis_from_cad}
    for jname in TREE_JOINTS:
        j = joints[jname]
        parent = j.find("parent").get("link")
        child = j.find("child").get("link")
        rpy = parse_vec(j.find("origin").get("rpy"))
        r_ch_link[child] = matmul(r_ch_link[parent], rpy_to_mat(*rpy))

    # Sanity-check exact physical leg axis R_ch_link[child] @ [0, 0, 1] == [0, -1, 0]
    for jname in ("left_link1_joint", "left_link2_joint", "right_link1_joint", "right_link2_joint"):
        child = joints[jname].find("child").get("link")
        ax = matvec(r_ch_link[child], [0.0, 0.0, 1.0])
        if any(abs(a - b) > 1e-5 for a, b in zip(ax, [0.0, -1.0, 0.0])):
            raise RuntimeError(f"Leg joint {jname} physical axis {ax} != [0, -1, 0]")

    # 2. Rotate EVERY link's visual & collision STL mesh into aligned chassis frame
    mesh_map = {
        "base": ("base.stl", "base_collision.stl"),
        "left_link1": ("left_link1.stl", "left_link1_collision.stl"),
        "left_link2": ("left_link2.stl", "left_link2_collision.stl"),
        "left_link_3": ("left_link_3.stl", "left_link_3_collision.stl"),
        "right_link1": ("right_link1.stl", "right_link1_collision.stl"),
        "right_link2": ("right_link2.stl", "right_link2_collision.stl"),
        "right_link_3": ("right_link_3.stl", "right_link_3_collision.stl"),
    }
    for lname, (vis_raw, col_raw) in mesh_map.items():
        rot = r_ch_link[lname]
        vis_dst = f"{lname}_aligned.stl"
        col_dst = f"{lname}_aligned_collision.stl"
        rotate_binary_stl(MESH_DIR / vis_raw, MESH_DIR / vis_dst, rot)
        rotate_binary_stl(MESH_DIR / col_raw, MESH_DIR / col_dst, rot)
        for tag, fname in (
            ("visual", f"urdf_meshes/{vis_dst}"),
            ("collision", f"urdf_meshes/{col_dst}"),
        ):
            elem = links[lname].find(tag)
            if elem is not None:
                mesh = elem.find("./geometry/mesh")
                if mesh is not None:
                    mesh.set("filename", fname)
    print(f"Rotated all {len(mesh_map)} visual/collision STL pairs into aligned chassis frame")

    # Replace faceted wheel STL collisions with exact smooth cylinders (axis +Y via rpy="pi/2 0 0")
    wheel_cyl_origins = {
        "left_link_3": "0 -0.0178 0",
        "right_link_3": "0 0.00815 0",
    }
    for wname, xyz_str in wheel_cyl_origins.items():
        col_el = links[wname].find("collision")
        if col_el is None:
            col_el = ET.SubElement(links[wname], "collision")
        col_el.clear()
        ET.SubElement(col_el, "origin", {"xyz": xyz_str, "rpy": "1.57079632679 0 0"})
        geom_el = ET.SubElement(col_el, "geometry")
        ET.SubElement(geom_el, "cylinder", {"radius": "0.0558", "length": "0.064"})

    # 3. Compute calibrated, mirror-symmetric inertials in raw link frames, then rotate to aligned frame
    raw_inertials: dict[str, tuple[float, list[float], list[list[float]]]] = {}

    # base
    raw_inertials["base"] = read_urdf_inertial_in_link_frame(links["base"])

    # link1 (keep proxy rear-crank + gas-cylinder contribution, average L/R mass & mirror tensor)
    m1_l, com1_l, i1_l_raw = read_urdf_inertial_in_link_frame(links["left_link1"])
    m1_r, com1_r, i1_r_raw = read_urdf_inertial_in_link_frame(links["right_link1"])
    m1_sym = 0.5 * (m1_l + m1_r)
    i1_l_scaled = [[v * (m1_sym / m1_l) for v in row] for row in i1_l_raw]
    i1_r_scaled = [[v * (m1_sym / m1_r) for v in row] for row in i1_r_raw]
    i1_l_sym, i1_r_sym = symmetrize_tensor_lr_raw(i1_l_scaled, i1_r_scaled)
    com1_xy = [0.5 * (com1_l[0] + com1_r[0]), 0.5 * (com1_l[1] + com1_r[1])]
    raw_inertials["left_link1"] = (m1_sym, [com1_xy[0], com1_xy[1], com1_l[2]], i1_l_sym)
    raw_inertials["right_link1"] = (m1_sym, [com1_xy[0], com1_xy[1], com1_r[2]], i1_r_sym)

    # link2 (mesh-derived symmetric tensor scaled to merged proxy mass ~0.982875 kg)
    m2_l, com2_l, _ = read_urdf_inertial_in_link_frame(links["left_link2"])
    m2_r, com2_r, _ = read_urdf_inertial_in_link_frame(links["right_link2"])
    m2_sym = 0.5 * (m2_l + m2_r)
    _, i2_l_mesh = compute_mesh_inertia(MESH_DIR / "left_link2.stl", m2_sym)
    _, i2_r_mesh = compute_mesh_inertia(MESH_DIR / "right_link2.stl", m2_sym)
    i2_l_sym, i2_r_sym = symmetrize_tensor_lr_raw(i2_l_mesh, i2_r_mesh)
    com2_xy = [0.5 * (com2_l[0] + com2_r[0]), 0.5 * (com2_l[1] + com2_r[1])]
    raw_inertials["left_link2"] = (m2_sym, [com2_xy[0], com2_xy[1], com2_l[2]], i2_l_sym)
    raw_inertials["right_link2"] = (m2_sym, [com2_xy[0], com2_xy[1], com2_r[2]], i2_r_sym)

    # link_3 wheels (radial COM centered, mesh-derived symmetric inertia scaled to 0.54 kg)
    mw_sym = 0.54
    com_wl, iwl_mesh = compute_mesh_inertia(MESH_DIR / "left_link_3.stl", mw_sym)
    com_wr, iwr_mesh = compute_mesh_inertia(MESH_DIR / "right_link_3.stl", mw_sym)
    iw_diag = [
        0.5 * (iwl_mesh[0][0] + iwr_mesh[0][0]),
        0.5 * (iwl_mesh[1][1] + iwr_mesh[1][1]),
        0.5 * (iwl_mesh[2][2] + iwr_mesh[2][2]),
    ]
    iw_mat = [[iw_diag[0], 0.0, 0.0], [0.0, iw_diag[1], 0.0], [0.0, 0.0, iw_diag[2]]]
    raw_inertials["left_link_3"] = (mw_sym, [0.0, 0.0, com_wl[2]], iw_mat)
    raw_inertials["right_link_3"] = (mw_sym, [0.0, 0.0, com_wr[2]], iw_mat)

    for lname, (mass, com_raw, i_raw) in raw_inertials.items():
        rot = r_ch_link[lname]
        com_aligned = matvec(rot, com_raw)
        i_aligned = matmul(matmul(rot, i_raw), transpose(rot))
        write_full_inertia(links[lname], mass, com_aligned, i_aligned)

    # 4. Transform all 6 joint origins into aligned parent frames, zero ALL rpy, set unified axes
    for jname in TREE_JOINTS:
        j = joints[jname]
        parent = j.find("parent").get("link")
        origin = j.find("origin")
        xyz_raw = parse_vec(origin.get("xyz"))
        xyz_aligned = matvec(r_ch_link[parent], xyz_raw)
        origin.set("xyz", fmt_vec(xyz_aligned))
        origin.set("rpy", "0 0 0")

        axis = j.find("axis")
        limit = j.find("limit")
        if jname in ("left_link1_joint", "right_link1_joint"):
            axis.set("xyz", "0 -1 0")
            if limit is not None:
                limit.set("lower", "-1.57")
                limit.set("upper", "1.57")
                limit.set("effort", "120")
                limit.set("velocity", "30")
        elif jname in ("left_link2_joint", "right_link2_joint"):
            axis.set("xyz", "0 -1 0")
            if limit is not None:
                limit.set("lower", "-0.75")
                limit.set("upper", "0.16")
                limit.set("effort", "120")
                limit.set("velocity", "30")
        elif jname in ("left_link_3_joint", "right_link_3_joint"):
            j.set("type", "continuous")
            axis.set("xyz", "0 1 0")
            if limit is not None:
                for attr in ("lower", "upper"):
                    if attr in limit.attrib:
                        del limit.attrib[attr]
                limit.set("effort", "4.9")
                limit.set("velocity", "45")

    ET.indent(tree, space="  ")
    tree.write(ALIGNED_URDF, encoding="utf-8", xml_declaration=True)
    print(f"Wrote {ALIGNED_URDF}")

    sync_closed_mjcf_inertials(CLOSED_MJCF, MESH_DIR)
    verify_aligned_urdf(ALIGNED_URDF, r_chassis_from_cad, r_ch_link)


if __name__ == "__main__":
    build_aligned_urdf()
