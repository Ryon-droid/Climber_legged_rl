"""Pure-Python & optional torch/mujoco verification tests for climber_rl."""
from __future__ import annotations

import math
import py_compile
import struct
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wheel_legged_gym.envs.climber.climber_physics import (  # noqa: E402
    MUJOCO_CLOSED_ACTUATOR_MAP,
    MUJOCO_CLOSED_JOINT_NAMES,
    MUJOCO_CLOSED_JOINT_SIGNS,
    NOMINAL_MOTOR_ANGLES,
    POLICY_JOINT_ORDER,
    Q1_NOMINAL,
    Q2_NOMINAL,
    Q4_NOMINAL,
    R_CAD_FROM_CHASSIS,
    R_CHASSIS_FROM_CAD,
    ClosureMapData,
    GravityCompData,
    ThermalPeakTorqueLimiterScalar,
    leg_kinematics_scalar,
)


class TestClimberProjectIntegrity(unittest.TestCase):
    def test_all_python_files_compile(self) -> None:
        py_files = sorted(PROJECT_ROOT.rglob("*.py"))
        self.assertGreater(len(py_files), 15)
        for path in py_files:
            py_compile.compile(str(path), doraise=True)

    def test_aligned_urdf_masses_meshes_and_limits(self) -> None:
        urdf_path = (
            PROJECT_ROOT
            / "resources"
            / "robots"
            / "climber"
            / "urdf"
            / "climber_proxy_aligned.urdf"
        )
        self.assertTrue(urdf_path.is_file(), f"Missing {urdf_path}")
        root = ET.parse(urdf_path).getroot()

        total_mass = 0.0
        for link in root.findall("link"):
            inertial = link.find("inertial")
            self.assertIsNotNone(inertial)
            total_mass += float(inertial.find("mass").get("value"))
            for tag in ("visual", "collision"):
                if tag == "collision" and link.get("name") in (
                    "left_link_3",
                    "right_link_3",
                ):
                    cyl_el = link.find("./collision/geometry/cylinder")
                    self.assertIsNotNone(cyl_el)
                    continue
                mesh_el = link.find(f"./{tag}/geometry/mesh")
                self.assertIsNotNone(mesh_el)
                mesh_file = urdf_path.parent / mesh_el.get("filename")
                self.assertTrue(mesh_file.is_file(), f"Missing STL {mesh_file}")
                raw = mesh_file.read_bytes()
                self.assertNotEqual(raw[:5], b"solid")
                tri_count = struct.unpack_from("<I", raw, 80)[0]
                self.assertEqual(len(raw), 84 + 50 * tri_count)

        self.assertAlmostEqual(total_mass, 16.463457, places=4)

        joints = {j.get("name"): j for j in root.findall("joint")}
        for jname, j in joints.items():
            rpy = [float(x) for x in j.find("origin").get("rpy").split()]
            self.assertEqual(rpy, [0.0, 0.0, 0.0], f"{jname} rpy must be 0 0 0")
            axis = [float(x) for x in j.find("axis").get("xyz").split()]
            expected = [0.0, 1.0, 0.0] if "link_3" in jname else [0.0, -1.0, 0.0]
            self.assertEqual(axis, expected, f"{jname} axis mismatch")

        for side in ("left", "right"):
            hip = joints[f"{side}_link1_joint"]
            hip_xyz = [float(x) for x in hip.find("origin").get("xyz").split()]
            self.assertAlmostEqual(hip_xyz[0], -0.01886, places=4)
            self.assertAlmostEqual(hip_xyz[2], 0.05845, places=4)

            knee = joints[f"{side}_link2_joint"]
            lim = knee.find("limit")
            self.assertAlmostEqual(float(lim.get("lower")), -0.75, places=5)
            self.assertAlmostEqual(float(lim.get("upper")), 0.16, places=5)

            wheel = joints[f"{side}_link_3_joint"]
            self.assertEqual(wheel.get("type"), "continuous")
            wlim = wheel.find("limit")
            self.assertAlmostEqual(float(wlim.get("effort")), 4.9, places=5)
            self.assertAlmostEqual(float(wlim.get("velocity")), 45.0, places=5)

    def test_closed_mjcf_assets_and_actuators(self) -> None:
        xml_path = PROJECT_ROOT / "mujoco" / "assets" / "climber_closed.xml"
        self.assertTrue(xml_path.is_file())
        root = ET.parse(xml_path).getroot()

        mesh_dir = xml_path.parent / "meshes"
        meshes = root.findall("./asset/mesh")
        self.assertGreaterEqual(len(meshes), 500)
        for m in meshes:
            self.assertTrue((mesh_dir / m.get("file")).is_file())

        joint_names = {j.get("name") for j in root.findall(".//joint")}
        for jname in MUJOCO_CLOSED_JOINT_NAMES:
            self.assertIn(jname, joint_names)

        actuators = {a.get("name"): a.get("joint") for a in root.findall("./actuator/*")}
        for jname, aname in MUJOCO_CLOSED_ACTUATOR_MAP:
            self.assertEqual(actuators.get(aname), jname)
        self.assertIn("gas_spring_left", actuators)
        self.assertIn("gas_spring_right", actuators)

    def test_urdf_inertias_zero_rpy_positive_definite_and_symmetric(self) -> None:
        urdf_path = (
            PROJECT_ROOT
            / "resources"
            / "robots"
            / "climber"
            / "urdf"
            / "climber_proxy_aligned.urdf"
        )
        root = ET.parse(urdf_path).getroot()
        links = {l.get("name"): l for l in root.findall("link")}

        for name, link in links.items():
            ine = link.find("inertial")
            rpy = [float(x) for x in ine.find("origin").get("rpy").split()]
            self.assertEqual(rpy, [0.0, 0.0, 0.0], f"{name} rpy must be 0 0 0")
            iel = ine.find("inertia")
            ixx = float(iel.get("ixx"))
            ixy = float(iel.get("ixy"))
            ixz = float(iel.get("ixz"))
            iyy = float(iel.get("iyy"))
            iyz = float(iel.get("iyz"))
            izz = float(iel.get("izz"))

            # Sylvester's criterion for positive definiteness
            self.assertGreater(ixx, 0.0, name)
            det2 = ixx * iyy - ixy * ixy
            self.assertGreater(det2, 0.0, name)
            det3 = (
                ixx * (iyy * izz - iyz * iyz)
                - ixy * (ixy * izz - iyz * ixz)
                + ixz * (ixy * iyz - iyy * ixz)
            )
            self.assertGreater(det3, 0.0, name)

            # Triangle inequalities on diagonal moments
            self.assertGreater(ixx + iyy, izz, name)
            self.assertGreater(ixx + izz, iyy, name)
            self.assertGreater(iyy + izz, ixx, name)

        for lname, rname in (
            ("left_link1", "right_link1"),
            ("left_link2", "right_link2"),
            ("left_link_3", "right_link_3"),
        ):
            li = links[lname].find("inertial")
            ri = links[rname].find("inertial")
            self.assertAlmostEqual(
                float(li.find("mass").get("value")),
                float(ri.find("mass").get("value")),
                places=6,
            )
            l_el, r_el = li.find("inertia"), ri.find("inertia")
            # Unified chassis frame (+X fwd, +Y left, +Z up): mirror across Y
            for k in ("ixx", "iyy", "izz", "ixz"):
                self.assertAlmostEqual(
                    float(l_el.get(k)), float(r_el.get(k)), places=6
                )
            for k in ("ixy", "iyz"):
                self.assertAlmostEqual(
                    float(l_el.get(k)), -float(r_el.get(k)), places=6
                )

        for wname in ("left_link_3", "right_link_3"):
            com = [
                float(v)
                for v in links[wname].find("./inertial/origin").get("xyz").split()
            ]
            self.assertLess(abs(com[0]), 1e-4)
            self.assertLess(abs(com[2]), 1e-4)
            self.assertLess(abs(com[1]), 0.015)

            col = links[wname].find("collision")
            col_rpy = [float(v) for v in col.find("origin").get("rpy").split()]
            self.assertAlmostEqual(col_rpy[0], math.pi / 2.0, places=6)
            self.assertAlmostEqual(col_rpy[1], 0.0, places=6)
            self.assertAlmostEqual(col_rpy[2], 0.0, places=6)
            cyl = col.find("./geometry/cylinder")
            self.assertIsNotNone(cyl, f"{wname} must use smooth cylinder collision")
            self.assertAlmostEqual(float(cyl.get("radius")), 0.0558, places=4)
            self.assertAlmostEqual(float(cyl.get("length")), 0.064, places=4)

    def test_closed_mjcf_inertias_symmetric(self) -> None:
        xml_path = PROJECT_ROOT / "mujoco" / "assets" / "climber_closed.xml"
        root = ET.parse(xml_path).getroot()
        bodies = {b.get("name"): b for b in root.findall(".//body")}

        for lname, rname in (("left_link1", "right_link1"), ("left_link2", "right_link2")):
            li = bodies[lname].find("inertial")
            ri = bodies[rname].find("inertial")
            self.assertAlmostEqual(
                float(li.get("mass")), float(ri.get("mass")), places=6
            )
            l_full = [float(x) for x in li.get("fullinertia").split()]
            r_full = [float(x) for x in ri.get("fullinertia").split()]
            for idx in range(4):  # ixx, iyy, izz, ixy
                self.assertAlmostEqual(l_full[idx], r_full[idx], places=6)
            for idx in (4, 5):  # ixz, iyz mirror sign
                self.assertAlmostEqual(l_full[idx], -r_full[idx], places=6)

        lw_ine = bodies["left_link 3"].find("inertial")
        rw_ine = bodies["right_link 3"].find("inertial")
        self.assertAlmostEqual(
            float(lw_ine.get("mass")), float(rw_ine.get("mass")), places=6
        )
        lw_diag = [float(x) for x in lw_ine.get("diaginertia").split()]
        rw_diag = [float(x) for x in rw_ine.get("diaginertia").split()]
        for a, b in zip(lw_diag, rw_diag):
            self.assertAlmostEqual(a, b, places=6)
        rw_pos = [float(x) for x in rw_ine.get("pos").split()]
        self.assertLess(abs(rw_pos[0]), 1e-4)
        self.assertLess(abs(rw_pos[1]), 1e-4)
        self.assertLess(abs(rw_pos[2]), 0.015)


class TestClimberPhysicsMath(unittest.TestCase):
    def setUp(self) -> None:
        proxy_dir = PROJECT_ROOT / "resources" / "robots" / "climber" / "proxy_data"
        self.closure = ClosureMapData(proxy_dir / "closure_map.json")
        self.grav = GravityCompData(proxy_dir / "proxy_gravity_comp.json")

    def test_rotation_matrix_orthonormal(self) -> None:
        for i in range(3):
            for j in range(3):
                dot = sum(
                    R_CAD_FROM_CHASSIS[k][i] * R_CAD_FROM_CHASSIS[k][j]
                    for k in range(3)
                )
                self.assertAlmostEqual(dot, 1.0 if i == j else 0.0, places=7)
                self.assertAlmostEqual(
                    R_CHASSIS_FROM_CAD[i][j], R_CAD_FROM_CHASSIS[j][i], places=12
                )

    def test_closure_map_consistency_and_nonsingularity(self) -> None:
        self.assertAlmostEqual(self.closure.q1_nominal, Q1_NOMINAL, places=6)
        self.assertAlmostEqual(self.closure.q4_nominal, Q4_NOMINAL, places=6)
        self.assertAlmostEqual(self.closure.q2_nominal, Q2_NOMINAL, places=5)

        tau_nom = self.closure.spring_torque(Q2_NOMINAL)
        self.assertAlmostEqual(tau_nom, -12.6217, delta=0.05)

        for k in range(25):
            q2 = -0.75 + k * (0.16 - (-0.75)) / 24.0
            diff = self.closure.diff(q2)
            q2_back = self.closure.q2(diff)
            self.assertAlmostEqual(q2_back, q2, delta=1e-4)
            slope = self.closure.dq2_ddiff(diff)
            self.assertLess(slope, -0.15)

    def test_gravity_comp_at_standing(self) -> None:
        # Standing chassis gravity [0, 0, -9.81] -> CAD frame
        g_cad = [R_CAD_FROM_CHASSIS[k][2] * (-9.81) for k in range(3)]
        hip, knee = self.grav.evaluate(Q1_NOMINAL, Q2_NOMINAL, g_cad)
        self.assertTrue(abs(hip) < 5.0 and abs(knee) < 5.0)

    def test_leg_kinematics_at_standing(self) -> None:
        l0, theta0 = leg_kinematics_scalar(Q1_NOMINAL, Q2_NOMINAL)
        self.assertAlmostEqual(l0, 0.1553, delta=0.002)
        self.assertAlmostEqual(theta0, -0.056, delta=0.01)

    def test_thermal_peak_torque_limiter(self) -> None:
        # 1. Cold start permits 40 Nm burst
        lim = ThermalPeakTorqueLimiterScalar(
            num_joints=4,
            rated_torque=20.0,
            peak_torque=40.0,
            peak_window_s=0.6,
            cool_time_s=2.4,
            speed_limit=15.0,
            enable_peak_burst=True,
        )
        out = lim.apply([40.0, -40.0, 10.0, 0.0], [0.0, 0.0, 0.0, 0.0], dt=0.005)
        self.assertAlmostEqual(out[0], 40.0, places=5)
        self.assertAlmostEqual(out[1], -40.0, places=5)

        # 2. Sustained peak demand (1.5 s) smoothly derates close to 20 Nm rated
        for _ in range(300):  # 1.50 s
            out = lim.apply([40.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], dt=0.005)
        self.assertGreaterEqual(out[0], 20.0)
        self.assertLess(out[0], 22.5)

        # 3. Idle cooling restores burst capability
        for _ in range(600):  # 3.0 s
            lim.apply([0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], dt=0.005)
        out_cooled = lim.apply([40.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], dt=0.005)
        self.assertGreater(out_cooled[0], 35.0)

        # 4. Speed envelope cuts accelerating torque above 15 rad/s
        out_fast = lim.apply([15.0, -15.0, 0.0, 0.0], [16.0, 16.0, 0.0, 0.0], dt=0.005)
        self.assertEqual(out_fast[0], 0.0)
        self.assertEqual(out_fast[1], -15.0)  # braking still allowed

        # 5. Disabled burst clamps strictly at 20 Nm
        lim_rated = ThermalPeakTorqueLimiterScalar(enable_peak_burst=False)
        out_rated = lim_rated.apply([40.0, -40.0, 0.0, 0.0], [0.0] * 4, dt=0.005)
        self.assertEqual(out_rated[0], 20.0)
        self.assertEqual(out_rated[1], -20.0)

    def test_interface_dimensions_alignment(self) -> None:
        self.assertEqual(len(POLICY_JOINT_ORDER), 6)
        self.assertEqual(len(NOMINAL_MOTOR_ANGLES), 6)
        self.assertEqual(MUJOCO_CLOSED_JOINT_SIGNS, (1.0, 1.0, 1.0, 1.0, 1.0, -1.0))
        sim_src = (PROJECT_ROOT / "mujoco" / "sim2sim_climber.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("MUJOCO_CLOSED_JOINT_SIGNS", sim_src)
        export_src = (PROJECT_ROOT / "export_onnx" / "export_onnx.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("NUM_OBS = 25", export_src)
        self.assertIn("OBS_HISTORY_LEN = 5", export_src)
        self.assertIn("LATENT_DIM = 3", export_src)
        self.assertIn("NUM_ACTIONS = 6", export_src)
        cfg_src = (
            PROJECT_ROOT / "wheel_legged_gym" / "envs" / "climber" / "climber_config.py"
        ).read_text(encoding="utf-8")
        self.assertIn("num_observations = 25", cfg_src)
        self.assertIn("num_privileged_obs = 141", cfg_src)
        self.assertIn("obs_history_length = 5", cfg_src)
        self.assertIn("num_actions = 6", cfg_src)


if __name__ == "__main__":
    unittest.main()
