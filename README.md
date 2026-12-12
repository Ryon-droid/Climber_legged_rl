# Climber 2.0 轮腿强化学习工程 (`climber_rl`)

本项目基于复旦大学星云 EGA 战队开源的 `fudan_rl_wheel_leg` (`plane/` 分支) 的 **Isaac Gym + `rsl_rl` (`ActorCriticSequence`)** 训练框架，针对 **Climber** 轮腿机器人完成物理参数对齐、闭链等效动力学嵌入（2R 虚拟功 + 450 N 气弹簧 + 8009P 热峰值限幅）以及闭链 MuJoCo `sim2sim` 验证链条。

---

## 1. 核心架构设计（路线 A：Isaac Gym 内嵌闭链等效，部署免补偿）

- **网络结构与算法**：沿用复旦 `ActorCriticSequence`（`Actor [128, 64, 32]` + `Critic [256, 128, 64]` + 5 帧历史 `Encoder [128, 64] -> 3 维 latent`，ELU 激活）+ 特权信息非对称 PPO（观测 25 维、特权观测 141 维、历史 125 维、动作 6 维）。
- **物理与控制空间对齐**：
  - Isaac Gym (PhysX) 使用底盘坐标系对齐后的 2R 串联代理 URDF（`resources/robots/climber/urdf/climber_proxy_aligned.urdf`），确保机器人在平地复位时即处于水平姿态（`+X` 向前、`+Y` 向左、`+Z` 向上）。
  - 策略 **直接观测并控制实机同轴 4 台 8009P + 2 台 3508 轮毂电机**：
    `[left_link1_joint (q1_L), left_link_rear_1_joint (q4_L), left_link_3_joint (W_L), right_link1_joint (q1_R), right_rear_link1_joint (q4_R), right_link_3_joint (W_R)]`。
  - 环境内部利用 GPU 向量化多项式（`closure_map.json` 与 `proxy_gravity_comp.json`）在每个物理子步完成 `(q1, q4) <-> (q1, q2)` 与虚拟功力矩映射，并自动叠加 **450 N 气弹簧等效膝关节力矩** 与 **重力残差补偿**。
  - **优点**：在闭链 MuJoCo (`climber_closed.xml`) 与实机 STM32 部署时，策略输出的 PD 目标可直接发给 8009P / 3508，**无需在线求解闭链雅可比或人工扣除 450 N 气弹簧**。

---

## 2. Climber 已核实物理参数（提取自 `Climber_legged_rl`）

| 参数项 | 数值 | 备注 |
|---|---|---|
| 整机总质量 | `16.463457 kg` | `base=12.7 kg`，`link2=0.89 kg`，轮组件 `0.54 kg/侧` |
| 轮半径 / 轮距 | `0.056 m` (名义) / `0.4216 m` | 半轮距 `0.2108 m` |
| 站立基准姿态 | `q1 = -0.256218 rad`, `q4 = -0.656712 rad` (`q2 = -0.196419 rad`) | 电机轴中点到轮心侧视距离 `0.135 m`，底盘原点高度 `~0.153 m` |
| 闭链工作区间 | `q2 ∈ [-0.75, 0.16] rad` | 对应机身高度约 `0.13 – 0.22 m` |
| 气弹簧规格 | `450 N` 恒力推力 | 有效行程 `155 – 208 mm` (`53 mm`)；训练随机化 `±10%` |
| 腿部电机 (8009P × 4) | 额定 `20 N·m`，短时峰值 `40 N·m`，限速 `15 rad/s` | I²t 热窗口 `0.6 s`（40 N·m），冷却时间 `2.4 s`；超 20 N·m 软惩罚 |
| 轮毂电机 (3508 × 2) | 限幅 `4.9 N·m`，限速 `45 rad/s` | 减速比 `268:17` |
| 控制频率与 PD | 仿真 `200 Hz` (`dt=0.005`), 策略 `100 Hz` (`decimation=2`) | `leg_kp=40.0, leg_kd=1.5, wheel_kv=0.3`；`pos_scale=0.5, vel_scale=15.0` |
| 关节阻尼与转子惯量 | `armature`: hip `0.004`, knee `0.0062`, wheel `0.002` | `damping`: hip `0.1`, knee `0.2`, wheel `0.05` |

---

## 3. GPU 训练服务器安装与运行指南

### 3.1 环境准备（Ubuntu + NVIDIA GPU）

```bash
conda create -n climber_rl python=3.8 -y
conda activate climber_rl

# 1. 安装 CUDA 版 PyTorch 与 Isaac Gym Preview 4
cd ~/isaacgym/python && pip install -e .

# 2. 安装本项目
cd /home/lsx/wheel_leg2.0/climber_rl
pip install -e .
```

### 3.2 第一阶段：平地运动训练（`climber` 任务）

```bash
export PYTHONPATH=$PWD:$PYTHONPATH
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

# 从头训练
python wheel_legged_gym/scripts/train.py --task=climber --headless

# 指定 GPU / 并行环境数
python wheel_legged_gym/scripts/train.py --task=climber --headless --num_envs=4096 --sim_device=cuda:0 --rl_device=cuda:0

# TensorBoard 查看曲线与热峰值统计（thermal_mean_heat, max_leg_torque_nm）
tensorboard --logdir logs --port 8080
```

### 3.3 Isaac Gym 可视化测试（Play）

```bash
python wheel_legged_gym/scripts/play.py --task=climber --load_run=<运行目录名> --checkpoint=5000
```

### 3.4 第二阶段：开启地形课程与推扰（进阶）

平地跑稳后，在 `wheel_legged_gym/envs/climber/climber_config.py` 中将以下两项打开，并用 `--resume` 接续训练：
1. `terrain.mesh_type = "trimesh"`（已预配斜坡、台阶与离散障碍比例 `[0.2, 0.2, 0.2, 0.1, 0.2, 0.1]`）
2. `domain_rand.push_robots = True`

---

## 4. ONNX 导出与闭链 MuJoCo Sim2Sim

```bash
# 导出 ONNX 与同级 .interface.json 契约文件
python export_onnx/export_onnx.py --load_run=<运行目录名> --checkpoint=5000 --out mujoco/climber_policy.onnx

# 闭链 MuJoCo 交互验证（使用完整 23 刚体 + 6 闭链 + 450N 气弹簧模型）
python mujoco/sim2sim_climber.py --onnx mujoco/climber_policy.onnx

# 无模型零动作 PD 站立动力学验证（headless）
python mujoco/sim2sim_climber.py --zero-policy --headless --steps 500
```

---

## 5. 本地校验

```bash
python3 tools/build_aligned_urdf.py
python3 -m unittest discover -s tests -v
```
