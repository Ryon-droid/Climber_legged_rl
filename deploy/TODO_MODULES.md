# Climber STM32 完整实车固件待补充模块清单

本文档梳理从当前硬件无关部署核心（`deploy/`）到**可直接烧录上车运行的完整 STM32 固件**之间仍需补齐的全部模块与联调里程碑。

---

## 一、现状边界（已完成 vs 待接入）

### 已完成（`deploy/` 核心库，已通过闭链 MuJoCo 黄金向量对拍）
- **观测与数学链路**（[climber_math_core.cpp](src/climber_math_core.cpp)）：25 维观测构建、5 帧 125 维历史滑窗、四元数重力投影、`r_chassis_from_imu` 坐标系旋转。
- **执行层控制律**（[climber_math_core.cpp](src/climber_math_core.cpp)）：4×8009P 位置环 PD + `I²t` 热保护爆发表（额定 `20 Nm` / 峰值 `40 Nm` / 限速 `15 rad/s`）、2×3508 速度环（`±4.9 Nm` / 限速 `45 rad/s`）。
- **双频主调度与安全仲裁**（[climber_controller.cpp](src/climber_controller.cpp)）：500Hz 执行 + 100Hz 推理、模式切换历史清零、大倾角/掉线/超时/推理故障锁存（需 `Stop + clearFaults()` 复位）、力矩斜率限幅、CAN 通道映射。
- **扩展 Hook 骨架**：
  - CubeAI 多模型调度（[climber_rl_policy_cubeai.cpp](src/climber_rl_policy_cubeai.cpp)，已启用 `Stable`，预留 `Spin` / `Jump` / `Upstairs`）
  - 功率控制接口（[climber_hooks.hpp](include/climber_hooks.hpp)，`IPowerController` + `DefaultWheelPowerLimiter`）
  - 翻倒自救接口（[climber_hooks.hpp](include/climber_hooks.hpp)，`IRecoverController` + 5 状态 `DefaultRecoverFsm` 骨架）

### 当前缺失边界
- [chassis_task_example.cpp](stm32_example/chassis_task_example.cpp) 中的 `readBoardSensors()`、`readChassisCommand()`、`readPowerTelemetry()`、`sendCanMotorCommands()` 目前均为占位桩函数，尚未接入具体板级驱动与外部通信协议。

---

## 二、上车首跑必须补齐的 6 大模块（P0）

### 1. STM32CubeMX 底层工程与 X-CUBE-AI 模型生成
- **内容**：
  - 创建目标 MCU（如 STM32H723 / F407 等）CubeMX 工程，配置主频时钟树、CAN1/CAN2、SPI（板载 IMU）、UART+DMA（遥控器/裁判系统）、TIM（500Hz 硬件定时器或 FreeRTOS 2ms 任务）。
  - 使用 STM32CubeMX **X-CUBE-AI** 导入 [climber_policy.onnx](../mujoco/climber_policy.onnx)，网络名设为 `stable`，生成 `stable.c/.h`、`stable_data.c/.h` 及 CubeAI Runtime，编译时定义 `-DCLIMBER_USE_CUBEAI -DCLIMBER_CUBEAI_ENABLE_STABLE=1`。
- **移植硬约束**：
  - 关闭 `FPU_IRQ` 浮点异常中断；
  - 打开 CubeAI 界面拒绝其自动修改时钟树（选择 No）；
  - 保护 `syscalls.c` 避免 CubeMX 重新生成代码时被误删；
  - Cortex-M7/H7 启用 D-Cache 时，DMA TX 前调用 [cleanDCacheForDmaTx()](stm32_example/stm32_dcache_utils.hpp)，RX 前调用 `invalidateDCacheForDmaRx()`。

### 2. 遥控器 / 图传 / 云台指令接收与指令规划器（当前完全缺失）
- **通信解析与看门狗**：
  - 实现 DBUS（DT7/DR16 UART IDLE DMA）、图传链路（VT03/VT13）或上下板 CAN 通信接收；
  - 维护最近有效帧时间戳，超时未收到有效指令（如 `> 100 ms`）或拨杆处于急停档时，强制下发 `ChassisMode::Stop` 并清零速度。
- **指令映射与规划器（填充 `CommandInput`）**：
  - 摇杆死区处理、拨杆/按键映射到 `ChassisMode`（`Stop` / `Stable` / 预留 `Spin` / `Jump` / `Upstairs` / `LargeRecover`）；
  - **速度斜坡与限幅**：将原始遥控或云台期望速度按加减速斜坡平滑到 `[-2.0, 2.0] m/s`，高度平滑到 `[0.13, 0.22] m`（默认 `0.16 m`）；
  - **底盘跟随云台（Follow Mode）**：若由云台板控制方向，需在规划器中接入云台相对底盘 yaw 角的 PID 跟随环生成 `cmd.yaw_rate`。

### 3. IMU 底层驱动与姿态解算（AHRS）
- **硬件驱动**：完成板载 IMU（如 BMI088 / ICM42688）的 SPI + DMA 初始化、温漂/零偏上电静态校准及低通滤波。
- **姿态解算**：运行 Mahony / Madgwick / EKF 四元数融合，按 500Hz+ 输出 `gyro_imu[3]`（rad/s）和 `quat_imu_wxyz[4]`（`[w, x, y, z]`）。
- **对接字段**：填充 `RawSensorInput::gyro_imu`、`quat_imu_wxyz`、`imu_online`、`sensor_timestamp_ms`。

### 4. 8009P + M3508 CAN 协议收发与电机掉线检测
- **4× 达妙 8009P（同轴腿关节）**：
  - 实现使能帧（`0xFC`）、失能帧（`0xFD`）、清错/零点设置及 MIT 模式纯力矩控制帧打包（`p_des=0, v_des=0, kp=0, kd=0, t_ff = out.can_torques[ch]`）；
  - 实现 8009P 反馈帧解包，解析位置（rad）、速度（rad/s）、力矩反馈、温度与电机故障码。
- **2× M3508 + C620（驱动轮）**：
  - 解析 3508 反馈转速（rpm）与转子角度，换算为输出轴角速度：
    `omega_out = rpm * (2 * pi / 60) / actual_gear_ratio`（**务必核对实车减速比：`16.33` 或原厂 `19.2032`**）；
  - 使用 `wheelTorqueNmToM3508CurrentRaw()` 将 `out.can_torques[wheel]` 转为 `[-16384, 16384]` 电流指令并按 CAN ID（`0x200` / `0x1FF`）打包发送。
- **心跳看门狗**：为 6 颗电机分别记录最后接收时间戳，超时则置位 `RawSensorInput::motor_online[i] = false`，触发控制器 `kFaultMotorOffline` 安全卸力。

### 5. 实车 `HardwareCalibration` 逐轴参数标定
- 在 [chassis_task_example.cpp](stm32_example/chassis_task_example.cpp) 的 `buildRobotCalibration()` 中完成实车实测并写死（不可沿用默认值）：
  - `dof_to_channel[6]`：4×8009P + 2×3508 在 CAN1/CAN2 上的实际通道映射；
  - `motor_zero_offset_rad[6]`：用机械限位工装或导轮着地基准姿态，对比 SolidWorks 测量值填实偏置，使站立构型对应 `q1 = -0.256218 rad`, `q4 = -0.656712 rad`；
  - `motor_sign[6]`：逐个验证正转方向，保证双轮朝前滚时 `qd[kLeftWheel] > 0 && qd[kRightWheel] > 0`，四腿运动方向与 Unified URDF `+Y` 一致；
  - `r_chassis_from_imu[9]`：板载 IMU 安装方向到标准底盘系（`+X 前 / +Y 左 / +Z 上`）的 3×3 旋转矩阵，上电前手掰前倾/左倾/左转实测对齐。

### 6. 上电安全时序与硬件电源保护
- **硬件侧**：8009P 需配置大容值电解电容 + 固态继电器 + 超级电容，避免剧烈运动进欠压保护（建议使用 V3 硬件或上位机调低欠压阈值）。
- **软件状态机**：上电后先保持 `Stop` 并等待 IMU 零偏收敛与 6 电机心跳就绪 → 再使能 8009P → 确认遥控器在线后允许解锁；任何时刻触发 `latchedFaults()` 或遥控失联立即发失能/零力矩帧。

---

## 三、完整赛场版进阶模块（P1）

### 7. 裁判系统 + 超级电容通信与真实功率控制
- 完成裁判系统串口协议解包（实时底盘功率、缓冲能量 `buffer_energy_j`、功率上限 `referee_power_limit_w`）与超级电容 CAN 报文解析（电容电压 `supercap_voltage_v`、能量百分比），填入 `PowerTelemetry`（置 `telemetry_valid = true`）。
- 继承 [IPowerController](include/climber_hooks.hpp)，将 `DefaultWheelPowerLimiter` 升级为 **HKUST RLS 在线损耗辨识 + 轮端功率裁剪**（保持“只裁轮端力矩与速度指令、不干扰腿部平衡”原则）。

### 8. 翻倒自救（`LargeRecover`）实车力矩标定
- [DefaultRecoverFsm](src/climber_hooks.cpp) 已实现 5 状态转移骨架（`FinalStand ↔ PositiveSwing ↔ PositiveSecondSwing` / `NegativeSwing ↔ NegativeSecondSwing`），但输出力矩当前默认清零。
- 需结合实车滚转/俯仰角度与机械限位，补全或覆写 `IRecoverController::computeRecoverTorques()` 的 8009P 摆腿角速度 PI 与目标腿长力矩，先在保护垫上单腿/双腿逐项调试。

### 9. 专项动作训练与 CubeAI 多模型集成
- 当前 `v7` 模型负责通用移动、±2 m/s 加减速、±2 rad/s 转向、变高度与地形适应；以下动作需单独训练专项 RL 策略并部署：
  1. `Spin`（高速小陀螺）
  2. `Jump`（原地/行进间跳跃，若需自动起跳可加配 TOF 测距触发逻辑）
  3. `Upstairs`（高台阶攀爬专项）
- **集成步骤**：训练导出 ONNX → CubeMX 生成 `spin`/`jump`/`upstairs` 源码 → 开启对应 `CLIMBER_CUBEAI_ENABLE_*=1` → 在 [PolicyParamsTable](include/climber_params.hpp) 填实对应策略增益与可选延迟参数。

### 10. 100Hz 实车黑匣子遥测与调参通道
- 通过串口 DMA（VOFA+）、SEGGER RTT 或 USB CDC 以 100Hz 上传关键帧：
  - `ang_vel_chassis`、`proj_gravity`、`cmd`、`q[6]`、`qd[6]`、`actions[6]`、`can_torques[6]`、`leg_heat[4]`、`tilt_deg`、`fault_flags`；
- 用于实机首次落地回放分析与实车参数辨识（如电机滞后、磨擦、云台负载质心偏移），反哺下一版仿真微调。

---

## 四、推荐开发与联调里程碑

| 阶段 | 目标 | 必含模块 | 验收标准 |
|---|---|---|---|
| **M1 通信自检** | 板端硬件通联 | 模块 1, 3, 4, 5 | `Stop` 模式下 6 电机与 IMU 在线无掉线，手摇各轴与机身倾角符号 100% 正确 |
| **M2 吊装闭环** | CubeAI 实时推理与方向校验 | 模块 1~6 + `safeBringup()` | 500Hz 控制不丢拍、推理耗时 `< 2 ms`，吊装微推车身向正确方向回正，遥控急停毫秒级卸力 |
| **M3 保护绳落地** | 平地站立与低速行走 | 模块 1~6 + 模块 10 | 原地站立无剧烈抖动，高度 `0.13 ↔ 0.22 m` 切换平滑，实现 `0.5~1.5 m/s` 行走与转向 |
| **M4 赛场全功能** | 满功率、越障、自救与多模态 | 模块 7, 8, 9（`competition()`） | 不超裁判系统功率且不进 8009P 欠压保护，支持高速运动、翻倒自救及专项动作切换 |
