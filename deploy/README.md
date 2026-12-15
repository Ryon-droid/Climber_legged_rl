# Climber STM32 + CubeAI 实车部署说明

本目录提供与 [climber_policy.onnx.interface.json](../mujoco/climber_policy.onnx.interface.json) 及 [sim2sim_climber.py](../mujoco/sim2sim_climber.py) 严格对齐的 **C++17 零动态内存嵌入式部署库**，目标硬件为 **STM32 + CubeAI（裸机 / FreeRTOS）+ 4× 达妙 8009P + 2× M3508**。

---

## 1. 与 XYEGA 参考代码的关键区别（务必阅读）

1. **无需五连杆雅可比与在线气弹簧补偿**
   - Climber 采用同轴真实电机空间（Route A）训练，网络直接输出 `q1 / q4 / wheel` 控制目标，闭链 450N 气弹簧已在训练及 23-body MuJoCo 闭链仿真中内化。
   - **切勿**接入五连杆雅可比映射或额外叠加气弹簧力矩补偿。
2. **左右腿中位符号相同**
   - Climber 统一了左右腿 `+Y` 坐标系，四腿观测/位置环中位均为同号：
     `q1 = -0.256218 rad`, `q4 = -0.656712 rad`；双轮在策略系中均为 `+1 = 向前滚动`。
   - 实车上物理安装镜像造成的符号反转，**只在 `HardwareCalibration` 入口/出口处理一次**。
3. **当前已校准的参数（v7 Stable）**
   - 频率：控制层 **500 Hz** (`2 ms`)，RL 推理 **100 Hz** (每 5 拍 1 次)
   - 输入/输出：`obs[25]` + `obs_history[125]` (5 帧循环左移) → `actions[6]`
   - 缩放：`ang_vel * 0.25`，`cmd * [2.0, 0.25, 5.0]`，`qd * 0.05`
   - PD 与限幅：`pos_scale=0.5, vel_scale=12.0`，腿 `Kp=40.0, Kd=1.8`（额定 `20 Nm` / 峰值 `40 Nm` 热保护），轮 `Kv=0.25`（限幅 `±4.9 Nm`, 限速 `45 rad/s`）。

---

## 2. 目录结构与扩展方式

| 文件 | 作用 |
|---|---|
| [include/climber_params.hpp](include/climber_params.hpp) | 常量、索引枚举、多策略参数表、标定矩阵与安全配置 |
| [include/climber_math_core.hpp](include/climber_math_core.hpp) / [src/climber_math_core.cpp](src/climber_math_core.cpp) | 四元数重力投影、坐标旋转、25/125 观测构建、电机空间 PD 与 `ThermalPeakTorqueLimiter` |
| [include/climber_rl_policy.hpp](include/climber_rl_policy.hpp) / [src/climber_rl_policy_cubeai.cpp](src/climber_rl_policy_cubeai.cpp) | CubeAI 静态内存多模型推理调度（当前启用 `Stable`，预留 `Spin`/`Jump`/`Upstairs`） |
| [include/climber_hooks.hpp](include/climber_hooks.hpp) / [src/climber_hooks.cpp](src/climber_hooks.cpp) | **功率控制 Hook**（`IPowerController` + 轮端限幅默认实现）与 **翻倒自救 Hook**（`IRecoverController` + 5 状态机骨架） |
| [include/climber_controller.hpp](include/climber_controller.hpp) / [src/climber_controller.cpp](src/climber_controller.cpp) | 500Hz/100Hz 主控制器（模式切换清理、故障锁存、斜率限幅、CAN 通道映射） |
| [stm32_example/chassis_task_example.cpp](stm32_example/chassis_task_example.cpp) | FreeRTOS / 裸机 TIM 中断调用模板与 8009P/3508 转换说明 |
| [stm32_example/stm32_dcache_utils.hpp](stm32_example/stm32_dcache_utils.hpp) | Cortex-M7/H7 DMA D-Cache `Clean` / `Invalidate` 工具 |
| [TODO_MODULES.md](TODO_MODULES.md) | 距离完整可烧录实车固件仍需补充的模块清单与 M1~M4 联调里程碑 |

### 后续接入小陀螺 / 跳跃 / 上台阶模型步骤
1. 在 CubeMX X-CUBE-AI 中新增导入 `spin.onnx` / `jump.onnx` / `upstairs.onnx`，网络命名分别设为 `spin`、`jump`、`upstairs`。
2. 编译宏打开对应开关，例如 `-DCLIMBER_CUBEAI_ENABLE_SPIN=1`。
3. 在 [PolicyParamsTable](include/climber_params.hpp) 中将 `spinParams()` / `jumpParams()` / `upstairsParams()` 更新为新模型训练时的增益、指令范围和 `action_delay_500hz_ticks`。

---

## 3. STM32 CubeMX / CubeAI 移植避坑清单

1. **导入模型**：将 [climber_policy.onnx](../mujoco/climber_policy.onnx) 导入 CubeAI，网络名设为 `stable`，启用宏 `-DCLIMBER_USE_CUBEAI -DCLIMBER_CUBEAI_ENABLE_STABLE=1`。
2. **关闭 `FPU_IRQ` / 浮点异常中断**：避免推理过程中因下溢/不精确标志触发死机中断。
3. **拒绝 CubeAI 自动修改时钟树**：打开 CubeAI 界面弹窗提示修复时钟时选 **No**，生成代码后复查主频。
4. **保护 `syscalls.c`**：CubeMX 启用 CubeAI 重新生成代码可能删除 `syscalls.c`，建议改名并置于独立用户目录。
5. **DMA + D-Cache 一致性**（H7/F7 必看）：DMA 发送前调用 `climber_stm32::cleanDCacheForDmaTx(...)`，接收完成读取前调用 `invalidateDCacheForDmaRx(...)`。
6. **8009P 欠压保护硬件**：建议使用 8009P V3 硬件（或调低上位机欠压保护阈值）并配置大容值电解电容 + 固态继电器 + 超级电容。
7. **3508 减速箱与电流换算**：若使用 16.33:1 减速箱，务必将电流换算中的减速比设为 `16.33f`（原厂行星箱为 `19.2032f`）。

---

## 4. 实机标定与五步安全上机流程

### 零点与坐标系标定（上电前必做）
- **IMU 安装矩阵 `r_chassis_from_imu`**：手掰车身前倾（`+X` 朝下）、左倾（`+Y` 朝下）、左转（`+Z` 绕轴逆时针），核对转换后 `ang_vel_chassis` 与 `proj_gravity_chassis` 与标准底盘系（`+X` 前、`+Y` 左、`+Z` 上）符号一致。
- **电机零点与方向**：按照 `policy_q = wrapToPi((raw_q + motor_zero_offset_rad[i]) * motor_sign[i])` 标定 6 轴；令双轮朝前滚动时 `qd[kLeftWheel] > 0` 且 `qd[kRightWheel] > 0`，四腿 `q1 = -0.2562, q4 = -0.6567` 时处于标准站立构型。

### 分步调试顺序
1. **PC 黄金向量对拍**：运行 `tests/test_climber_deploy.cpp`，确认与 MuJoCo 误差 `< 1e-5`。
2. **悬空纯读取（`ChassisMode::Stop`）**：确认 6 电机在线、IMU 与编码器角度连续无跳变、无看门狗超时。
3. **吊装小指令（`SafetyConfig::safeBringup()`）**：启用 `20 Nm` 额定限幅与 `45°` 倾角自停，轻微手动扰动验证稳态回正与方向。
4. **保护绳地面站立与慢走**：检查静止轮速抖动、高度调节 `0.13 ~ 0.22 m`、`0.5 m/s` 低速移动及 `Stop` 瞬断。
5. **逐步放开极限（`SafetyConfig::competition()`）**：接入裁判系统功率控制，开启 `40 Nm` 峰值热限幅，逐步测试至 `2.0 m/s`、`2.0 rad/s` 与越障。
