# CHASSIS 实机集成层（双策略 100 Hz + 1 kHz PD）

本目录把 `deployment/reference/` 的纯 C 双策略控制器接到
[seren-lomo/CHASSIS](https://github.com/seren-lomo/CHASSIS) 固件上。代码自包含，
不修改上游仓库；接入只需在 CHASSIS 里加一个模式分支和一次周期调用。

**尚未在真机验证。** `hardware_calibration.yaml` 仍是 `measured: false`，编码器到
模型关节角的偏移未标定，`rl_controller_enable()` 会因此在偏差过大时拒绝启动。

| 文件 | 作用 |
|---|---|
| `rl_port_config.h` | 实机常数、轴/符号映射、限幅、安全检查阈值 |
| `rl_controller_task.h/.c` | 36 维观测拼装、`dpc_step`、关节/轮 PD、力矩/电流换算、标定辅助 |
| `../reference/` | 生成权重与参考控制器（勿手改） |

编译依赖：`../reference/dual_policy_controller.c` 与
`../reference/generated/deployment_assets.c` 需要一起加入工程。

主机验证（无需 ARM 工具链）：

```bash
cd deployment/stm32/test && make check
```

它用 stub 头跑一遍标定、使能保护、指令斜坡、看门狗、限幅和遥测断言。

## 1. 调用与控制流

CHASSIS 的 `chassis_task()` 已经是 1 kHz 循环，顺序为
`UpdateMotorStatus → UpdateBodyStatus → UpdateLegStatus → ConsoleNormal → ChassisSendCmd`。
集成层插在 `ConsoleNormal` 之后、`ChassisSendCmd` 之前：

```c
if (CHASSIS.mode == CHASSIS_RL) {
    rl_controller_1khz(HAL_GetTick()); /* 100 Hz dpc_step + 1 kHz PD */
}
ChassisSendCmd();                      /* 现有函数负责真正发 CAN */
```

- 第 1、11、21… 个 1 ms 拍运行 `dpc_step`，中间 9 拍保持目标零阶采样，符合仿真口径。
- 1 kHz 拍用当前编码器角计算 PD，所以目标之间不插值。
- 入参是调用方的单调毫秒计数：两次调用间隔超过 `RL_WATCHDOG_TIMEOUT_MS`（50 ms）
  会立即清零并锁存 `RL_STATE_FAULT`。
- `rl_controller_set_command()` 只写目标，内部按 0.5 m/s² 与 4 rad/s² 在 1 kHz
  斜坡，阶跃不会直接进入 100 Hz 策略。
- 集成层不调用 `DmMitCtrlTorque` / `CanCmdDjiMotor`，避免和 `ChassisSendCmd` 重复发送。

## 2. 关节与轮的映射

CHASSIS 电机顺序（`ChassisInit`）：

| `joint_motor[]` | CAN1 ID | 位置 | `theta_transform` 输出 |
|---|---|---|---|
| 0 | 1 | 右腿 | `Phi1`（J3，方向 +1） |
| 1 | 2 | 右腿 | `Phi4`（J2，方向 +1） |
| 2 | 3 | 左腿 | `Phi4`（J0，方向 −1） |
| 3 | 4 | 左腿 | `Phi1`（J1，方向 −1） |

策略顺序是 `[left_link1, left_link_rear_1, right_link1, right_rear_link1]`，因此：

```c
q_model = rl_joint_model_sign[i] * Phi[i] + offset[i];
dq_model = rl_joint_model_sign[i] * dPhi[i];
tau_motor = rl_joint_model_sign[i] * rl_joint_direction[i] * tau_model;
```

`Phi` 直接从 `CHASSIS.fdb.leg[].joint` 读取；`UpdateLegStatus()` 已经调用过
`theta_transform()`，不要重复加一次偏置。`rl_joint_model_sign` 与 `offset` 目前是
占位值（`+1`、`0`），必须按第 6 节标定。

轮：策略顺序左、右，`wheel_motor[]` 顺序右、左，减速比 `15.764705882`，
半径 `0.055 m`，`0.00030064 Nm/count`。右轮在 MJCF 中轴反向，所以
`rl_wheel_model_sign = {+1, -1}`：

```c
v_forward = W_DIRECTION * motor.fdb.vel / reduction;       /* m/s */
dq_model  = wheel_model_sign * v_forward / wheel_radius;   /* rad/s */
tau_motor = wheel_model_sign * W_DIRECTION * tau_model;    /* Nm */
counts    = tau_motor / 0.00030064;                        /* clamp ±16384 */
```

`W_DIRECTION` 与 `wheel_motor[]` 下标交叉，代码里已按
`{left→wheel_motor[1], right→wheel_motor[0]}` 处理。

## 3. 需要加到 CHASSIS 的修改（共 5 处）

以下片段基于单 commit `高低腿长趴下`。

1. `Chassis/chassis_task.h` 的模式枚举：

```c
typedef enum {
    CHASSIS_POWERLESS = 1,
    CHASSIS_STAND_UP  = 2,
    CHASSIS_FREE      = 3,
    CHASSIS_selfon    = 4,
    CHASSIS_RL        = 5,
} ChassisMode_e;
```

2. `Chassis/chassis_task.c` 的 `ConsoleNormal()` 开关，放在 `CHASSIS_POWERLESS`
   分支后面。否则 `default` 会调用 `StopStand()` 把模式改回 `POWERLESS`：

```c
case CHASSIS_RL:
    return;
```

3. `ChassisSetMode()` 开头加早退，避免遥控器拨杆把 RL 模式踢掉：

```c
if (CHASSIS.mode == CHASSIS_RL) return;
```

4. `SendJointMotorCmd()` 的模式判断加入 RL，让它走 `DmMitCtrlTorque` 分支：

```c
if (CHASSIS.mode != CHASSIS_STAND_UP && CHASSIS.mode != CHASSIS_FREE &&
    CHASSIS.mode != CHASSIS_selfon && CHASSIS.mode != CHASSIS_RL)
```

5. `SendWheelMotorCmd()` 增加 RL 分支（现有实现只在 `CHASSIS_FREE` 下发）：

```c
if (CHASSIS.mode == CHASSIS_RL) {
    CanCmdDjiMotor(&hfdcan2, 0x200,
                   (int16_t)CHASSIS.wheel_motor[0].set.curr,
                   (int16_t)CHASSIS.wheel_motor[1].set.curr, 0, 0);
    return;
}
```

模式切换放在一个专门的上位机/调试命令里，顺序固定：

```c
rl_controller_init();                       /* 上电一次 */
/* 先用现有 CHASSIS 起立，站稳在 L0≈0.135 m */
if (rl_controller_enable() == 0) {          /* 失败返回 -1/-2，不要切模式 */
    CHASSIS.mode = CHASSIS_RL;
}
/* 退出 */
rl_controller_disable();
CHASSIS.mode = CHASSIS_POWERLESS;
```

## 4. 安全与失效

- 关节力矩取 `min(dpc_output.leg_torque_limit_nm, 35 Nm)`。70/70 运动回归是在
  40 Nm 下通过的，35 Nm 是对该上限的降额，不需要重跑；只有降到 20 Nm 这种明显
  改变力矩授权的值时，才需要重跑回归。
- 轮力矩上限取 `min(dpc_output.wheel_torque_limit_nm, 4.93 Nm)`，4.93 Nm 对应
  16384 count。
- 腿/轮速度超过 15 / 30 rad/s 且力矩继续加速时，输出 0（保留制动）。
- IMU 未就绪、任一电机离线、关节角非有限 → 立即清零并进入 `RL_STATE_FAULT`，
  不会自动恢复；`rl_controller_get_debug()->fault` 给出原因码。
- 1 kHz 入口带掉拍看门狗：调用间隔 >50 ms 直接清零并锁存 FAULT。
- 指令在 1 kHz 内按 0.5 m/s²、4 rad/s² 斜坡，阶跃不会直接进入策略。
- 首次架空测试用 `rl_controller_set_torque_scale(0.2f)` 把关节/轮限幅降到 20%，
  不需要改宏或重新编译；确认方向后恢复 `1.0f`。

## 5. 观测量的来源

| 观测 | 来源 |
|---|---|
| 姿态四元数 | `CHASSIS.imu->angle` (roll/pitch/yaw, rad) 按 ZYX 转四元数 |
| 角速度 | `CHASSIS.imu->gyro`，已是 base/IMU 系 rad/s |
| 关节角/速度 | `CHASSIS.fdb.leg[].joint.Phi1/Phi4` 与 `dPhi1/dPhi4` |
| 虚拟腿长 | `0.5·(leg[0].rod.L0 + leg[1].rod.L0)`（实机 FK 已算） |
| 髋高 | `0.023006 + 0.055 + 0.5·Σ L0·cos(π/2 − Phi0 + pitch)` |
| 平面速度 | 轮速平均后乘 `C[:,0]`，取前两维（base/IMU 系平面分量） |
| 平面位置 | 前进速度沿策略系航向积分（锚点 = 使能时刻） |
| 航向 | `atan2(R[1][0], R[0][0])`，`R = R_imu · chassis_axes` |

`dpc_default_params.chassis_axes` 已经包含 BMI088 的安装旋转，所以这里直接送
IMU 系姿态，不要再乘一次 `C`。站立时四元数约为 `[0, -0.5571, 0, 0.8304]`，
对应倾角 0；若送成单位四元数，倾角会是 1.18 rad 并立刻进入 GETUP。

注意平面速度的 2 维接口会丢掉倾斜安装产生的 z 分量；上机前用一段直线行走日志
核对 `obs[28:30]` 与仿真同速度下的数值，确认 `C` 的方向没有被反用。

## 6. 标定流程：编码器 → 仿真关节角

目标是把 `Phi1/Phi4` 映射到策略的 `q_model`。只需要一次站立姿态就能得到偏置；
符号和关节对应需要第二次测量确认。

CHASSIS 仓库里的 `J*_ANGLE_OFFSET` 已经把电机零位标到 `Phi`，这里要补的是 `Phi`
到 MuJoCo hinge 零位的偏移。仓库没有这个量，也没有实机姿态日志；把
`nominal_leg_q_rad` 直接当 `Phi` 会得到 L0≈0.45 m 或 0.04 m，都不是站立值，所以
必须在实机已知姿态下采集。

前置：架起或扶稳机器人，轮子离地；`CHASSIS.mode = CHASSIS_POWERLESS`；IMU 校准完成
（`g_imu_debug.calibration_done == 1`）。

1. **确认通道身份**。逐路给 DM8009 小力矩（≤3 Nm）正负脉冲，记录
   `joint_motor[i].fdb.pos` 的符号和实际关节运动方向，核对第 2 节的表。左右腿不能
   照抄符号。
2. **落位到标定姿态**。用现有起立流程把底盘站到 `rod.L0 = 0.135 m`、
   `rod.Phi0 ≈ π/2`、机身水平。左右腿都要满足，误差 <1°。
3. **采集偏置**。调用 `rl_controller_calibrate_standing()`，它执行
   `offset[i] = nominal_leg_q_rad[i] − sign[i]·Phi[i]`。用
   `rl_controller_get_debug()` 把 `leg_phi_rad`、`q_measured_rad`、`offsets_rad`
   一起打印/记录，此时 `q_model == [-0.256218, -0.656712, -0.256218, -0.656712]`。
4. **验证关节对应**。把同一个 `offset` 表写进 `rl_port_config.h`，把机器人抬到
   `L0 ≈ 0.30 m`，再调用一次 `rl_controller_calibrate_standing()`：
   - 若 `link1/link_rear_1` 与 `Phi1/Phi4` 对应正确，新的 `offset` 不会变化；
   - 若四个值出现成对交换（1↔2、3↔4 的偏差），把
     `rl_joint_motor_index` 与 `rl_joint_model_sign` 的对应关系互换后重测。
5. **验证符号**。调用 `rl_controller_set_torque_scale(0.2f)` 把限幅降到 20%，
   让策略处于 MOTION，用固定小动作 `a[0]=0.1` 点动一次，确认关节转动方向与
   MuJoCo 同姿态下一致；不一致就把该关节的 `rl_joint_model_sign` 取反并重做第 3 步。
6. **验证轮与里程计**。架空，给 `cmd_forward > 0`，确认两轮都向前转；然后落地
   缓慢前进，确认 `position_xy` 与真实位移同号、`dq_model` 左右符号正确。
7. **验证髋高**。站立时读 `rl_controller_output()->obs[34]`，应在 0 附近；否则调整
   `RL_HIP_HEIGHT_OFFSET_M`（当前由 `0.213006 − 0.055 − 0.135` 推得）。
8. **yaw**。IMU 的陀螺零偏已在 `imu_task` 标定，但绝对 yaw 会漂。静止 60 s 记录
   `dpc_output.heading` 漂移；dims 24–27 只用相对值，漂移只影响原地保持精度。

标定完成后，把四元组写回：

```c
const float rl_joint_model_offset_rad[RL_LEG_DIM] = { ... };  /* 第 3 步输出 */
```

任何一次改动都要重新做第 4、5 步。没有完成第 3–5 步前，`rl_controller_enable()`
会因为 `|q − nominal| > 0.35 rad` 返回 `-2`。

## 7. 已知未验证项

- 站立位姿下 `Phi1≈π, Phi4≈0`（`L1=0.210, L2=0.250, L5=0` 的实机 FK），与仿真的
  nominal 不在同一零位；这正是第 6 节要消除的常数偏移。
- 35 Nm 是 40 Nm 验收结果的降额，未单独跑回归；若要 20 Nm 必须重跑 70/70。
- 髋高、平面里程计、`RL_HIP_HEIGHT_OFFSET_M` 都只是候选估计。
- 母线欠压、驱动器故障、遥控失联仍由 CHASSIS 的 `StopStand()` 处理，未接入本层。
- 起身参考表按中心折叠姿态生成；实机折叠角差异大时需要换表，当前未实现。
