// =============================================================================
// STM32 (CubeMX + CubeAI) Integration Example for Climber Wheel-Leg Robot
// Hardware: 4x DM 8009P Coaxial Leg Motors + 2x M3508 Wheel Motors
// Note: This is an integration template. Wire the BSP motor/IMU/referee getters
//       to your own CubeMX CAN / SPI / UART drivers before compiling in Firmware.
// =============================================================================

#include <cmath>
#include <cstdint>

#include "climber_controller.hpp"
#include "climber_hooks.hpp"
#include "climber_params.hpp"
#include "climber_rl_policy.hpp"
#include "stm32_dcache_utils.hpp"

using namespace climber_deploy;

namespace {

// ---------- Static Zero-Heap Instances ----------
DefaultWheelPowerLimiter g_power_limiter;
DefaultRecoverFsm g_recover_fsm;
ClimberController g_controller;

volatile bool g_tick_500hz_flag = false;

// Example M3508 current conversion (verify gear ratio on your robot!):
//   3508 torque constant Kt ~= 0.3 N*m/A (at output shaft for standard 19.2:1 gearbox)
//   or Kt_rotor ~= 0.01562 N*m/A * gearbox_ratio (e.g., 16.33 or 19.2).
//   CAN int16 command range: [-16384, +16384] maps to [-20 A, +20 A].
constexpr float kM3508KtRotorNmPerAmp = 0.01562f;
constexpr float kM3508GearRatio = 16.33f;  // Change to 19.2032f if using stock C620 planetary gearbox
constexpr float kM3508CurrentToRaw = 16384.0f / 20.0f;

static inline int16_t wheelTorqueNmToM3508CurrentRaw(float torque_nm) {
    const float kt_out = kM3508KtRotorNmPerAmp * kM3508GearRatio;
    const float amps = torque_nm / kt_out;
    const float raw = MathCore::clipf(amps * kM3508CurrentToRaw, -16384.0f, 16384.0f);
    return static_cast<int16_t>(std::lround(raw));
}

// Placeholder BSP hooks (replace with your CAN/IMU/Remote/Referee drivers)
RawSensorInput readBoardSensors(uint32_t now_ms) {
    RawSensorInput raw{};
    raw.sensor_timestamp_ms = now_ms;
    raw.imu_online = true;
    // 1. Read IMU gyro (rad/s) and quaternion [w, x, y, z]
    // 2. Fill raw_q_policy_order & raw_qd_policy_order in DofIndex order:
    //    [kLeftFront, kLeftRear, kLeftWheel, kRightFront, kRightRear, kRightWheel]
    // 3. Convert M3508 rotor rpm -> output rad/s: rpm * (2*pi/60) / kM3508GearRatio
    return raw;
}

CommandInput readChassisCommand() {
    CommandInput cmd{};
    cmd.vx = 0.0f;
    cmd.yaw_rate = 0.0f;
    cmd.height = 0.16f;
    cmd.mode = ChassisMode::Stop;
    return cmd;
}

PowerTelemetry readPowerTelemetry() {
    PowerTelemetry p{};
    p.telemetry_valid = false;  // Set true once referee & supercap CAN feedback are online
    return p;
}

void sendCanMotorCommands(const ControlOutput& out) {
    // out.can_torques[0..5] are indexed by HardwareCalibration::dof_to_channel:
    //   [0] Left Front 8009P (MIT pure-torque: kp=0, kd=0, t_ff = can_torques[0])
    //   [1] Right Front 8009P (MIT pure-torque: kp=0, kd=0, t_ff = can_torques[1])
    //   [2] Right Rear 8009P (MIT pure-torque: kp=0, kd=0, t_ff = can_torques[2])
    //   [3] Left Rear 8009P (MIT pure-torque: kp=0, kd=0, t_ff = can_torques[3])
    //   [4] Right Wheel M3508 -> wheelTorqueNmToM3508CurrentRaw(out.can_torques[4])
    //   [5] Left Wheel M3508  -> wheelTorqueNmToM3508CurrentRaw(out.can_torques[5])
    //
    // Note: Do NOT re-run five-bar Jacobian or gas-spring compensation here;
    //       Climber RL outputs direct coaxial torques in real motor space.
    (void)wheelTorqueNmToM3508CurrentRaw(out.can_torques[MotorChannel::kCanLeftWheel]);
    (void)wheelTorqueNmToM3508CurrentRaw(out.can_torques[MotorChannel::kCanRightWheel]);
}

HardwareCalibration buildRobotCalibration() {
    HardwareCalibration cal = HardwareCalibration::identity();

    // 1. Measure physical zero offsets in SolidWorks / on calibration jig:
    //    policy_q = wrapToPi((raw_q + motor_zero_offset_rad[i]) * motor_sign[i])
    cal.motor_zero_offset_rad = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // 2. Match hardware motor positive rotation vs Climber policy +Y convention:
    //    (e.g., mirrored right wheel / mirrored 8009P stator gets -1.0f)
    cal.motor_sign = {1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f};

    // 3. IMU mounting orientation -> standard chassis frame (+X fwd, +Y left, +Z up)
    cal.r_chassis_from_imu = {
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 1.0f,
    };

    return cal;
}

}  // namespace

// Call once at startup after CAN/IMU initialization
extern "C" void Climber_Init(void) {
    // 1. Start with SafetyConfig::safeBringup() (20 Nm leg cap, 45 deg tilt cutoff)
    // 2. Switch to SafetyConfig::competition() (40 Nm thermal burst) after bench validation
    const HardwareCalibration cal = buildRobotCalibration();
    const SafetyConfig safety = SafetyConfig::safeBringup();

#ifdef CLIMBER_USE_CUBEAI
    g_controller.init(
        &CubeAiRlPolicy::getInstance(), cal, safety, &g_power_limiter, &g_recover_fsm);
#endif
}

// =============================================================================
// Option A: FreeRTOS 500Hz Real-Time Task (2 ms period)
// =============================================================================
#ifdef USE_FREERTOS_TASK
#include "FreeRTOS.h"
#include "task.h"

extern "C" void Climber_ControlTask(void* argument) {
    (void)argument;
    TickType_t last_wake = xTaskGetTickCount();
    const TickType_t period_ticks = pdMS_TO_TICKS(2);

    for (;;) {
        vTaskDelayUntil(&last_wake, period_ticks);
        const uint32_t now_ms = HAL_GetTick();
        const RawSensorInput raw = readBoardSensors(now_ms);
        const CommandInput cmd = readChassisCommand();
        const PowerTelemetry pwr = readPowerTelemetry();

        if (cmd.mode == ChassisMode::Stop && g_controller.latchedFaults() != kFaultNone) {
            g_controller.clearFaults(cmd.mode);
        }

        const ControlOutput out = g_controller.step500Hz(now_ms, raw, cmd, pwr);
        sendCanMotorCommands(out);
    }
}
#endif

// =============================================================================
// Option B: Bare-Metal 500Hz Hardware Timer + Main Loop Execution
// =============================================================================
// Call from TIMx 500Hz interrupt handler (do NOT run neural net inside ISR):
extern "C" void Climber_On500HzTimerIRQ(void) {
    g_tick_500hz_flag = true;
}

// Poll in bare-metal while(1) loop:
extern "C" void Climber_PollBareMetal(uint32_t now_ms) {
    if (!g_tick_500hz_flag) {
        return;
    }
    g_tick_500hz_flag = false;

    const RawSensorInput raw = readBoardSensors(now_ms);
    const CommandInput cmd = readChassisCommand();
    const PowerTelemetry pwr = readPowerTelemetry();

    if (cmd.mode == ChassisMode::Stop && g_controller.latchedFaults() != kFaultNone) {
        g_controller.clearFaults(cmd.mode);
    }

    const ControlOutput out = g_controller.step500Hz(now_ms, raw, cmd, pwr);
    sendCanMotorCommands(out);
}
