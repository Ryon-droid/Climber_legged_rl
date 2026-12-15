#pragma once

#include <array>
#include <cstdint>

namespace climber_deploy {

// ==================== Core Dimensions & Rates ====================
inline constexpr uint8_t kObsSize = 25U;
inline constexpr uint8_t kObsHistoryFrames = 5U;
inline constexpr uint8_t kObsHistorySize = kObsSize * kObsHistoryFrames;  // 125
inline constexpr uint8_t kActionSize = 6U;
inline constexpr uint8_t kDofCount = 6U;
inline constexpr uint8_t kLegDofCount = 4U;

inline constexpr uint32_t kControlFreqHz = 500U;
inline constexpr float kControlDt = 0.002f;
inline constexpr uint32_t kInferenceFreqHz = 100U;
inline constexpr uint32_t kInferenceDecimation = 5U;

inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kDegToRad = kPi / 180.0f;
inline constexpr float kRadToDeg = 180.0f / kPi;

inline constexpr float kClipObs = 100.0f;
inline constexpr float kClipActions = 100.0f;

// Observation normalization scales matching climber_policy.onnx.interface.json
inline constexpr float kObsScaleAngVel = 0.25f;
inline constexpr float kObsScaleDofPos = 1.0f;
inline constexpr float kObsScaleDofVel = 0.05f;

// Nominal coaxial motor standing angles (rad) in unified Climber policy space
inline constexpr float kNominalQ1 = -0.25621800057774f;
inline constexpr float kNominalQ4 = -0.656712054312427f;

// ==================== Index Layouts ====================
// Policy DOF order (fixed across training, ONNX, MuJoCo, and deployment core)
enum DofIndex : uint8_t {
    kLeftFront = 0,   // left_link1_joint
    kLeftRear = 1,    // left_link_rear_1_joint
    kLeftWheel = 2,   // left_link_3_joint
    kRightFront = 3,  // right_link1_joint
    kRightRear = 4,   // right_rear_link1_joint
    kRightWheel = 5,  // right_link_3_joint
};

// Indices within the 6-DOF vector corresponding to the 4 leg joints in obs[9..12]
inline constexpr std::array<uint8_t, kLegDofCount> kObsLegDofIndices = {
    DofIndex::kLeftFront,
    DofIndex::kLeftRear,
    DofIndex::kRightFront,
    DofIndex::kRightRear,
};

// Physical CAN bus channel order (remappable via HardwareCalibration::dof_to_channel)
enum MotorChannel : uint8_t {
    kCanLeftFront = 0,
    kCanRightFront = 1,
    kCanRightRear = 2,
    kCanLeftRear = 3,
    kCanRightWheel = 4,
    kCanLeftWheel = 5,
};

// ==================== Operating Modes & Models ====================
enum class ChassisMode : uint8_t {
    Stop = 0,
    Stable = 1,
    Spin = 2,
    Jump = 3,
    Upstairs = 4,
    LargeRecover = 5,
};

enum class ModelId : uint8_t {
    Stable = 0,
    Spin = 1,
    Jump = 2,
    Upstairs = 3,
};

// ==================== Policy Parameters ====================
struct PolicyParams {
    std::array<float, kDofCount> nominal_dof_pos;
    std::array<float, kLegDofCount> obs_nominal_leg_pos;
    std::array<float, 3> cmd_scale;       // [vx, yaw_rate, height]
    std::array<float, 2> cmd_vx_range;    // [min, max] m/s
    std::array<float, 2> cmd_yaw_range;   // [min, max] rad/s
    std::array<float, 2> cmd_height_range;// [min, max] m
    float pos_action_scale;
    float vel_action_scale;
    float leg_kp;
    float leg_kd;
    float wheel_kv;
    float leg_rated_torque;
    float leg_peak_torque;
    float leg_peak_window_s;
    float leg_cool_time_s;
    float leg_speed_limit;
    float wheel_torque_limit;
    float wheel_speed_limit;
    uint8_t action_delay_500hz_ticks;     // Optional 500Hz execution delay (0 = none)
};

class PolicyParamsTable {
public:
    static PolicyParams stableParams() {
        return {
            {kNominalQ1, kNominalQ4, 0.0f, kNominalQ1, kNominalQ4, 0.0f},
            {kNominalQ1, kNominalQ4, kNominalQ1, kNominalQ4},
            {2.0f, 0.25f, 5.0f},
            {-2.0f, 2.0f},
            {-2.0f, 2.0f},
            {0.13f, 0.22f},
            0.5f,   // pos_action_scale_rad
            12.0f,  // vel_action_scale_rad_s
            40.0f,  // leg_kp
            1.8f,   // leg_kd
            0.25f,  // wheel_kv
            20.0f,  // leg_rated_torque_nm
            40.0f,  // leg_peak_torque_nm
            0.6f,   // leg_peak_window_s
            2.4f,   // leg_cool_time_s
            15.0f,  // leg_speed_limit_rad_s
            4.9f,   // wheel_torque_limit_nm
            45.0f,  // wheel_speed_limit_rad_s
            0U,     // action_delay_500hz_ticks
        };
    }

    static PolicyParams spinParams() {
        // TODO: Update gains/ranges/delay after training a dedicated Spin RL policy.
        PolicyParams p = stableParams();
        return p;
    }

    static PolicyParams jumpParams() {
        // TODO: Update gains/ranges after training a dedicated Jump RL policy.
        PolicyParams p = stableParams();
        return p;
    }

    static PolicyParams upstairsParams() {
        // TODO: Update gains/ranges after training a dedicated Upstairs RL policy.
        PolicyParams p = stableParams();
        return p;
    }

    static PolicyParams get(ChassisMode mode) {
        switch (mode) {
            case ChassisMode::Spin:
                return spinParams();
            case ChassisMode::Jump:
                return jumpParams();
            case ChassisMode::Upstairs:
                return upstairsParams();
            case ChassisMode::Stable:
            case ChassisMode::Stop:
            case ChassisMode::LargeRecover:
            default:
                return stableParams();
        }
    }
};

// ==================== Hardware Calibration ====================
// Converts raw hardware readings (encoder angles/velocities, IMU orientation)
// into the unified Climber policy frame (+X fwd, +Y left, +Z up; all motors +Y).
// Convention:
//   policy_q  = wrapToPi((raw_q + motor_zero_offset_rad[i]) * motor_sign[i])
//   policy_qd = raw_qd * motor_sign[i]
//   policy_tau -> can_tau[dof_to_channel[i]] = policy_tau[i] * motor_sign[i]
struct HardwareCalibration {
    std::array<float, kDofCount> motor_sign{1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    std::array<float, kDofCount> motor_zero_offset_rad{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    std::array<uint8_t, kDofCount> dof_to_channel{
        MotorChannel::kCanLeftFront,
        MotorChannel::kCanLeftRear,
        MotorChannel::kCanLeftWheel,
        MotorChannel::kCanRightFront,
        MotorChannel::kCanRightRear,
        MotorChannel::kCanRightWheel,
    };
    // Row-major 3x3 rotation matrix mapping IMU frame vectors into standard chassis frame
    std::array<float, 9> r_chassis_from_imu{
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 1.0f,
    };

    static HardwareCalibration identity() {
        return HardwareCalibration{};
    }

    // Matches mujoco/assets/climber_closed.xml + sim2sim_climber.py conventions:
    // - right wheel spins around -Y in MJCF -> motor_sign[kRightWheel] = -1
    // - r_chassis_from_cad = R_CAD_FROM_CHASSIS^T
    // - 1:1 channel indices matching DOF order for direct vector replay
    static HardwareCalibration mujocoClosedDefault() {
        HardwareCalibration cal;
        cal.motor_sign = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -1.0f};
        cal.dof_to_channel = {0U, 1U, 2U, 3U, 4U, 5U};
        cal.r_chassis_from_imu = {
            -0.3792615961988867f,  0.0f, -0.925289490726374f,
             0.0f,                -1.0f,  0.0f,
            -0.925289490726374f,   0.0f,  0.3792615961988867f,
        };
        return cal;
    }
};

// ==================== Safety Configuration ====================
struct SafetyConfig {
    bool enable_peak_burst = false;       // Start false (20 Nm) on first real-robot bring-up
    float max_tilt_deg = 50.0f;           // Soft emergency cutoff above this body tilt angle
    float torque_step_limit_nm = 10.0f;   // Max delta torque per 500Hz tick (<=0 disables slew clamp)
    uint32_t sensor_timeout_ms = 50U;     // Watchdog timeout for stale IMU/encoder packets
    bool auto_recover_on_fall = false;    // Optional auto-switch to LargeRecover if true
    float auto_recover_pitch_rad = 1.2f;

    static SafetyConfig safeBringup() {
        SafetyConfig cfg;
        cfg.enable_peak_burst = false;
        cfg.max_tilt_deg = 45.0f;
        cfg.torque_step_limit_nm = 10.0f;
        cfg.sensor_timeout_ms = 50U;
        cfg.auto_recover_on_fall = false;
        return cfg;
    }

    static SafetyConfig competition() {
        SafetyConfig cfg;
        cfg.enable_peak_burst = true;
        cfg.max_tilt_deg = 65.0f;
        cfg.torque_step_limit_nm = 10.0f;
        cfg.sensor_timeout_ms = 50U;
        cfg.auto_recover_on_fall = false;
        return cfg;
    }
};

}  // namespace climber_deploy
