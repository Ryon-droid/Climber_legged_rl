#pragma once

#include <array>
#include <cstdint>

#include "climber_params.hpp"

namespace climber_deploy {

struct RawSensorInput {
    std::array<float, 3> gyro_imu{0.0f, 0.0f, 0.0f};                 // rad/s in IMU frame
    std::array<float, 4> quat_imu_wxyz{1.0f, 0.0f, 0.0f, 0.0f};      // World->IMU quaternion [w,x,y,z]
    std::array<float, kDofCount> raw_q_policy_order{};               // rad, ordered by DofIndex
    std::array<float, kDofCount> raw_qd_policy_order{};              // rad/s, ordered by DofIndex
    std::array<bool, kDofCount> motor_online{true, true, true, true, true, true};
    uint32_t sensor_timestamp_ms = 0U;
    bool imu_online = true;
};

struct CommandInput {
    float vx = 0.0f;            // Forward velocity (m/s)
    float yaw_rate = 0.0f;      // Yaw angular velocity (rad/s, +left)
    float height = 0.16f;       // Target chassis height (m)
    ChassisMode mode = ChassisMode::Stop;
};

// Stateful I^2 * t thermal burst limiter matching Python ThermalPeakTorqueLimiterScalar
class ThermalPeakTorqueLimiter {
public:
    ThermalPeakTorqueLimiter() = default;

    void configure(
        float rated_torque,
        float peak_torque,
        float peak_window_s,
        float cool_time_s,
        float speed_limit,
        float derate_margin = 0.15f);

    void reset();

    float availableLimit(uint8_t idx, bool enable_peak_burst) const;

    void apply(
        const std::array<float, kLegDofCount>& torques,
        const std::array<float, kLegDofCount>& velocities,
        float dt,
        bool enable_peak_burst,
        std::array<float, kLegDofCount>& out_torques);

    const std::array<float, kLegDofCount>& heat() const { return heat_; }

private:
    float rated_torque_ = 20.0f;
    float peak_torque_ = 40.0f;
    float peak_window_s_ = 0.6f;
    float cool_time_s_ = 2.4f;
    float speed_limit_ = 15.0f;
    float derate_margin_ = 0.15f;
    std::array<float, kLegDofCount> heat_{0.0f, 0.0f, 0.0f, 0.0f};
};

class MathCore {
public:
    MathCore() = default;

    static float wrapToPi(float angle);
    static float clipf(float value, float lower, float upper);

    static std::array<float, 3> rotateVec3(
        const std::array<float, 9>& r_row_major,
        const std::array<float, 3>& v);

    // Returns R^T * [0, 0, -1] for unit quaternion [w, x, y, z]
    static std::array<float, 3> computeProjectedGravity(
        const std::array<float, 4>& quat_wxyz);

    // Converts raw IMU & motor measurements into unified Climber policy coordinates
    void updateSensors(const RawSensorInput& raw, const HardwareCalibration& cal);

    // Direct bypass for Sim2Sim golden-vector verification (inputs already in chassis/policy frame)
    void updateSensorsDirect(
        const std::array<float, 3>& ang_vel_chassis,
        const std::array<float, 3>& proj_gravity_chassis,
        const std::array<float, kDofCount>& q_policy,
        const std::array<float, kDofCount>& qd_policy);

    // Packs the 25-D RL observation vector using current last_actions_
    void buildObservation(
        const CommandInput& cmd,
        const PolicyParams& params,
        std::array<float, kObsSize>& obs) const;

    // Updates 125-D sliding history [t-4, t-3, t-2, t-1, t].
    // On first call after reset, repeats current_obs 5 times.
    void updateObservationHistory(const std::array<float, kObsSize>& current_obs);

    // Stores clipped actions as last_actions_ after inference
    void commitPolicyAction(const std::array<float, kActionSize>& raw_actions);

    // Computes policy-space torques (N*m) for all 6 DOFs with optional delay, PD,
    // leg thermal burst limiter, and wheel torque/overspeed limits.
    void computePolicyTorques(
        const std::array<float, kActionSize>& actions,
        const PolicyParams& params,
        float dt,
        bool enable_peak_burst,
        std::array<float, kDofCount>& policy_torques);

    static std::array<float, kDofCount> mapPolicyTorquesToCan(
        const std::array<float, kDofCount>& policy_torques,
        const HardwareCalibration& cal);

    void resetHistoryAndActions();
    void resetActionDelay();
    void resetThermalState();

    const std::array<float, 3>& angVelChassis() const { return ang_vel_chassis_; }
    const std::array<float, 3>& projectedGravityChassis() const { return proj_gravity_chassis_; }
    const std::array<float, kDofCount>& jointAngles() const { return q_; }
    const std::array<float, kDofCount>& jointVelocities() const { return qd_; }
    const std::array<float, kActionSize>& lastActions() const { return last_actions_; }
    const std::array<float, kObsHistorySize>& observationHistory() const { return obs_history_; }
    bool isHistoryInitialized() const { return history_initialized_; }
    const std::array<float, kLegDofCount>& legHeat() const { return leg_limiter_.heat(); }

    float tiltDeg() const { return tilt_deg_; }
    float pitchRad() const { return pitch_rad_; }
    float rollRad() const { return roll_rad_; }

private:
    void updateTiltFromProjectedGravity();

    static constexpr uint8_t kMaxActionDelayTicks = 8U;

    std::array<float, 3> ang_vel_chassis_{0.0f, 0.0f, 0.0f};
    std::array<float, 3> proj_gravity_chassis_{0.0f, 0.0f, -1.0f};
    std::array<float, kDofCount> q_{};
    std::array<float, kDofCount> qd_{};
    std::array<float, kActionSize> last_actions_{};
    std::array<float, kObsHistorySize> obs_history_{};
    bool history_initialized_ = false;

    std::array<std::array<float, kActionSize>, kMaxActionDelayTicks> delay_fifo_{};
    uint8_t delay_write_idx_ = 0U;
    uint8_t delay_configured_ticks_ = 0U;
    bool delay_initialized_ = false;

    float tilt_deg_ = 0.0f;
    float pitch_rad_ = 0.0f;
    float roll_rad_ = 0.0f;

    ThermalPeakTorqueLimiter leg_limiter_;
};

}  // namespace climber_deploy
