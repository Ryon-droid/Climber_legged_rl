#pragma once

#include <array>
#include <cstdint>

#include "climber_params.hpp"

namespace climber_deploy {

// ==================== Power Control Hook ====================
struct PowerTelemetry {
    float referee_power_limit_w = 80.0f;
    float chassis_power_w = 0.0f;
    float buffer_energy_j = 60.0f;
    float supercap_voltage_v = 24.0f;
    float supercap_energy_pct = 100.0f;
    bool telemetry_valid = false;
};

class IPowerController {
public:
    virtual ~IPowerController() = default;

    // Optionally reduces linear/yaw command when energy reserve is low.
    virtual void scaleCommand(
        const PowerTelemetry& power,
        float& cmd_vx,
        float& cmd_yaw) const = 0;

    // Clamps wheel torques (DofIndex::kLeftWheel, DofIndex::kRightWheel) based on
    // available power without disturbing leg balance torques.
    virtual void limitTorques(
        const PowerTelemetry& power,
        const std::array<float, kDofCount>& qd_policy,
        std::array<float, kDofCount>& policy_torques) = 0;
};

struct WheelPowerLimiterConfig {
    float nominal_wheel_torque_limit_nm = 4.9f;
    float min_wheel_torque_limit_nm = 1.5f;
    float buffer_warn_j = 25.0f;
    float buffer_crit_j = 10.0f;
    float cap_warn_v = 14.0f;
    float cap_crit_v = 11.5f;
    float min_cmd_scale = 0.35f;
};

// Safe default power limiter following XYEGA's RL principle:
// reserve leg torques for balance and linearly clip wheel torque / command when buffer or supercap drops.
// Replace or subclass IPowerController to integrate full HKUST RLS power modeling.
class DefaultWheelPowerLimiter final : public IPowerController {
public:
    explicit DefaultWheelPowerLimiter(WheelPowerLimiterConfig cfg = WheelPowerLimiterConfig{})
        : cfg_(cfg) {}

    float computeAvailabilityRatio(const PowerTelemetry& power) const;

    void scaleCommand(
        const PowerTelemetry& power,
        float& cmd_vx,
        float& cmd_yaw) const override;

    void limitTorques(
        const PowerTelemetry& power,
        const std::array<float, kDofCount>& qd_policy,
        std::array<float, kDofCount>& policy_torques) override;

private:
    WheelPowerLimiterConfig cfg_;
};

// ==================== Fall Recovery Hook (LargeRecover FSM) ====================
enum class RecoverState : uint8_t {
    FinalStand = 0,
    PositiveSwing = 1,
    PositiveSecondSwing = 2,
    NegativeSwing = 3,
    NegativeSecondSwing = 4,
};

struct RecoverInput {
    uint32_t now_ms = 0U;
    float pitch_rad = 0.0f;
    float roll_rad = 0.0f;
    std::array<float, 3> gyro_chassis{0.0f, 0.0f, 0.0f};
    std::array<float, kDofCount> q_policy{};
    std::array<float, kDofCount> qd_policy{};
};

class IRecoverController {
public:
    virtual ~IRecoverController() = default;
    virtual void reset() = 0;
    virtual RecoverState state() const = 0;
    virtual bool isRecovered() const = 0;
    virtual void computeRecoverTorques(
        const RecoverInput& in,
        std::array<float, kDofCount>& policy_torques) = 0;
};

struct RecoverFsmConfig {
    float big_pitch_threshold_rad = 1.20f;
    float recovered_pitch_threshold_rad = 0.50f;
    float roll_touch_deadband_rad = 0.10f;
    float gyro_stable_rad_s = 0.80f;
    uint32_t swing_settle_ms = 600U;
    uint32_t max_phase_timeout_ms = 2500U;
};

// Five-state fall recovery FSM matching XYEGA's state machine skeleton.
// Torque output defaults to zero until bench-calibrated recovery targets are plugged in.
class DefaultRecoverFsm final : public IRecoverController {
public:
    explicit DefaultRecoverFsm(RecoverFsmConfig cfg = RecoverFsmConfig{}) : cfg_(cfg) {}

    void reset() override;
    RecoverState state() const override { return state_; }
    bool isRecovered() const override { return recovered_; }
    void computeRecoverTorques(
        const RecoverInput& in,
        std::array<float, kDofCount>& policy_torques) override;

private:
    void transitionTo(RecoverState next, uint32_t now_ms);

    RecoverFsmConfig cfg_;
    RecoverState state_ = RecoverState::FinalStand;
    uint32_t state_enter_ms_ = 0U;
    bool enter_time_valid_ = false;
    bool recovered_ = false;
};

}  // namespace climber_deploy
