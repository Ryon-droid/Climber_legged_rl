#include "climber_hooks.hpp"

#include <algorithm>
#include <cmath>

#include "climber_math_core.hpp"

namespace climber_deploy {

// ==================== DefaultWheelPowerLimiter ====================

float DefaultWheelPowerLimiter::computeAvailabilityRatio(const PowerTelemetry& power) const {
    if (!power.telemetry_valid) {
        return 1.0f;
    }

    float buf_ratio = 1.0f;
    if (cfg_.buffer_warn_j > cfg_.buffer_crit_j) {
        buf_ratio = MathCore::clipf(
            (power.buffer_energy_j - cfg_.buffer_crit_j) /
                (cfg_.buffer_warn_j - cfg_.buffer_crit_j),
            0.0f,
            1.0f);
    }

    float cap_ratio = 1.0f;
    if (cfg_.cap_warn_v > cfg_.cap_crit_v) {
        cap_ratio = MathCore::clipf(
            (power.supercap_voltage_v - cfg_.cap_crit_v) /
                (cfg_.cap_warn_v - cfg_.cap_crit_v),
            0.0f,
            1.0f);
    }

    return std::min(buf_ratio, cap_ratio);
}

void DefaultWheelPowerLimiter::scaleCommand(
    const PowerTelemetry& power,
    float& cmd_vx,
    float& cmd_yaw) const {
    (void)cmd_yaw;
    if (!power.telemetry_valid) {
        return;
    }
    const float ratio = computeAvailabilityRatio(power);
    const float scale = cfg_.min_cmd_scale + (1.0f - cfg_.min_cmd_scale) * ratio;
    cmd_vx *= scale;
}

void DefaultWheelPowerLimiter::limitTorques(
    const PowerTelemetry& power,
    const std::array<float, kDofCount>& qd_policy,
    std::array<float, kDofCount>& policy_torques) {
    (void)qd_policy;
    if (!power.telemetry_valid) {
        return;
    }
    const float ratio = computeAvailabilityRatio(power);
    const float wheel_lim = cfg_.min_wheel_torque_limit_nm +
                            (cfg_.nominal_wheel_torque_limit_nm - cfg_.min_wheel_torque_limit_nm) * ratio;

    policy_torques[DofIndex::kLeftWheel] =
        MathCore::clipf(policy_torques[DofIndex::kLeftWheel], -wheel_lim, wheel_lim);
    policy_torques[DofIndex::kRightWheel] =
        MathCore::clipf(policy_torques[DofIndex::kRightWheel], -wheel_lim, wheel_lim);
}

// ==================== DefaultRecoverFsm ====================

void DefaultRecoverFsm::reset() {
    state_ = RecoverState::FinalStand;
    state_enter_ms_ = 0U;
    enter_time_valid_ = false;
    recovered_ = false;
}

void DefaultRecoverFsm::transitionTo(RecoverState next, uint32_t now_ms) {
    state_ = next;
    state_enter_ms_ = now_ms;
    enter_time_valid_ = true;
}

void DefaultRecoverFsm::computeRecoverTorques(
    const RecoverInput& in,
    std::array<float, kDofCount>& policy_torques) {
    if (!enter_time_valid_) {
        state_enter_ms_ = in.now_ms;
        enter_time_valid_ = true;
    }

    const uint32_t elapsed_ms = in.now_ms - state_enter_ms_;
    const float gyro_norm = std::sqrt(
        in.gyro_chassis[0] * in.gyro_chassis[0] +
        in.gyro_chassis[1] * in.gyro_chassis[1] +
        in.gyro_chassis[2] * in.gyro_chassis[2]);
    const bool settled = (elapsed_ms >= cfg_.swing_settle_ms) && (gyro_norm <= cfg_.gyro_stable_rad_s);
    const bool timed_out = (elapsed_ms >= cfg_.max_phase_timeout_ms);

    switch (state_) {
        case RecoverState::FinalStand:
            if (in.pitch_rad > cfg_.big_pitch_threshold_rad) {
                recovered_ = false;
                transitionTo(RecoverState::PositiveSwing, in.now_ms);
            } else if (in.pitch_rad < -cfg_.big_pitch_threshold_rad) {
                recovered_ = false;
                transitionTo(RecoverState::NegativeSwing, in.now_ms);
            } else if (std::fabs(in.pitch_rad) < cfg_.recovered_pitch_threshold_rad) {
                recovered_ = true;
            }
            break;

        case RecoverState::PositiveSwing:
            if (in.pitch_rad < -cfg_.big_pitch_threshold_rad) {
                transitionTo(RecoverState::NegativeSwing, in.now_ms);
            } else if (settled || timed_out) {
                transitionTo(RecoverState::PositiveSecondSwing, in.now_ms);
            }
            break;

        case RecoverState::PositiveSecondSwing:
            if (in.pitch_rad < -cfg_.big_pitch_threshold_rad) {
                transitionTo(RecoverState::NegativeSwing, in.now_ms);
            } else if (std::fabs(in.pitch_rad) < cfg_.recovered_pitch_threshold_rad || timed_out) {
                recovered_ = std::fabs(in.pitch_rad) < cfg_.recovered_pitch_threshold_rad;
                transitionTo(RecoverState::FinalStand, in.now_ms);
            }
            break;

        case RecoverState::NegativeSwing:
            if (in.pitch_rad > cfg_.big_pitch_threshold_rad) {
                transitionTo(RecoverState::PositiveSwing, in.now_ms);
            } else if (settled || timed_out) {
                transitionTo(RecoverState::NegativeSecondSwing, in.now_ms);
            }
            break;

        case RecoverState::NegativeSecondSwing:
            if (in.pitch_rad > cfg_.big_pitch_threshold_rad) {
                transitionTo(RecoverState::PositiveSwing, in.now_ms);
            } else if (std::fabs(in.pitch_rad) < cfg_.recovered_pitch_threshold_rad || timed_out) {
                recovered_ = std::fabs(in.pitch_rad) < cfg_.recovered_pitch_threshold_rad;
                transitionTo(RecoverState::FinalStand, in.now_ms);
            }
            break;
    }

    // TODO: Plug in bench-calibrated 8009P swing/stand torque targets here.
    // Side selection reference (matching XYEGA):
    //   if (in.roll_rad > cfg_.roll_touch_deadband_rad) -> prioritize left leg;
    //   else if (in.roll_rad < -cfg_.roll_touch_deadband_rad) -> prioritize right leg;
    // Output remains safely zeroed until calibrated.
    policy_torques.fill(0.0f);
}

}  // namespace climber_deploy
