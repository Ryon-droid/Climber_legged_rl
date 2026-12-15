#include "climber_math_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace climber_deploy {

float MathCore::wrapToPi(float angle) {
    angle = std::fmod(angle, 2.0f * kPi);
    if (angle > kPi) {
        angle -= 2.0f * kPi;
    } else if (angle < -kPi) {
        angle += 2.0f * kPi;
    }
    return angle;
}

float MathCore::clipf(float value, float lower, float upper) {
    if (value < lower) {
        return lower;
    }
    if (value > upper) {
        return upper;
    }
    return value;
}

std::array<float, 3> MathCore::rotateVec3(
    const std::array<float, 9>& r,
    const std::array<float, 3>& v) {
    return {
        r[0] * v[0] + r[1] * v[1] + r[2] * v[2],
        r[3] * v[0] + r[4] * v[1] + r[5] * v[2],
        r[6] * v[0] + r[7] * v[1] + r[8] * v[2],
    };
}

std::array<float, 3> MathCore::computeProjectedGravity(
    const std::array<float, 4>& quat_wxyz) {
    float qw = quat_wxyz[0];
    float qx = quat_wxyz[1];
    float qy = quat_wxyz[2];
    float qz = quat_wxyz[3];
    const float norm = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
    if (norm > 1.0e-6f) {
        const float inv = 1.0f / norm;
        qw *= inv;
        qx *= inv;
        qy *= inv;
        qz *= inv;
    } else {
        return {0.0f, 0.0f, -1.0f};
    }

    // Third row of R(qw, qx, qy, qz) multiplied by -1 (i.e., R^T * [0, 0, -1])
    return {
        2.0f * (qw * qy - qx * qz),
        -2.0f * (qw * qx + qy * qz),
        -(qw * qw - qx * qx - qy * qy + qz * qz),
    };
}

// ==================== ThermalPeakTorqueLimiter ====================

void ThermalPeakTorqueLimiter::configure(
    float rated_torque,
    float peak_torque,
    float peak_window_s,
    float cool_time_s,
    float speed_limit,
    float derate_margin) {
    rated_torque_ = rated_torque;
    peak_torque_ = peak_torque;
    peak_window_s_ = peak_window_s;
    cool_time_s_ = cool_time_s;
    speed_limit_ = speed_limit;
    derate_margin_ = derate_margin;
}

void ThermalPeakTorqueLimiter::reset() {
    heat_.fill(0.0f);
}

float ThermalPeakTorqueLimiter::availableLimit(uint8_t idx, bool enable_peak_burst) const {
    if (!enable_peak_burst || idx >= kLegDofCount) {
        return rated_torque_;
    }
    const float margin = std::max(derate_margin_, 1.0e-6f);
    const float frac = MathCore::clipf((1.0f - heat_[idx]) / margin, 0.0f, 1.0f);
    return rated_torque_ + (peak_torque_ - rated_torque_) * frac;
}

void ThermalPeakTorqueLimiter::apply(
    const std::array<float, kLegDofCount>& torques,
    const std::array<float, kLegDofCount>& velocities,
    float dt,
    bool enable_peak_burst,
    std::array<float, kLegDofCount>& out_torques) {
    const float span = std::max(peak_torque_ - rated_torque_, 1.0e-6f);
    const float safe_window = std::max(peak_window_s_, 1.0e-6f);
    const float safe_cool = std::max(cool_time_s_, 1.0e-6f);
    const float safe_rated = std::max(rated_torque_, 1.0e-6f);

    for (uint8_t i = 0U; i < kLegDofCount; ++i) {
        const float lim = availableLimit(i, enable_peak_burst);
        float tau = MathCore::clipf(torques[i], -lim, lim);
        const float vel = velocities[i];
        if (std::fabs(vel) > speed_limit_ && (tau * vel) > 0.0f) {
            tau = 0.0f;
        }
        out_torques[i] = tau;

        const float abs_tau = std::fabs(tau);
        const float excess = std::max(0.0f, abs_tau - rated_torque_) / span;
        const float heat_inc = (excess * excess) * (dt / safe_window);
        const float ratio = abs_tau / safe_rated;
        const float cool = std::max(0.0f, 1.0f - ratio * ratio) * (dt / safe_cool);
        heat_[i] = MathCore::clipf(heat_[i] + heat_inc - cool, 0.0f, 1.0f);
    }
}

// ==================== MathCore ====================

void MathCore::updateSensors(const RawSensorInput& raw, const HardwareCalibration& cal) {
    ang_vel_chassis_ = rotateVec3(cal.r_chassis_from_imu, raw.gyro_imu);
    const std::array<float, 3> proj_g_imu = computeProjectedGravity(raw.quat_imu_wxyz);
    proj_gravity_chassis_ = rotateVec3(cal.r_chassis_from_imu, proj_g_imu);

    for (uint8_t i = 0U; i < kDofCount; ++i) {
        const float q_cal = (raw.raw_q_policy_order[i] + cal.motor_zero_offset_rad[i]) * cal.motor_sign[i];
        q_[i] = wrapToPi(q_cal);
        qd_[i] = raw.raw_qd_policy_order[i] * cal.motor_sign[i];
    }

    updateTiltFromProjectedGravity();
}

void MathCore::updateSensorsDirect(
    const std::array<float, 3>& ang_vel_chassis,
    const std::array<float, 3>& proj_gravity_chassis,
    const std::array<float, kDofCount>& q_policy,
    const std::array<float, kDofCount>& qd_policy) {
    ang_vel_chassis_ = ang_vel_chassis;
    proj_gravity_chassis_ = proj_gravity_chassis;
    q_ = q_policy;
    qd_ = qd_policy;
    updateTiltFromProjectedGravity();
}

void MathCore::updateTiltFromProjectedGravity() {
    const float pz = clipf(-proj_gravity_chassis_[2], -1.0f, 1.0f);
    tilt_deg_ = std::acos(pz) * kRadToDeg;
    // In chassis frame (+X forward, +Y left, +Z up), gravity = (gx, gy, gz)
    // Nose-down (+pitch around +Y) puts gravity along +X -> atan2(gx, -gz)
    // Left-down (+roll around +X? right-hand rule around +X tilts left up -> gravity -Y)
    pitch_rad_ = std::atan2(proj_gravity_chassis_[0], -proj_gravity_chassis_[2]);
    roll_rad_ = std::atan2(-proj_gravity_chassis_[1], -proj_gravity_chassis_[2]);
}

void MathCore::buildObservation(
    const CommandInput& cmd,
    const PolicyParams& params,
    std::array<float, kObsSize>& obs) const {
    const float vx = clipf(cmd.vx, params.cmd_vx_range[0], params.cmd_vx_range[1]);
    const float yaw = clipf(cmd.yaw_rate, params.cmd_yaw_range[0], params.cmd_yaw_range[1]);
    const float height = clipf(cmd.height, params.cmd_height_range[0], params.cmd_height_range[1]);

    size_t idx = 0U;
    for (size_t i = 0U; i < 3U; ++i) {
        obs[idx++] = clipf(ang_vel_chassis_[i] * kObsScaleAngVel, -kClipObs, kClipObs);
    }
    for (size_t i = 0U; i < 3U; ++i) {
        obs[idx++] = clipf(proj_gravity_chassis_[i], -kClipObs, kClipObs);
    }

    obs[idx++] = clipf(vx * params.cmd_scale[0], -kClipObs, kClipObs);
    obs[idx++] = clipf(yaw * params.cmd_scale[1], -kClipObs, kClipObs);
    obs[idx++] = clipf(height * params.cmd_scale[2], -kClipObs, kClipObs);

    for (uint8_t leg_i = 0U; leg_i < kLegDofCount; ++leg_i) {
        const uint8_t dof = kObsLegDofIndices[leg_i];
        const float diff = (q_[dof] - params.obs_nominal_leg_pos[leg_i]) * kObsScaleDofPos;
        obs[idx++] = clipf(diff, -kClipObs, kClipObs);
    }

    for (size_t i = 0U; i < kDofCount; ++i) {
        obs[idx++] = clipf(qd_[i] * kObsScaleDofVel, -kClipObs, kClipObs);
    }

    for (size_t i = 0U; i < kActionSize; ++i) {
        obs[idx++] = clipf(last_actions_[i], -kClipObs, kClipObs);
    }
}

void MathCore::updateObservationHistory(const std::array<float, kObsSize>& current_obs) {
    if (!history_initialized_) {
        for (uint8_t f = 0U; f < kObsHistoryFrames; ++f) {
            std::memcpy(&obs_history_[static_cast<size_t>(f) * kObsSize],
                        current_obs.data(),
                        kObsSize * sizeof(float));
        }
        history_initialized_ = true;
        return;
    }

    std::memmove(obs_history_.data(),
                 obs_history_.data() + kObsSize,
                 (kObsHistorySize - kObsSize) * sizeof(float));
    std::memcpy(obs_history_.data() + (kObsHistorySize - kObsSize),
                current_obs.data(),
                kObsSize * sizeof(float));
}

void MathCore::commitPolicyAction(const std::array<float, kActionSize>& raw_actions) {
    for (size_t i = 0U; i < kActionSize; ++i) {
        last_actions_[i] = clipf(raw_actions[i], -kClipActions, kClipActions);
    }
}

void MathCore::computePolicyTorques(
    const std::array<float, kActionSize>& actions,
    const PolicyParams& params,
    float dt,
    bool enable_peak_burst,
    std::array<float, kDofCount>& policy_torques) {
    std::array<float, kActionSize> clipped_act{};
    for (size_t i = 0U; i < kActionSize; ++i) {
        clipped_act[i] = clipf(actions[i], -kClipActions, kClipActions);
    }

    std::array<float, kActionSize> exec_act = clipped_act;
    const uint8_t delay_ticks = std::min<uint8_t>(params.action_delay_500hz_ticks,
                                                    kMaxActionDelayTicks - 1U);
    if (delay_ticks == 0U) {
        delay_initialized_ = false;
        delay_configured_ticks_ = 0U;
    } else {
        const uint8_t ring_len = static_cast<uint8_t>(delay_ticks + 1U);
        if (!delay_initialized_ || delay_configured_ticks_ != delay_ticks) {
            for (auto& slot : delay_fifo_) {
                slot.fill(0.0f);
            }
            delay_write_idx_ = 0U;
            delay_configured_ticks_ = delay_ticks;
            delay_initialized_ = true;
        }
        delay_fifo_[delay_write_idx_] = clipped_act;
        const uint8_t read_idx = static_cast<uint8_t>((delay_write_idx_ + 1U) % ring_len);
        exec_act = delay_fifo_[read_idx];
        delay_write_idx_ = read_idx;
    }

    leg_limiter_.configure(
        params.leg_rated_torque,
        params.leg_peak_torque,
        params.leg_peak_window_s,
        params.leg_cool_time_s,
        params.leg_speed_limit);

    std::array<float, kLegDofCount> raw_leg_tau{};
    std::array<float, kLegDofCount> leg_vel{};
    for (uint8_t leg_i = 0U; leg_i < kLegDofCount; ++leg_i) {
        const uint8_t dof = kObsLegDofIndices[leg_i];
        const float pos_ref = exec_act[dof] * params.pos_action_scale;
        raw_leg_tau[leg_i] =
            params.leg_kp * (pos_ref + params.nominal_dof_pos[dof] - q_[dof]) -
            params.leg_kd * qd_[dof];
        leg_vel[leg_i] = qd_[dof];
    }

    std::array<float, kLegDofCount> limited_leg_tau{};
    leg_limiter_.apply(raw_leg_tau, leg_vel, dt, enable_peak_burst, limited_leg_tau);

    for (uint8_t leg_i = 0U; leg_i < kLegDofCount; ++leg_i) {
        policy_torques[kObsLegDofIndices[leg_i]] = limited_leg_tau[leg_i];
    }

    constexpr std::array<uint8_t, 2> kWheelIndices = {
        DofIndex::kLeftWheel,
        DofIndex::kRightWheel,
    };
    for (const uint8_t dof : kWheelIndices) {
        const float vel_ref = exec_act[dof] * params.vel_action_scale;
        float tw = params.wheel_kv * (vel_ref - qd_[dof]);
        tw = clipf(tw, -params.wheel_torque_limit, params.wheel_torque_limit);
        if (std::fabs(qd_[dof]) > params.wheel_speed_limit && (tw * qd_[dof]) > 0.0f) {
            tw = 0.0f;
        }
        policy_torques[dof] = tw;
    }
}

std::array<float, kDofCount> MathCore::mapPolicyTorquesToCan(
    const std::array<float, kDofCount>& policy_torques,
    const HardwareCalibration& cal) {
    std::array<float, kDofCount> can_torques{};
    for (uint8_t dof = 0U; dof < kDofCount; ++dof) {
        const uint8_t ch = cal.dof_to_channel[dof];
        if (ch < kDofCount) {
            can_torques[ch] = policy_torques[dof] * cal.motor_sign[dof];
        }
    }
    return can_torques;
}

void MathCore::resetHistoryAndActions() {
    obs_history_.fill(0.0f);
    last_actions_.fill(0.0f);
    history_initialized_ = false;
    resetActionDelay();
}

void MathCore::resetActionDelay() {
    for (auto& slot : delay_fifo_) {
        slot.fill(0.0f);
    }
    delay_write_idx_ = 0U;
    delay_initialized_ = false;
}

void MathCore::resetThermalState() {
    leg_limiter_.reset();
}

}  // namespace climber_deploy
