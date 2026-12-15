#include "climber_controller.hpp"

#include <cmath>

namespace climber_deploy {

ModelId ClimberController::modeToModelId(ChassisMode mode) {
    switch (mode) {
        case ChassisMode::Spin:
            return ModelId::Spin;
        case ChassisMode::Jump:
            return ModelId::Jump;
        case ChassisMode::Upstairs:
            return ModelId::Upstairs;
        case ChassisMode::Stable:
        case ChassisMode::Stop:
        case ChassisMode::LargeRecover:
        default:
            return ModelId::Stable;
    }
}

bool ClimberController::isRlMode(ChassisMode mode) {
    return mode == ChassisMode::Stable ||
           mode == ChassisMode::Spin ||
           mode == ChassisMode::Jump ||
           mode == ChassisMode::Upstairs;
}

bool ClimberController::init(
    IRlPolicyBackend* backend,
    const HardwareCalibration& cal,
    const SafetyConfig& safety,
    IPowerController* power_ctrl,
    IRecoverController* recover_ctrl) {
    backend_ = backend;
    cal_ = cal;
    safety_ = safety;
    power_ctrl_ = power_ctrl;
    recover_ctrl_ = recover_ctrl;

    math_ = MathCore();
    last_mode_ = ChassisMode::Stop;
    inference_tick_ = 0U;
    latest_actions_.fill(0.0f);
    prev_policy_torques_.fill(0.0f);
    latched_faults_ = kFaultNone;

    if (recover_ctrl_ != nullptr) {
        recover_ctrl_->reset();
    }

    if (backend_ == nullptr || !backend_->init()) {
        latched_faults_ |= kFaultBackendInit;
        initialized_ = false;
        return false;
    }

    initialized_ = true;
    return true;
}

bool ClimberController::clearFaults(ChassisMode current_cmd_mode) {
    if (current_cmd_mode != ChassisMode::Stop) {
        return false;
    }
    latched_faults_ = kFaultNone;
    math_.resetHistoryAndActions();
    math_.resetThermalState();
    latest_actions_.fill(0.0f);
    prev_policy_torques_.fill(0.0f);
    inference_tick_ = 0U;
    return true;
}

bool ClimberController::checkSafetyFaults(
    uint32_t now_ms,
    const RawSensorInput& raw,
    ChassisMode mode) {
    if (!initialized_) {
        latched_faults_ |= kFaultBackendInit;
    }

    if (!raw.imu_online) {
        latched_faults_ |= kFaultSensorTimeout;
    } else if (safety_.sensor_timeout_ms > 0U && now_ms >= raw.sensor_timestamp_ms) {
        if ((now_ms - raw.sensor_timestamp_ms) > safety_.sensor_timeout_ms) {
            latched_faults_ |= kFaultSensorTimeout;
        }
    }

    for (const bool online : raw.motor_online) {
        if (!online) {
            latched_faults_ |= kFaultMotorOffline;
            break;
        }
    }

    if (mode != ChassisMode::LargeRecover && math_.tiltDeg() > safety_.max_tilt_deg) {
        latched_faults_ |= kFaultTiltExceeded;
    }

    return latched_faults_ != kFaultNone;
}

ControlOutput ClimberController::step500Hz(
    uint32_t now_ms,
    const RawSensorInput& raw,
    const CommandInput& cmd,
    const PowerTelemetry& power) {
    ControlOutput out{};

    // 1. Update calibrated sensor state
    math_.updateSensors(raw, cal_);
    out.tilt_deg = math_.tiltDeg();

    // 2. Effective operating mode (optional fall-recovery override)
    ChassisMode effective_mode = cmd.mode;
    if (safety_.auto_recover_on_fall &&
        cmd.mode != ChassisMode::Stop &&
        std::fabs(math_.pitchRad()) > safety_.auto_recover_pitch_rad) {
        effective_mode = ChassisMode::LargeRecover;
    }
    out.effective_mode = effective_mode;

    // 3. Mode transition cleanup (reset history/actions so new policy starts cleanly)
    if (effective_mode != last_mode_) {
        math_.resetHistoryAndActions();
        latest_actions_.fill(0.0f);
        inference_tick_ = 0U;
        if (effective_mode == ChassisMode::LargeRecover && recover_ctrl_ != nullptr) {
            recover_ctrl_->reset();
        }
        last_mode_ = effective_mode;
    }

    // 4. Resolve model and check availability
    ModelId requested_model = modeToModelId(effective_mode);
    ModelId active_model = requested_model;
    if (isRlMode(effective_mode) && backend_ != nullptr && !backend_->hasModel(requested_model)) {
        if (backend_->hasModel(ModelId::Stable)) {
            active_model = ModelId::Stable;
            out.model_fallback = true;
        }
    }
    out.active_model = active_model;

    const PolicyParams params = PolicyParamsTable::get(
        out.model_fallback ? ChassisMode::Stable : effective_mode);

    // 5. Safety watchdog checks (latched until Stop + clearFaults)
    const bool faulted = checkSafetyFaults(now_ms, raw, effective_mode);

    // 6. 100Hz RL inference branch (every 5th 500Hz tick while active and healthy)
    if (!faulted && isRlMode(effective_mode)) {
        if ((inference_tick_ % kInferenceDecimation) == 0U) {
            CommandInput scaled_cmd = cmd;
            if (power_ctrl_ != nullptr) {
                power_ctrl_->scaleCommand(power, scaled_cmd.vx, scaled_cmd.yaw_rate);
            }

            std::array<float, kObsSize> obs{};
            math_.buildObservation(scaled_cmd, params, obs);
            math_.updateObservationHistory(obs);

            std::array<float, kActionSize> raw_act{};
            if (backend_ == nullptr ||
                !backend_->run(active_model, obs, math_.observationHistory(), raw_act)) {
                latest_actions_.fill(0.0f);
                latched_faults_ |= kFaultInference;
            } else {
                math_.commitPolicyAction(raw_act);
                latest_actions_ = math_.lastActions();
            }
            out.ran_inference = true;
        }
        inference_tick_++;
    } else {
        latest_actions_.fill(0.0f);
    }

    out.actions = latest_actions_;

    // 7. 500Hz execution layer
    std::array<float, kDofCount> policy_torques{};
    bool zero_output = false;

    if (effective_mode == ChassisMode::Stop || (latched_faults_ != kFaultNone)) {
        policy_torques.fill(0.0f);
        zero_output = true;
    } else if (effective_mode == ChassisMode::LargeRecover) {
        if (recover_ctrl_ != nullptr) {
            RecoverInput r_in{};
            r_in.now_ms = now_ms;
            r_in.pitch_rad = math_.pitchRad();
            r_in.roll_rad = math_.rollRad();
            r_in.gyro_chassis = math_.angVelChassis();
            r_in.q_policy = math_.jointAngles();
            r_in.qd_policy = math_.jointVelocities();
            recover_ctrl_->computeRecoverTorques(r_in, policy_torques);
            for (const uint8_t dof : kObsLegDofIndices) {
                policy_torques[dof] = MathCore::clipf(
                    policy_torques[dof], -params.leg_peak_torque, params.leg_peak_torque);
            }
        } else {
            policy_torques.fill(0.0f);
            zero_output = true;
        }
    } else {
        math_.computePolicyTorques(
            latest_actions_, params, kControlDt, safety_.enable_peak_burst, policy_torques);
    }

    // 8. Slew-rate limiter on active torques (Stop/Fault bypasses so cutoff is instantaneous)
    if (zero_output) {
        prev_policy_torques_.fill(0.0f);
    } else if (safety_.torque_step_limit_nm > 0.0f) {
        for (uint8_t i = 0U; i < kDofCount; ++i) {
            const float delta = MathCore::clipf(
                policy_torques[i] - prev_policy_torques_[i],
                -safety_.torque_step_limit_nm,
                safety_.torque_step_limit_nm);
            policy_torques[i] = prev_policy_torques_[i] + delta;
        }
        prev_policy_torques_ = policy_torques;
    } else {
        prev_policy_torques_ = policy_torques;
    }

    // 9. Power control clip (active only in RL modes; protects wheels without starving legs)
    if (!zero_output && isRlMode(effective_mode) && power_ctrl_ != nullptr) {
        power_ctrl_->limitTorques(power, math_.jointVelocities(), policy_torques);
    }

    // 10. Map to CAN physical channels & populate output status
    out.policy_torques = policy_torques;
    out.can_torques = MathCore::mapPolicyTorquesToCan(policy_torques, cal_);
    out.leg_heat = math_.legHeat();
    out.fault_flags = latched_faults_;
    out.torques_zeroed = zero_output;
    return out;
}

}  // namespace climber_deploy
