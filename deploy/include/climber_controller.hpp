#pragma once

#include <array>
#include <cstdint>

#include "climber_hooks.hpp"
#include "climber_math_core.hpp"
#include "climber_params.hpp"
#include "climber_rl_policy.hpp"

namespace climber_deploy {

enum FaultFlag : uint32_t {
    kFaultNone = 0U,
    kFaultBackendInit = 1U << 0,
    kFaultInference = 1U << 1,
    kFaultTiltExceeded = 1U << 2,
    kFaultSensorTimeout = 1U << 3,
    kFaultMotorOffline = 1U << 4,
};

struct ControlOutput {
    std::array<float, kDofCount> can_torques{};       // Ordered by MotorChannel for CAN TX
    std::array<float, kDofCount> policy_torques{};    // Ordered by DofIndex (policy frame)
    std::array<float, kActionSize> actions{};         // Latest policy output
    std::array<float, kLegDofCount> leg_heat{};       // Thermal burst utilization [0..1]
    ChassisMode effective_mode = ChassisMode::Stop;
    ModelId active_model = ModelId::Stable;
    uint32_t fault_flags = kFaultNone;
    float tilt_deg = 0.0f;
    bool ran_inference = false;
    bool model_fallback = false;
    bool torques_zeroed = true;
};

class ClimberController {
public:
    ClimberController() = default;

    bool init(
        IRlPolicyBackend* backend,
        const HardwareCalibration& cal = HardwareCalibration::identity(),
        const SafetyConfig& safety = SafetyConfig::safeBringup(),
        IPowerController* power_ctrl = nullptr,
        IRecoverController* recover_ctrl = nullptr);

    // Must be called at 500Hz (dt = 0.002s); executes RL inference at 100Hz (every 5 ticks).
    ControlOutput step500Hz(
        uint32_t now_ms,
        const RawSensorInput& raw,
        const CommandInput& cmd,
        const PowerTelemetry& power = PowerTelemetry{});

    // Clears latched safety faults (only permitted when cmd.mode == ChassisMode::Stop).
    bool clearFaults(ChassisMode current_cmd_mode);

    static ModelId modeToModelId(ChassisMode mode);
    static bool isRlMode(ChassisMode mode);

    const MathCore& mathCore() const { return math_; }
    uint32_t latchedFaults() const { return latched_faults_; }
    void setCalibration(const HardwareCalibration& cal) { cal_ = cal; }
    void setSafetyConfig(const SafetyConfig& safety) { safety_ = safety; }

private:
    bool checkSafetyFaults(uint32_t now_ms, const RawSensorInput& raw, ChassisMode mode);

    IRlPolicyBackend* backend_ = nullptr;
    IPowerController* power_ctrl_ = nullptr;
    IRecoverController* recover_ctrl_ = nullptr;

    HardwareCalibration cal_{};
    SafetyConfig safety_{};
    MathCore math_{};

    ChassisMode last_mode_ = ChassisMode::Stop;
    uint32_t inference_tick_ = 0U;
    std::array<float, kActionSize> latest_actions_{};
    std::array<float, kDofCount> prev_policy_torques_{};
    uint32_t latched_faults_ = kFaultNone;
    bool initialized_ = false;
};

}  // namespace climber_deploy
