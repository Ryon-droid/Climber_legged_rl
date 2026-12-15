#pragma once

#include <array>
#include <cstdint>

#include "climber_params.hpp"

#ifndef CLIMBER_CUBEAI_ENABLE_STABLE
#define CLIMBER_CUBEAI_ENABLE_STABLE 1
#endif
#ifndef CLIMBER_CUBEAI_ENABLE_SPIN
#define CLIMBER_CUBEAI_ENABLE_SPIN 0
#endif
#ifndef CLIMBER_CUBEAI_ENABLE_JUMP
#define CLIMBER_CUBEAI_ENABLE_JUMP 0
#endif
#ifndef CLIMBER_CUBEAI_ENABLE_UPSTAIRS
#define CLIMBER_CUBEAI_ENABLE_UPSTAIRS 0
#endif

namespace climber_deploy {

class IRlPolicyBackend {
public:
    virtual ~IRlPolicyBackend() = default;
    virtual bool init() = 0;
    virtual bool hasModel(ModelId model) const = 0;
    virtual bool run(
        ModelId model,
        const std::array<float, kObsSize>& obs,
        const std::array<float, kObsHistorySize>& obs_history,
        std::array<float, kActionSize>& actions) = 0;
    virtual uint32_t lastInferenceUs() const = 0;
};

#ifdef CLIMBER_USE_CUBEAI

// STM32 CubeAI singleton scheduler (zero heap allocation, 4-byte aligned static activations).
// Enable models via compiler flags:
//   -DCLIMBER_CUBEAI_ENABLE_STABLE=1
//   -DCLIMBER_CUBEAI_ENABLE_SPIN=1
//   -DCLIMBER_CUBEAI_ENABLE_JUMP=1
//   -DCLIMBER_CUBEAI_ENABLE_UPSTAIRS=1
// Optional DWT microsecond timer macro:
//   #define CLIMBER_GET_TIME_US() DWTInstance::getTimeline_us()
class CubeAiRlPolicy final : public IRlPolicyBackend {
public:
    static CubeAiRlPolicy& getInstance();

    bool init() override;
    bool hasModel(ModelId model) const override;
    bool run(
        ModelId model,
        const std::array<float, kObsSize>& obs,
        const std::array<float, kObsHistorySize>& obs_history,
        std::array<float, kActionSize>& actions) override;
    uint32_t lastInferenceUs() const override { return last_inference_us_; }

    CubeAiRlPolicy(const CubeAiRlPolicy&) = delete;
    CubeAiRlPolicy& operator=(const CubeAiRlPolicy&) = delete;

private:
    CubeAiRlPolicy() = default;
    bool ready_ = false;
    uint32_t last_inference_us_ = 0U;
};

#endif  // CLIMBER_USE_CUBEAI

}  // namespace climber_deploy
