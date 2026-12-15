#include "climber_rl_policy.hpp"

#ifdef CLIMBER_USE_CUBEAI

#include <cstring>

extern "C" {
#if CLIMBER_CUBEAI_ENABLE_STABLE
#include "stable.h"
#include "stable_data.h"
#endif
#if CLIMBER_CUBEAI_ENABLE_SPIN
#include "spin.h"
#include "spin_data.h"
#endif
#if CLIMBER_CUBEAI_ENABLE_JUMP
#include "jump.h"
#include "jump_data.h"
#endif
#if CLIMBER_CUBEAI_ENABLE_UPSTAIRS
#include "upstairs.h"
#include "upstairs_data.h"
#endif
}

namespace climber_deploy {
namespace {

struct NetworkContext {
    ai_handle network = AI_HANDLE_NULL;
    ai_buffer* inputs = nullptr;
    ai_buffer* outputs = nullptr;
    bool ready = false;
};

static inline uint32_t readTimeUs() {
#ifdef CLIMBER_GET_TIME_US
    return static_cast<uint32_t>(CLIMBER_GET_TIME_US());
#else
    return 0U;
#endif
}

#define CLIMBER_DEFINE_CUBEAI_MODEL(LOWER, UPPER)                                                    \
    static_assert(AI_##UPPER##_IN_NUM == 2, "Expected 2 inputs (obs, obs_history)");                 \
    static_assert(AI_##UPPER##_OUT_NUM == 1, "Expected 1 output (actions)");                         \
    static_assert(                                                                                   \
        AI_##UPPER##_IN_1_SIZE_BYTES == kObsSize * sizeof(float),                                    \
        "Input[0] byte size mismatch with kObsSize");                                                \
    static_assert(                                                                                   \
        AI_##UPPER##_IN_2_SIZE_BYTES == kObsHistorySize * sizeof(float),                             \
        "Input[1] byte size mismatch with kObsHistorySize");                                         \
    static_assert(                                                                                   \
        AI_##UPPER##_OUT_1_SIZE_BYTES == kActionSize * sizeof(float),                                \
        "Output[0] byte size mismatch with kActionSize");                                            \
    NetworkContext LOWER##_ctx{};                                                                    \
    AI_ALIGNED(4) ai_u8 LOWER##_activations[AI_##UPPER##_DATA_ACTIVATION_1_SIZE]{};                  \
    bool init_##LOWER() {                                                                            \
        if (LOWER##_ctx.ready) {                                                                     \
            return true;                                                                             \
        }                                                                                            \
        const ai_handle act_bufs[] = {AI_HANDLE_PTR(LOWER##_activations)};                           \
        const ai_error err = ai_##LOWER##_create_and_init(&LOWER##_ctx.network, act_bufs, nullptr);  \
        if (err.type != AI_ERROR_NONE) {                                                             \
            LOWER##_ctx.ready = false;                                                               \
            return false;                                                                            \
        }                                                                                            \
        ai_u16 in_cnt = 0U;                                                                          \
        ai_u16 out_cnt = 0U;                                                                         \
        LOWER##_ctx.inputs = ai_##LOWER##_inputs_get(LOWER##_ctx.network, &in_cnt);                  \
        LOWER##_ctx.outputs = ai_##LOWER##_outputs_get(LOWER##_ctx.network, &out_cnt);               \
        LOWER##_ctx.ready = (LOWER##_ctx.inputs != nullptr) &&                                       \
                            (LOWER##_ctx.outputs != nullptr) &&                                      \
                            (in_cnt == AI_##UPPER##_IN_NUM) &&                                       \
                            (out_cnt == AI_##UPPER##_OUT_NUM);                                      \
        return LOWER##_ctx.ready;                                                                    \
    }                                                                                                \
    bool run_##LOWER(                                                                                \
        const std::array<float, kObsSize>& obs,                                                      \
        const std::array<float, kObsHistorySize>& obs_history,                                       \
        std::array<float, kActionSize>& actions) {                                                   \
        if (!LOWER##_ctx.ready) {                                                                    \
            actions.fill(0.0f);                                                                      \
            return false;                                                                            \
        }                                                                                            \
        auto* in_obs = AI_BUFFER_DATA(&LOWER##_ctx.inputs[0], ai_float);                             \
        auto* in_hist = AI_BUFFER_DATA(&LOWER##_ctx.inputs[1], ai_float);                            \
        auto* out_act = AI_BUFFER_DATA(&LOWER##_ctx.outputs[0], ai_float);                           \
        if (in_obs == nullptr || in_hist == nullptr || out_act == nullptr) {                         \
            actions.fill(0.0f);                                                                      \
            return false;                                                                            \
        }                                                                                            \
        std::memcpy(in_obs, obs.data(), AI_##UPPER##_IN_1_SIZE_BYTES);                               \
        std::memcpy(in_hist, obs_history.data(), AI_##UPPER##_IN_2_SIZE_BYTES);                      \
        const ai_i32 nbatch = ai_##LOWER##_run(                                                      \
            LOWER##_ctx.network, LOWER##_ctx.inputs, LOWER##_ctx.outputs);                           \
        if (nbatch != 1) {                                                                           \
            (void)ai_##LOWER##_get_error(LOWER##_ctx.network);                                       \
            actions.fill(0.0f);                                                                      \
            return false;                                                                            \
        }                                                                                            \
        std::memcpy(actions.data(), out_act, AI_##UPPER##_OUT_1_SIZE_BYTES);                         \
        return true;                                                                                 \
    }

#if CLIMBER_CUBEAI_ENABLE_STABLE
CLIMBER_DEFINE_CUBEAI_MODEL(stable, STABLE)
#endif
#if CLIMBER_CUBEAI_ENABLE_SPIN
CLIMBER_DEFINE_CUBEAI_MODEL(spin, SPIN)
#endif
#if CLIMBER_CUBEAI_ENABLE_JUMP
CLIMBER_DEFINE_CUBEAI_MODEL(jump, JUMP)
#endif
#if CLIMBER_CUBEAI_ENABLE_UPSTAIRS
CLIMBER_DEFINE_CUBEAI_MODEL(upstairs, UPSTAIRS)
#endif

#undef CLIMBER_DEFINE_CUBEAI_MODEL

}  // namespace

CubeAiRlPolicy& CubeAiRlPolicy::getInstance() {
    static CubeAiRlPolicy instance;
    return instance;
}

bool CubeAiRlPolicy::init() {
    if (ready_) {
        return true;
    }

#if defined(__HAL_RCC_CRC_CLK_ENABLE)
    __HAL_RCC_CRC_CLK_ENABLE();
#endif

    bool ok = true;
#if CLIMBER_CUBEAI_ENABLE_STABLE
    ok = init_stable() && ok;
#endif
#if CLIMBER_CUBEAI_ENABLE_SPIN
    ok = init_spin() && ok;
#endif
#if CLIMBER_CUBEAI_ENABLE_JUMP
    ok = init_jump() && ok;
#endif
#if CLIMBER_CUBEAI_ENABLE_UPSTAIRS
    ok = init_upstairs() && ok;
#endif
    ready_ = ok;
    return ready_;
}

bool CubeAiRlPolicy::hasModel(ModelId model) const {
    switch (model) {
        case ModelId::Stable:
#if CLIMBER_CUBEAI_ENABLE_STABLE
            return stable_ctx.ready;
#else
            return false;
#endif
        case ModelId::Spin:
#if CLIMBER_CUBEAI_ENABLE_SPIN
            return spin_ctx.ready;
#else
            return false;
#endif
        case ModelId::Jump:
#if CLIMBER_CUBEAI_ENABLE_JUMP
            return jump_ctx.ready;
#else
            return false;
#endif
        case ModelId::Upstairs:
#if CLIMBER_CUBEAI_ENABLE_UPSTAIRS
            return upstairs_ctx.ready;
#else
            return false;
#endif
        default:
            return false;
    }
}

bool CubeAiRlPolicy::run(
    ModelId model,
    const std::array<float, kObsSize>& obs,
    const std::array<float, kObsHistorySize>& obs_history,
    std::array<float, kActionSize>& actions) {
    if (!ready_ && !init()) {
        actions.fill(0.0f);
        return false;
    }

    const uint32_t t0 = readTimeUs();
    bool ok = false;
    switch (model) {
#if CLIMBER_CUBEAI_ENABLE_STABLE
        case ModelId::Stable:
            ok = run_stable(obs, obs_history, actions);
            break;
#endif
#if CLIMBER_CUBEAI_ENABLE_SPIN
        case ModelId::Spin:
            ok = run_spin(obs, obs_history, actions);
            break;
#endif
#if CLIMBER_CUBEAI_ENABLE_JUMP
        case ModelId::Jump:
            ok = run_jump(obs, obs_history, actions);
            break;
#endif
#if CLIMBER_CUBEAI_ENABLE_UPSTAIRS
        case ModelId::Upstairs:
            ok = run_upstairs(obs, obs_history, actions);
            break;
#endif
        default:
            actions.fill(0.0f);
            ok = false;
            break;
    }
    const uint32_t t1 = readTimeUs();
    last_inference_us_ = (t1 >= t0) ? (t1 - t0) : 0U;
    return ok;
}

}  // namespace climber_deploy

#endif  // CLIMBER_USE_CUBEAI
