#pragma once
#include "ai_platform.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AI_STABLE_IN_NUM 2
#define AI_STABLE_OUT_NUM 1
#define AI_STABLE_IN_1_SIZE_BYTES (25U * sizeof(float))
#define AI_STABLE_IN_2_SIZE_BYTES (125U * sizeof(float))
#define AI_STABLE_OUT_1_SIZE_BYTES (6U * sizeof(float))

ai_error ai_stable_create_and_init(ai_handle* network, const ai_handle act_bufs[], const ai_handle weights);
ai_buffer* ai_stable_inputs_get(ai_handle network, ai_u16* count);
ai_buffer* ai_stable_outputs_get(ai_handle network, ai_u16* count);
ai_i32 ai_stable_run(ai_handle network, ai_buffer* inputs, ai_buffer* outputs);
ai_error ai_stable_get_error(ai_handle network);

#ifdef __cplusplus
}
#endif
