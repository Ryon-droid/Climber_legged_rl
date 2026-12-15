#pragma once
#include "ai_platform.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AI_UPSTAIRS_IN_NUM 2
#define AI_UPSTAIRS_OUT_NUM 1
#define AI_UPSTAIRS_IN_1_SIZE_BYTES (25U * sizeof(float))
#define AI_UPSTAIRS_IN_2_SIZE_BYTES (125U * sizeof(float))
#define AI_UPSTAIRS_OUT_1_SIZE_BYTES (6U * sizeof(float))

ai_error ai_upstairs_create_and_init(ai_handle* network, const ai_handle act_bufs[], const ai_handle weights);
ai_buffer* ai_upstairs_inputs_get(ai_handle network, ai_u16* count);
ai_buffer* ai_upstairs_outputs_get(ai_handle network, ai_u16* count);
ai_i32 ai_upstairs_run(ai_handle network, ai_buffer* inputs, ai_buffer* outputs);
ai_error ai_upstairs_get_error(ai_handle network);

#ifdef __cplusplus
}
#endif
