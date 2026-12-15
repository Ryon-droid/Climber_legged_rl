#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void* ai_handle;
typedef uint8_t ai_u8;
typedef uint16_t ai_u16;
typedef int32_t ai_i32;
typedef float ai_float;

#define AI_HANDLE_NULL ((ai_handle)0)
#define AI_HANDLE_PTR(ptr) ((ai_handle)(ptr))
#define AI_ALIGNED(x) alignas(x)

typedef enum {
    AI_ERROR_NONE = 0,
    AI_ERROR_INIT_FAILED = 1,
} ai_error_type;

typedef struct {
    ai_error_type type;
    int code;
} ai_error;

typedef struct {
    void* data;
    uint32_t size;
} ai_buffer;

#define AI_BUFFER_DATA(buf_ptr, type) ((type*)((buf_ptr)->data))

#ifdef __cplusplus
}
#endif
