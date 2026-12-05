/* Minimal IMU debug surface for the host test. */
#ifndef RL_TEST_STUB_IMU_TASK_H
#define RL_TEST_STUB_IMU_TASK_H

#include <stdint.h>

typedef struct {
    uint32_t ready;
    uint32_t valid_attitude;
} ImuDebug_s;

extern volatile ImuDebug_s g_imu_debug;

#endif
