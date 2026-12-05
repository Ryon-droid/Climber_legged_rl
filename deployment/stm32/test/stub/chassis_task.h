/* Minimal CHASSIS surface for the host test. Mirrors the field names used by
 * rl_controller_task.c; it is not a buildable firmware header. */
#ifndef RL_TEST_STUB_CHASSIS_TASK_H
#define RL_TEST_STUB_CHASSIS_TASK_H

#include <stdint.h>

#define J0_DIRECTION (-1)
#define J1_DIRECTION (-1)
#define J2_DIRECTION (1)
#define J3_DIRECTION (1)
#define W0_DIRECTION (1)
#define W1_DIRECTION (-1)

typedef struct { float Phi1, Phi4, dPhi1, dPhi4; } Joint_t;
typedef struct { float L0, Phi0; } Rod_t;
typedef struct { Joint_t joint; Rod_t rod; } Leg_t;
typedef struct { float pitch; } Body_t;
typedef struct { Leg_t leg[2]; Body_t body; } Fdb_t;
typedef struct {
    struct { float tor, curr; } set;
    struct { float vel; } fdb;
    uint8_t offline;
} Motor_s;
typedef struct { float angle[3]; float gyro[3]; } Imu_t;
typedef struct {
    const Imu_t *imu;
    Motor_s joint_motor[4];
    Motor_s wheel_motor[2];
    Fdb_t fdb;
} Chassis_s;

#endif
