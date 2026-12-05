/*
 * Hardware port configuration for the dual-policy controller on CHASSIS.
 *
 * Every value here is a candidate taken from the CHASSIS firmware tree
 * (seren-lomo/CHASSIS, single commit "高低腿长趴下"). Values marked
 * [UNVERIFIED] are not measured yet; see README.md for the calibration
 * procedure that turns them into real numbers.
 *
 * Sign conventions used by this layer:
 *   Phi_*      : leg joint angles produced by CHASSIS UpdateLegStatus()
 *                (theta_transform already applied direction and offset).
 *   q_model    : policy joint angle, q_model = sign * Phi + offset.
 *   tau_model  : policy joint torque.
 *   tau_motor  : DM8009 / M3508 rotor-side torque.
 *
 * tau_motor = joint_direction * sign * tau_model
 * dq_model  = sign * dq_Phi
 */
#ifndef RL_PORT_CONFIG_H
#define RL_PORT_CONFIG_H

#include <stdint.h>

/* ------------------------------ policy timing ----------------------------- */
#define RL_CONTROL_HZ 100u
#define RL_CONTROL_DECIMATION 10u          /* 1 kHz low level / 100 Hz policy */
#define RL_CONTROL_PERIOD_S 0.01f
#define RL_LOW_LEVEL_PERIOD_S 0.001f

/* ------------------------------ model order ------------------------------- */
/* 0 left_link1, 1 left_link_rear_1, 2 right_link1, 3 right_rear_link1. */
#define RL_LEG_DIM 4
#define RL_WHEEL_DIM 2
/* Policy wheel order is left, right. CHASSIS wheel_motor order is right, left. */

/* --- joint feedback mapping: model index -> CHASSIS joint_motor[] index --- */
/* joint_motor[] = { ID1 right Phi1, ID2 right Phi4, ID3 left Phi4, ID4 left Phi1 } */
extern const uint8_t rl_joint_motor_index[RL_LEG_DIM];
/* DM8009 direction for the same model index, copied from chassis_task.h. */
extern const int8_t rl_joint_direction[RL_LEG_DIM];
/* Direction and per-joint constant offset between Phi and model q. */
extern const float rl_joint_model_sign[RL_LEG_DIM];
extern const float rl_joint_model_offset_rad[RL_LEG_DIM];

/* ------------------------------ wheels ------------------------------------ */
#define RL_WHEEL_RADIUS_M 0.055f           /* CHASSIS WHEEL_RADIUS */
#define RL_WHEEL_REDUCTION 15.764705882f   /* CHASSIS MotorInit ratio */
#define RL_WHEEL_TORQUE_PER_COUNT 0.00030064f /* Nm per current count */
#define RL_WHEEL_CURRENT_LIMIT_COUNTS 16384.0f
#define RL_WHEEL_MOTOR_TORQUE_LIMIT_NM \
    (RL_WHEEL_CURRENT_LIMIT_COUNTS * RL_WHEEL_TORQUE_PER_COUNT) /* ~4.93 Nm */
/* Policy wheel index -> CHASSIS wheel_motor[] index: left -> 1, right -> 0. */
extern const uint8_t rl_wheel_motor_index[RL_WHEEL_DIM];
/* DM/3508 direction per policy wheel index (W1 for left, W0 for right). */
extern const int8_t rl_wheel_direction[RL_WHEEL_DIM];
/* Model wheel axis sign: right wheel positive is backwards in the MJCF. */
extern const float rl_wheel_model_sign[RL_WHEEL_DIM];

/* ------------------------------ limits ------------------------------------ */
/* CHASSIS MAX_JOINT_TOR is 35 Nm; the motion policy was validated at 40 Nm.
 * The port never exceeds the hardware cap. Raising this needs a 70/70 motion
 * regression at the new limit, not just a constant change. */
#define RL_JOINT_HARDWARE_TORQUE_LIMIT_NM 35.0f
#define RL_LEG_SPEED_LIMIT_RAD_S 15.0f
#define RL_WHEEL_SPEED_LIMIT_RAD_S 30.0f

/* ------------------------- platform estimation ---------------------------- */
#define RL_TARGET_LEG_LENGTH_M 0.135f      /* docked/standing virtual leg length */
#define RL_MIN_LEG_LENGTH_M 0.135f
#define RL_MAX_LEG_LENGTH_M 0.357f
/* Hip-height bias: the model hip joint is not at the wheel axle.
 * 0.213006 (target_hip_height_m) - 0.055 - 0.135 = 0.023006. [UNVERIFIED] */
#define RL_HIP_HEIGHT_OFFSET_M 0.023006f
#define RL_USE_IMU_YAW 1

/* Extra IMU -> world correction as a quaternion (w, x, y, z). Keep identity:
 * dpc_default_params.chassis_axes already contains the BMI088 mount rotation,
 * so the firmware must feed the raw IMU-frame attitude, not a body-frame one.
 * Standing IMU attitude is ~[0, -0.5571, 0, 0.8304]. */
#define RL_IMU_MOUNT_QUAT_W 1.0f
#define RL_IMU_MOUNT_QUAT_X 0.0f
#define RL_IMU_MOUNT_QUAT_Y 0.0f
#define RL_IMU_MOUNT_QUAT_Z 0.0f

/* ------------------------------ safety ------------------------------------ */
/* The 1 kHz entry point takes the caller's millisecond tick. A gap longer
 * than this while RUNNING trips the watchdog and zeroes the outputs. */
#define RL_WATCHDOG_TIMEOUT_MS 50u
/* Command shaping applied at 1 kHz. The policy expects pre-shaped commands. */
#define RL_CMD_FORWARD_RAMP_MPS2 0.5f
#define RL_CMD_YAW_RAMP_RAD_S2 4.0f

#endif /* RL_PORT_CONFIG_H */
