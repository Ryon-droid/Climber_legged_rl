/*
 * 100 Hz dual-policy controller + 1 kHz joint/wheel PD for CHASSIS.
 *
 * Call order inside the existing 1 ms chassis loop:
 *     UpdateMotorStatus();
 *     UpdateBodyStatus(); UpdateLegStatus();   (existing, already run)
 *     rl_controller_1khz();                    (this module)
 *     ChassisSendCmd();                        (existing, sends set.tor / set.curr)
 *
 * This module only writes CHASSIS.joint_motor[].set.tor and
 * CHASSIS.wheel_motor[].set.curr; it never touches the CAN drivers directly.
 */
#ifndef RL_CONTROLLER_TASK_H
#define RL_CONTROLLER_TASK_H

#include "../reference/dual_policy_controller.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    RL_STATE_DISABLED = 0,
    RL_STATE_RUNNING = 1,
    RL_STATE_FAULT = 2
} rl_state_t;

typedef enum {
    RL_FAULT_NONE = 0,
    RL_FAULT_SENSOR = 1,
    RL_FAULT_WATCHDOG = 2,
    RL_FAULT_NOT_CALIBRATED = 3
} rl_fault_t;

typedef struct {
    rl_state_t state;
    rl_fault_t fault;
    int mode;                       /* dpc_mode_t: 0 MOTION, 1 GETUP, 2 FAULT */
    float leg_phi_rad[4];           /* raw CHASSIS Phi1/Phi4, model order */
    float q_measured_rad[4];        /* mapped model q */
    float q_target_rad[4];
    float joint_torque_nm[4];       /* last commanded motor torque */
    float wheel_current_counts[2];  /* last commanded current */
    float tilt_rad;
    float planar_vel_obs[2];        /* obs[28], obs[29] */
    float offsets_rad[4];           /* active encoder->model offsets */
} rl_debug_t;

/* Zero the internal state. Does not touch the motors. */
void rl_controller_init(void);

/*
 * Latch the current pose as the odometry/hold anchor and start the dual
 * policy in MOTION. Returns 0 on success, -1 when the IMU or a motor is not
 * ready. Only call while the robot is upright and stationary.
 */
int rl_controller_enable(void);

/* Zero joint torque and wheel current, then leave RUNNING. */
void rl_controller_disable(void);

/*
 * One 1 kHz tick. Runs dpc_step every RL_CONTROL_DECIMATION calls and the
 * leg/wheel PD every call. Writes set.tor / set.curr only; call
 * ChassisSendCmd() afterwards. now_ms is the caller's monotonic millisecond
 * tick (HAL_GetTick / osKernelGetTickCount); a gap > RL_WATCHDOG_TIMEOUT_MS
 * while RUNNING trips the watchdog.
 */
void rl_controller_1khz(uint32_t now_ms);

/* Shaped commands; the upstream ramp is still expected to smooth steps. */
void rl_controller_set_command(float forward_m_s, float yaw_rad_s);

/* Bench torque scale in [0, 1], applied to the joint/wheel limits. Use 0.2
 * for the first suspended run, 1.0 for the full envelope. */
void rl_controller_set_torque_scale(float scale);

rl_state_t rl_controller_state(void);

/* Last controller output, for telemetry. Valid after the first 100 Hz step. */
const dpc_output_t *rl_controller_output(void);

/*
 * Record model q = nominal at the current encoder pose:
 *     offset[i] = nominal_leg_q_rad[i] - sign[i] * Phi[i]
 * RAM only. Place the robot at L0 = 0.135 m, Phi0 = pi/2, body upright,
 * then read the offsets back over the debug console and store them in
 * rl_port_config.h. Returns 0 on success.
 */
int rl_controller_calibrate_standing(void);

/* Current offset table (model order). Log it after calibration and copy the
 * four values into rl_joint_model_offset_rad in rl_port_config.h. */
const float *rl_controller_joint_offsets(void);

/* Snapshot for a debugger watch window or a serial log. */
void rl_controller_get_debug(rl_debug_t *out);

#ifdef __cplusplus
}
#endif

#endif /* RL_CONTROLLER_TASK_H */
