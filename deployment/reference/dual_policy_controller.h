/*
 * Dual-policy (MOTION + GETUP) reference controller for the 208 mm wheel-leg
 * climber. Pure C99, no dynamic allocation, no libm beyond tanhf/acosf/atan2f.
 *
 * This file mirrors the simulation state machine that passed:
 *   - official folded get-up assessment 8/10 (9/10 acquired)
 *   - dual-policy state machine 10/10 with >= 5 s MOTION hold
 *   - motion regression 70/70 with the 0.05 common-mode wheel slew
 *
 * All numeric parameters and weights come from generated_assets.c, which is
 * produced from the exported interface.json / actor_numpy_weights.npz files.
 * Do not hand-edit deployment constants here.
 *
 * Joint order (actions, observations, limits): left_link1, left_link_rear_1,
 * right_link1, right_link_rear_link1. Wheel order: left, right.
 */
#ifndef DPC_CONTROLLER_H
#define DPC_CONTROLLER_H

#ifdef __cplusplus
extern "C" {
#endif

#define DPC_OBS_DIM 36
#define DPC_ACT_DIM 6
#define DPC_LEG_DIM 4
#define DPC_WHEEL_DIM 2
#define DPC_MAX_WIDTH 128
#define DPC_CLIP 10.0f

typedef enum {
    DPC_MODE_MOTION = 0,
    DPC_MODE_GETUP = 1,
    DPC_MODE_FAULT = 2
} dpc_mode_t;

typedef struct {
    const float *w; /* row-major [out_dim][in_dim] */
    const float *b; /* [out_dim] */
    int in_dim;
    int out_dim;
} dpc_dense_t;

typedef struct {
    int layer_count;
    const dpc_dense_t *layers;
} dpc_mlp_t;

typedef struct {
    dpc_mlp_t parent;
    const dpc_dense_t *residual_layers;
    int residual_layer_count;
    float residual_limit;
} dpc_actor_t;

typedef struct {
    const float *progress;   /* [count], 0..1, nondecreasing */
    const float *leg_q;      /* [count][4], row-major */
    int count;
} dpc_reference_t;

typedef struct {
    float control_period_s;

    /* Base-to-chassis rotation C. The policy frame is R = R_base * C. */
    float chassis_axes[3][3];

    float nominal_leg_q_rad[DPC_LEG_DIM];
    float leg_low_rad[DPC_LEG_DIM];
    float leg_high_rad[DPC_LEG_DIM];
    float leg_action_scale_rad;
    float wheel_action_scale_rad_s;
    float wheel_action_sign[DPC_WHEEL_DIM];

    float leg_kp;
    float leg_kd;
    float wheel_kv;
    float leg_torque_limit_nm;   /* MOTION: the motion policy's validated 40 Nm */
    float wheel_torque_limit_nm;
    float leg_speed_limit_rad_s;
    float wheel_speed_limit_rad_s;

    /* GETUP PD envelope (policy_control). */
    float rise_leg_kp;
    float rise_leg_kd;
    float standing_leg_kp;
    float standing_leg_kd;

    /* GETUP motor envelope (policy_control). */
    float getup_peak_torque_limit_nm;
    float getup_rated_torque_limit_nm;
    float getup_peak_window_s;
    float getup_rise_gain_s;
    float getup_leg_target_scale_rad;
    float getup_phase_seconds;
    float getup_rise_seconds;
    float getup_settle_seconds;
    float getup_deadline_seconds;
    /* Reference clock offset. 0 for deployment; the simulation state-machine
     * harness used 0.3 s because its GETUP clock started at reset. */
    float getup_reference_offset_s;

    float target_leg_length_m;
    float target_hip_height_m;

    /* Fall detection: tilt or virtual leg length, sustained fall_hold_s. */
    float fall_tilt_rad;
    float fall_hold_s;
    float fall_leg_length_m;

    /* Hand-off verification: tilt and virtual leg length only. */
    float settle_tilt_rad;
    float settle_leg_length_m;

    /* Common-mode wheel slew. Controller-side; MOTION only. */
    float wheel_slew_limit;
} dpc_params_t;

typedef struct {
    /* Base orientation, body-to-world, w x y z, normalized by dpc_step. */
    float quat_wxyz[4];
    /* IMU gyro in base axes, rad/s. */
    float gyro_body_rad_s[3];
    /* Base-frame planar velocity, m/s. */
    float lin_vel_body_m_s[2];

    /* Active joints, model order. */
    float q_leg_rad[DPC_LEG_DIM];
    float dq_active_rad_s[DPC_ACT_DIM];

    /* Platform estimates used by the observation contract. */
    float hip_height_m;
    float virtual_leg_length_m;
    /* Planar position and heading in one fixed anchor frame (odometry). */
    float position_xy_m[2];
    float heading_rad;

    float cmd_forward_m_s;
    float cmd_yaw_rad_s;
} dpc_input_t;

typedef struct {
    dpc_mode_t mode;
    int acquired;      /* 1: nominal-residual leg map (MOTION); 0: incremental */
    int getup_failed;  /* 1 after the GETUP deadline; requires external reset */

    float phase;
    float leg_reference_rad[DPC_LEG_DIM];
    float leg_target_rad[DPC_LEG_DIM];
    float wheel_target_rad_s[DPC_WHEEL_DIM];

    float leg_kp;
    float leg_kd;
    float wheel_kv;
    float leg_torque_limit_nm;
    float wheel_torque_limit_nm;

    /* Telemetry. */
    float obs[DPC_OBS_DIM];
    float action[DPC_ACT_DIM];       /* clipped raw actor output */
    float applied_wheel_cmd[DPC_WHEEL_DIM];
    float tilt_rad;
    float fall_timer_s;
    float settle_timer_s;
    float getup_elapsed_s;
} dpc_output_t;

typedef struct {
    dpc_mode_t mode;
    int acquired;
    int getup_failed;

    float fall_timer_s;
    float settle_timer_s;
    float getup_elapsed_s;

    float prev_action[DPC_ACT_DIM];   /* clipped raw actor output */
    float applied_wheels[DPC_WHEEL_DIM];

    float hold_xy[2];
    float hold_heading_rad;
    int prev_idle;

    float leg_reference_rad[DPC_LEG_DIM];
    float phase;
} dpc_state_t;

/* Latch the hold reference at the current pose and enter MOTION. */
void dpc_init(dpc_state_t *state, const dpc_params_t *params, const dpc_input_t *in);

/* One 100 Hz control step. Call at params->control_period_s. */
void dpc_step(const dpc_actor_t *motion_actor, const dpc_actor_t *getup_actor,
              const dpc_reference_t *getup_reference, const dpc_params_t *params,
              const dpc_input_t *in, dpc_state_t *state, dpc_output_t *out);

/* Exposed for tests / firmware cross-checks. */
void dpc_observe(const dpc_params_t *params, const dpc_input_t *in,
                 const dpc_state_t *state, const float leg_reference[DPC_LEG_DIM],
                 float phase, int idle, float obs[DPC_OBS_DIM]);

void dpc_actor_forward(const dpc_actor_t *actor, const float obs[DPC_OBS_DIM],
                       float action[DPC_ACT_DIM]);

/* Generated assets (deployment/reference/generated/deployment_assets.c). */
extern const dpc_actor_t dpc_motion_actor;
extern const dpc_actor_t dpc_getup_actor;
extern const dpc_reference_t dpc_getup_reference;
extern const dpc_params_t dpc_default_params;

#ifdef __cplusplus
}
#endif

#endif /* DPC_CONTROLLER_H */
