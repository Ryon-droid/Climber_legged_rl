#include "rl_port_config.h"
#include "rl_controller_task.h"
#include "chassis_task.h"
#include "IMU_task.h"

#include <math.h>
#include <string.h>

extern Chassis_s CHASSIS;

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif
#ifndef M_PI_2
#define M_PI_2 1.57079632679489661923f
#endif

/* -------------------------- hardware mapping tables ----------------------- */
/*
 * Model order: 0 left_link1, 1 left_link_rear_1, 2 right_link1,
 *              3 right_rear_link1.
 * CHASSIS: joint_motor[0]=ID1 right Phi1, [1]=ID2 right Phi4,
 *          [2]=ID3 left Phi4, [3]=ID4 left Phi1.
 */
const uint8_t rl_joint_motor_index[RL_LEG_DIM] = {3u, 2u, 0u, 1u};
const int8_t rl_joint_direction[RL_LEG_DIM] = {
    J1_DIRECTION, J0_DIRECTION, J3_DIRECTION, J2_DIRECTION};

/* [UNVERIFIED] Provisional identity mapping; resolve with the two-pose
 * calibration in README.md before enabling closed loop. */
const float rl_joint_model_sign[RL_LEG_DIM] = {1.0f, 1.0f, 1.0f, 1.0f};
const float rl_joint_model_offset_rad[RL_LEG_DIM] = {0.0f, 0.0f, 0.0f, 0.0f};

/* Policy wheel index 0 = left -> wheel_motor[1]; 1 = right -> wheel_motor[0]. */
const uint8_t rl_wheel_motor_index[RL_WHEEL_DIM] = {1u, 0u};
const int8_t rl_wheel_direction[RL_WHEEL_DIM] = {W1_DIRECTION, W0_DIRECTION};
const float rl_wheel_model_sign[RL_WHEEL_DIM] = {1.0f, -1.0f};

/* ------------------------------ module state ------------------------------ */
static rl_state_t s_status;
static dpc_state_t s_sm;
static dpc_input_t s_in;
static dpc_output_t s_out;
static float s_offset[RL_LEG_DIM];
static float s_odom_xy[2];
static float s_cmd_forward_target;
static float s_cmd_yaw_target;
static float s_cmd_forward_m_s;
static float s_cmd_yaw_rad_s;
static rl_fault_t s_fault;
static uint32_t s_last_ms;
static int s_have_last_ms;
static float s_leg_target[RL_LEG_DIM];
static float s_wheel_target[RL_WHEEL_DIM];
static float s_leg_kp;
static float s_leg_kd;
static float s_wheel_kv;
static float s_leg_limit_nm;
static float s_wheel_limit_nm;
static float s_torque_scale;
static uint32_t s_tick;
static int s_have_output;

/* ------------------------------- utilities -------------------------------- */
static float clampf_local(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static void quat_from_euler_zyx(float roll, float pitch, float yaw, float q[4]) {
    const float cr = cosf(0.5f * roll), sr = sinf(0.5f * roll);
    const float cp = cosf(0.5f * pitch), sp = sinf(0.5f * pitch);
    const float cy = cosf(0.5f * yaw), sy = sinf(0.5f * yaw);
    q[0] = cr * cp * cy + sr * sp * sy;
    q[1] = sr * cp * cy - cr * sp * sy;
    q[2] = cr * sp * cy + sr * cp * sy;
    q[3] = cr * cp * sy - sr * sp * cy;
}

static void quat_normalize(float q[4]) {
    const float n = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (n > 1e-6f) {
        q[0] /= n; q[1] /= n; q[2] /= n; q[3] /= n;
    } else {
        q[0] = 1.0f; q[1] = 0.0f; q[2] = 0.0f; q[3] = 0.0f;
    }
}

static void quat_mul(const float a[4], const float b[4], float out[4]) {
    out[0] = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
    out[1] = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
    out[2] = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1];
    out[3] = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0];
}

static void quat_rotate(const float q[4], const float v[3], float out[3]) {
    const float w = q[0], x = q[1], y = q[2], z = q[3];
    const float xx = x * x, yy = y * y, zz = z * z;
    const float xy = x * y, xz = x * z, yz = y * z;
    const float wx = w * x, wy = w * y, wz = w * z;
    out[0] = (1.0f - 2.0f * (yy + zz)) * v[0] + 2.0f * (xy - wz) * v[1] +
             2.0f * (xz + wy) * v[2];
    out[1] = 2.0f * (xy + wz) * v[0] + (1.0f - 2.0f * (xx + zz)) * v[1] +
             2.0f * (yz - wx) * v[2];
    out[2] = 2.0f * (xz - wy) * v[0] + 2.0f * (yz + wx) * v[1] +
             (1.0f - 2.0f * (xx + yy)) * v[2];
}

static void quat_to_rot(const float q[4], float r[3][3]) {
    const float w = q[0], x = q[1], y = q[2], z = q[3];
    r[0][0] = 1.0f - 2.0f * (y * y + z * z);
    r[0][1] = 2.0f * (x * y - w * z);
    r[0][2] = 2.0f * (x * z + w * y);
    r[1][0] = 2.0f * (x * y + w * z);
    r[1][1] = 1.0f - 2.0f * (x * x + z * z);
    r[1][2] = 2.0f * (y * z - w * x);
    r[2][0] = 2.0f * (x * z - w * y);
    r[2][1] = 2.0f * (y * z + w * x);
    r[2][2] = 1.0f - 2.0f * (x * x + y * y);
}

/* Heading of the policy frame R = R_imu * chassis_axes. */
static float policy_yaw(const float q_imu[4]) {
    float rb[3][3], r[3][3];
    int i, j, k;
    quat_to_rot(q_imu, rb);
    for (i = 0; i < 3; ++i) {
        for (j = 0; j < 3; ++j) {
            r[i][j] = 0.0f;
            for (k = 0; k < 3; ++k) {
                r[i][j] += rb[i][k] * dpc_default_params.chassis_axes[k][j];
            }
        }
    }
    return atan2f(r[1][0], r[0][0]);
}

/* --------------------------- measurement helpers -------------------------- */
static void read_leg_model(float q[RL_LEG_DIM], float dq[RL_LEG_DIM]) {
    const Leg_t *leg = CHASSIS.fdb.leg;
    const float phi[RL_LEG_DIM] = {
        leg[0].joint.Phi1, leg[0].joint.Phi4,
        leg[1].joint.Phi1, leg[1].joint.Phi4};
    const float dphi[RL_LEG_DIM] = {
        leg[0].joint.dPhi1, leg[0].joint.dPhi4,
        leg[1].joint.dPhi1, leg[1].joint.dPhi4};
    int i;
    for (i = 0; i < RL_LEG_DIM; ++i) {
        q[i] = rl_joint_model_sign[i] * phi[i] + s_offset[i];
        dq[i] = rl_joint_model_sign[i] * dphi[i];
    }
}

/* Forward rim speed of one policy wheel, m/s. */
static float wheel_forward_speed_mps(int j) {
    const uint8_t m = rl_wheel_motor_index[j];
    return (float)rl_wheel_direction[j] * CHASSIS.wheel_motor[m].fdb.vel /
           RL_WHEEL_REDUCTION;
}

static int sensors_ok(void) {
    int i;
    if (!g_imu_debug.ready || !g_imu_debug.valid_attitude) return 0;
    for (i = 0; i < 4; ++i) {
        if (CHASSIS.joint_motor[i].offline) return 0;
    }
    for (i = 0; i < 2; ++i) {
        if (CHASSIS.wheel_motor[i].offline) return 0;
    }
    if (!isfinite(CHASSIS.fdb.leg[0].joint.Phi1) ||
        !isfinite(CHASSIS.fdb.leg[0].joint.Phi4) ||
        !isfinite(CHASSIS.fdb.leg[1].joint.Phi1) ||
        !isfinite(CHASSIS.fdb.leg[1].joint.Phi4)) {
        return 0;
    }
    return 1;
}

/* ------------------------------ input assembly ----------------------------- */
static void build_input(dpc_input_t *in) {
    float q[RL_LEG_DIM], dq[RL_LEG_DIM];
    float q_imu[4], q_mount[4], q_base[4];
    float gyro_imu[3], gyro_base[3];
    float v_left, v_right;
    const float dt = RL_CONTROL_PERIOD_S;

    read_leg_model(q, dq);
    v_left = wheel_forward_speed_mps(0);
    v_right = wheel_forward_speed_mps(1);

    q_mount[0] = RL_IMU_MOUNT_QUAT_W;
    q_mount[1] = RL_IMU_MOUNT_QUAT_X;
    q_mount[2] = RL_IMU_MOUNT_QUAT_Y;
    q_mount[3] = RL_IMU_MOUNT_QUAT_Z;
    quat_normalize(q_mount);
    quat_from_euler_zyx(CHASSIS.imu->angle[0], CHASSIS.imu->angle[1],
                        CHASSIS.imu->angle[2], q_imu);
    quat_mul(q_mount, q_imu, q_base);
    quat_normalize(q_base);

    gyro_imu[0] = CHASSIS.imu->gyro[0];
    gyro_imu[1] = CHASSIS.imu->gyro[1];
    gyro_imu[2] = CHASSIS.imu->gyro[2];
    quat_rotate(q_mount, gyro_imu, gyro_base);

    in->quat_wxyz[0] = q_base[0];
    in->quat_wxyz[1] = q_base[1];
    in->quat_wxyz[2] = q_base[2];
    in->quat_wxyz[3] = q_base[3];
    in->gyro_body_rad_s[0] = gyro_base[0];
    in->gyro_body_rad_s[1] = gyro_base[1];
    in->gyro_body_rad_s[2] = gyro_base[2];
    /* The contract asks for the base/IMU-frame planar velocity, so rotate the
     * body-forward speed through C. The z component that a tilted IMU mount
     * would produce is dropped, exactly like the 2-element interface. */
    {
        const float v_fwd = 0.5f * (v_left + v_right);
        in->lin_vel_body_m_s[0] = dpc_default_params.chassis_axes[0][0] * v_fwd;
        in->lin_vel_body_m_s[1] = dpc_default_params.chassis_axes[1][0] * v_fwd;
    }

    in->q_leg_rad[0] = q[0];
    in->q_leg_rad[1] = q[1];
    in->q_leg_rad[2] = q[2];
    in->q_leg_rad[3] = q[3];
    in->dq_active_rad_s[0] = dq[0];
    in->dq_active_rad_s[1] = dq[1];
    in->dq_active_rad_s[2] = dq[2];
    in->dq_active_rad_s[3] = dq[3];
    in->dq_active_rad_s[4] = rl_wheel_model_sign[0] * v_left / RL_WHEEL_RADIUS_M;
    in->dq_active_rad_s[5] = rl_wheel_model_sign[1] * v_right / RL_WHEEL_RADIUS_M;

    {
        const Leg_t *leg = CHASSIS.fdb.leg;
        const float pitch = CHASSIS.fdb.body.pitch;
        const float theta[2] = {
            M_PI_2 - leg[0].rod.Phi0 + pitch,
            M_PI_2 - leg[1].rod.Phi0 + pitch};
        in->virtual_leg_length_m = 0.5f * (leg[0].rod.L0 + leg[1].rod.L0);
        in->hip_height_m = RL_HIP_HEIGHT_OFFSET_M + RL_WHEEL_RADIUS_M +
                           0.5f * (leg[0].rod.L0 * cosf(theta[0]) +
                                   leg[1].rod.L0 * cosf(theta[1]));
    }

    /* Dead-reckoned anchor frame: integrate body-forward speed along the
     * policy heading. Replace with a real odometry source if one appears. */
    {
#if RL_USE_IMU_YAW
        const float yaw = policy_yaw(q_base);
#else
        const float yaw = 0.0f;
#endif
        const float v_fwd = 0.5f * (v_left + v_right);
        s_odom_xy[0] += v_fwd * cosf(yaw) * dt;
        s_odom_xy[1] += v_fwd * sinf(yaw) * dt;
        in->position_xy_m[0] = s_odom_xy[0];
        in->position_xy_m[1] = s_odom_xy[1];
        in->heading_rad = yaw;
    }

    in->cmd_forward_m_s = s_cmd_forward_m_s;
    in->cmd_yaw_rad_s = s_cmd_yaw_rad_s;
}

/* ------------------------------- output stage ----------------------------- */
static void zero_outputs(void) {
    int i;
    for (i = 0; i < 4; ++i) CHASSIS.joint_motor[i].set.tor = 0.0f;
    for (i = 0; i < 2; ++i) CHASSIS.wheel_motor[i].set.curr = 0.0f;
}

static void apply_pd(void) {
    float q[RL_LEG_DIM], dq[RL_LEG_DIM];
    int i;

    read_leg_model(q, dq);
    for (i = 0; i < RL_LEG_DIM; ++i) {
        float tau = s_leg_kp * (s_leg_target[i] - q[i]) - s_leg_kd * dq[i];
        if (!isfinite(tau)) tau = 0.0f;
        tau = clampf_local(tau, -s_leg_limit_nm, s_leg_limit_nm);
        /* Same gate as the simulation: refuse to keep accelerating past the
         * speed limit, but always allow braking. */
        if (fabsf(dq[i]) > RL_LEG_SPEED_LIMIT_RAD_S && tau * dq[i] > 0.0f) {
            tau = 0.0f;
        }
        CHASSIS.joint_motor[rl_joint_motor_index[i]].set.tor =
            tau * rl_joint_model_sign[i] * (float)rl_joint_direction[i];
    }

    for (i = 0; i < RL_WHEEL_DIM; ++i) {
        const float speed = rl_wheel_model_sign[i] *
                            wheel_forward_speed_mps(i) / RL_WHEEL_RADIUS_M;
        float tau = s_wheel_kv * (s_wheel_target[i] - speed);
        float tau_motor;
        float counts;
        if (!isfinite(tau)) tau = 0.0f;
        tau = clampf_local(tau, -s_wheel_limit_nm, s_wheel_limit_nm);
        if (fabsf(speed) > RL_WHEEL_SPEED_LIMIT_RAD_S && tau * speed > 0.0f) {
            tau = 0.0f;
        }
        tau_motor = tau * rl_wheel_model_sign[i] * (float)rl_wheel_direction[i];
        counts = tau_motor / RL_WHEEL_TORQUE_PER_COUNT;
        counts = clampf_local(counts, -RL_WHEEL_CURRENT_LIMIT_COUNTS,
                              RL_WHEEL_CURRENT_LIMIT_COUNTS);
        CHASSIS.wheel_motor[rl_wheel_motor_index[i]].set.curr = counts;
    }
}

static void enter_fault(rl_fault_t code) {
    zero_outputs();
    s_status = RL_STATE_FAULT;
    s_fault = code;
    s_have_output = 0;
}

static float ramp_toward(float current, float target, float max_step) {
    const float delta = clampf_local(target - current, -max_step, max_step);
    return current + delta;
}

/* --------------------------------- public --------------------------------- */
void rl_controller_init(void) {
    int i;
    for (i = 0; i < RL_LEG_DIM; ++i) {
        s_offset[i] = rl_joint_model_offset_rad[i];
        s_leg_target[i] = dpc_default_params.nominal_leg_q_rad[i];
    }
    for (i = 0; i < RL_WHEEL_DIM; ++i) s_wheel_target[i] = 0.0f;
    s_leg_kp = dpc_default_params.leg_kp;
    s_leg_kd = dpc_default_params.leg_kd;
    s_wheel_kv = dpc_default_params.wheel_kv;
    s_leg_limit_nm = RL_JOINT_HARDWARE_TORQUE_LIMIT_NM;
    s_wheel_limit_nm = RL_WHEEL_MOTOR_TORQUE_LIMIT_NM;
    s_torque_scale = 1.0f;
    s_odom_xy[0] = 0.0f;
    s_odom_xy[1] = 0.0f;
    s_cmd_forward_target = 0.0f;
    s_cmd_yaw_target = 0.0f;
    s_cmd_forward_m_s = 0.0f;
    s_cmd_yaw_rad_s = 0.0f;
    s_tick = 0u;
    s_have_output = 0;
    s_have_last_ms = 0;
    s_fault = RL_FAULT_NONE;
    s_status = RL_STATE_DISABLED;
}

int rl_controller_enable(void) {
    float q[RL_LEG_DIM], dq[RL_LEG_DIM];
    float deviation = 0.0f;
    int i;

    s_fault = RL_FAULT_NONE;
    if (!sensors_ok()) {
        s_fault = RL_FAULT_SENSOR;
        return -1;
    }
    read_leg_model(q, dq);
    for (i = 0; i < RL_LEG_DIM; ++i) {
        const float d = fabsf(q[i] - dpc_default_params.nominal_leg_q_rad[i]);
        if (d > deviation) deviation = d;
    }
    /* Refuse to close the loop while the encoder-to-model map is obviously
     * wrong. Run rl_controller_calibrate_standing() first. */
    if (deviation > 0.35f) {
        s_fault = RL_FAULT_NOT_CALIBRATED;
        return -2;
    }

    s_odom_xy[0] = 0.0f;
    s_odom_xy[1] = 0.0f;
    s_cmd_forward_target = 0.0f;
    s_cmd_yaw_target = 0.0f;
    s_cmd_forward_m_s = 0.0f;
    s_cmd_yaw_rad_s = 0.0f;
    s_tick = 0u;
    s_have_output = 0;
    s_have_last_ms = 0;

    build_input(&s_in);
    dpc_init(&s_sm, &dpc_default_params, &s_in);
    s_status = RL_STATE_RUNNING;
    return 0;
}

void rl_controller_disable(void) {
    zero_outputs();
    s_status = RL_STATE_DISABLED;
    s_have_output = 0;
}

void rl_controller_1khz(uint32_t now_ms) {
    if (s_status != RL_STATE_RUNNING) {
        s_have_last_ms = 0;
        return;
    }
    if (s_have_last_ms &&
        (uint32_t)(now_ms - s_last_ms) > RL_WATCHDOG_TIMEOUT_MS) {
        s_last_ms = now_ms;
        enter_fault(RL_FAULT_WATCHDOG);
        return;
    }
    s_last_ms = now_ms;
    s_have_last_ms = 1;

    if (!sensors_ok()) {
        enter_fault(RL_FAULT_SENSOR);
        return;
    }

    /* Command shaping runs every 1 ms so a step never reaches dpc_step. */
    s_cmd_forward_m_s = ramp_toward(s_cmd_forward_m_s, s_cmd_forward_target,
                                    RL_CMD_FORWARD_RAMP_MPS2 *
                                        RL_LOW_LEVEL_PERIOD_S);
    s_cmd_yaw_rad_s = ramp_toward(s_cmd_yaw_rad_s, s_cmd_yaw_target,
                                  RL_CMD_YAW_RAMP_RAD_S2 *
                                      RL_LOW_LEVEL_PERIOD_S);

    if (s_tick == 0u) {
        build_input(&s_in);
        dpc_step(&dpc_motion_actor, &dpc_getup_actor, &dpc_getup_reference,
                 &dpc_default_params, &s_in, &s_sm, &s_out);
        s_leg_kp = s_out.leg_kp;
        s_leg_kd = s_out.leg_kd;
        s_wheel_kv = s_out.wheel_kv;
        s_leg_limit_nm = s_torque_scale * fminf(s_out.leg_torque_limit_nm,
                                                RL_JOINT_HARDWARE_TORQUE_LIMIT_NM);
        s_wheel_limit_nm = s_torque_scale *
                           fminf(s_out.wheel_torque_limit_nm,
                                 RL_WHEEL_MOTOR_TORQUE_LIMIT_NM);
        memcpy(s_leg_target, s_out.leg_target_rad, sizeof(s_leg_target));
        memcpy(s_wheel_target, s_out.wheel_target_rad_s,
               sizeof(s_wheel_target));
        s_have_output = 1;
    }
    s_tick = (s_tick + 1u) % RL_CONTROL_DECIMATION;

    apply_pd();
}

void rl_controller_set_command(float forward_m_s, float yaw_rad_s) {
    s_cmd_forward_target = clampf_local(forward_m_s, -2.0f, 2.0f);
    s_cmd_yaw_target = clampf_local(yaw_rad_s, -2.0f, 2.0f);
}

void rl_controller_set_torque_scale(float scale) {
    s_torque_scale = clampf_local(scale, 0.0f, 1.0f);
}

rl_state_t rl_controller_state(void) {
    return s_status;
}

const dpc_output_t *rl_controller_output(void) {
    return s_have_output ? &s_out : 0;
}

int rl_controller_calibrate_standing(void) {
    const Leg_t *leg = CHASSIS.fdb.leg;
    const float phi[RL_LEG_DIM] = {
        leg[0].joint.Phi1, leg[0].joint.Phi4,
        leg[1].joint.Phi1, leg[1].joint.Phi4};
    int i;

    if (!sensors_ok()) return -1;
    /* No angle wrapping here: the offset is a free real constant and the
     * motor position is multi-turn, so q_model lands exactly on nominal. */
    for (i = 0; i < RL_LEG_DIM; ++i) {
        s_offset[i] = dpc_default_params.nominal_leg_q_rad[i] -
                      rl_joint_model_sign[i] * phi[i];
    }
    return 0;
}

const float *rl_controller_joint_offsets(void) {
    return s_offset;
}

void rl_controller_get_debug(rl_debug_t *out) {
    const Leg_t *leg;
    float q[RL_LEG_DIM], dq[RL_LEG_DIM];
    int i;

    if (out == 0) return;
    memset(out, 0, sizeof(*out));
    out->state = s_status;
    out->fault = s_fault;
    out->mode = (int)s_sm.mode;

    leg = CHASSIS.fdb.leg;
    out->leg_phi_rad[0] = leg[0].joint.Phi1;
    out->leg_phi_rad[1] = leg[0].joint.Phi4;
    out->leg_phi_rad[2] = leg[1].joint.Phi1;
    out->leg_phi_rad[3] = leg[1].joint.Phi4;

    read_leg_model(q, dq);
    for (i = 0; i < RL_LEG_DIM; ++i) {
        out->q_measured_rad[i] = q[i];
        out->q_target_rad[i] = s_leg_target[i];
        out->joint_torque_nm[i] =
            CHASSIS.joint_motor[rl_joint_motor_index[i]].set.tor;
        out->offsets_rad[i] = s_offset[i];
    }
    for (i = 0; i < RL_WHEEL_DIM; ++i) {
        out->wheel_current_counts[i] =
            CHASSIS.wheel_motor[rl_wheel_motor_index[i]].set.curr;
    }

    if (s_have_output) {
        out->tilt_rad = s_out.tilt_rad;
        out->planar_vel_obs[0] = s_out.obs[28];
        out->planar_vel_obs[1] = s_out.obs[29];
    }
}
