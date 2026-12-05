/*
 * Dual-policy reference controller. See dual_policy_controller.h.
 *
 * Sequence, per control tick (100 Hz):
 *   1. Measure tilt, virtual leg length, idle state.
 *   2. MOTION: accumulate the fall timer; on 0.3 s prone, re-latch the hold
 *      reference and enter GETUP with cleared action history.
 *   3. GETUP: advance the guided leg reference, settle-verify, then hand off
 *      to MOTION with a re-latched hold reference and cleared action history.
 *   4. Assemble the 36-input frame for the active mode and run its actor.
 *   5. Decode actions: MOTION v_yaw mix + common-mode slew; GETUP direct wheels
 *      without slew.
 */
#include "dual_policy_controller.h"

#include <math.h>
#include <string.h>

static float clampf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static float smoothstep01(float t) {
    t = clampf(t, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

static int is_idle(float forward, float yaw) {
    return fabsf(forward) < 1e-8f && fabsf(yaw) < 1e-8f;
}

static void quat_to_rot(const float q_in[4], float r[3][3]) {
    float q[4];
    float n = sqrtf(q_in[0] * q_in[0] + q_in[1] * q_in[1] +
                    q_in[2] * q_in[2] + q_in[3] * q_in[3]);
    if (!(n > 1e-8f)) {
        memset(r, 0, sizeof(float) * 9);
        r[0][0] = r[1][1] = r[2][2] = 1.0f;
        return;
    }
    q[0] = q_in[0] / n;
    q[1] = q_in[1] / n;
    q[2] = q_in[2] / n;
    q[3] = q_in[3] / n;
    r[0][0] = 1.0f - 2.0f * (q[2] * q[2] + q[3] * q[3]);
    r[0][1] = 2.0f * (q[1] * q[2] - q[0] * q[3]);
    r[0][2] = 2.0f * (q[1] * q[3] + q[0] * q[2]);
    r[1][0] = 2.0f * (q[1] * q[2] + q[0] * q[3]);
    r[1][1] = 1.0f - 2.0f * (q[1] * q[1] + q[3] * q[3]);
    r[1][2] = 2.0f * (q[2] * q[3] - q[0] * q[1]);
    r[2][0] = 2.0f * (q[1] * q[3] - q[0] * q[2]);
    r[2][1] = 2.0f * (q[2] * q[3] + q[0] * q[1]);
    r[2][2] = 1.0f - 2.0f * (q[1] * q[1] + q[2] * q[2]);
}

static void mat3_mul(const float a[3][3], const float b[3][3], float out[3][3]) {
    int i, j, k;
    for (i = 0; i < 3; ++i) {
        for (j = 0; j < 3; ++j) {
            float s = 0.0f;
            for (k = 0; k < 3; ++k) s += a[i][k] * b[k][j];
            out[i][j] = s;
        }
    }
}

static void dense_forward(const dpc_dense_t *l, const float *x, float *y) {
    int o, i;
    for (o = 0; o < l->out_dim; ++o) {
        const float *row = l->w + (size_t)o * (size_t)l->in_dim;
        float s = l->b[o];
        for (i = 0; i < l->in_dim; ++i) s += row[i] * x[i];
        y[o] = s;
    }
}

static void mlp_forward(const dpc_mlp_t *m, const float *x, float *y) {
    float cur[DPC_MAX_WIDTH];
    float nxt[DPC_MAX_WIDTH];
    int l, i;
    int width = m->layers[0].in_dim;
    if (width > DPC_MAX_WIDTH) width = DPC_MAX_WIDTH;
    for (i = 0; i < width; ++i) cur[i] = x[i];
    for (l = 0; l < m->layer_count; ++l) {
        const dpc_dense_t *layer = &m->layers[l];
        int out_width = layer->out_dim > DPC_MAX_WIDTH ? DPC_MAX_WIDTH : layer->out_dim;
        dense_forward(layer, cur, nxt);
        if (l + 1 < m->layer_count) {
            for (i = 0; i < out_width; ++i) nxt[i] = nxt[i] > 0.0f ? nxt[i] : 0.0f;
        }
        for (i = 0; i < out_width; ++i) cur[i] = nxt[i];
    }
    {
        int out_dim = m->layers[m->layer_count - 1].out_dim;
        for (i = 0; i < out_dim; ++i) y[i] = cur[i];
    }
}

void dpc_actor_forward(const dpc_actor_t *actor, const float obs[DPC_OBS_DIM],
                       float action[DPC_ACT_DIM]) {
    float mean[DPC_ACT_DIM];
    int i;
    mlp_forward(&actor->parent, obs, mean);
    if (actor->residual_layer_count > 0 && actor->residual_limit != 0.0f) {
        dpc_mlp_t residual_mlp;
        float residual;
        residual_mlp.layer_count = actor->residual_layer_count;
        residual_mlp.layers = actor->residual_layers;
        mlp_forward(&residual_mlp, obs, &residual);
        mean[5] += actor->residual_limit * tanhf(residual);
    }
    for (i = 0; i < DPC_ACT_DIM; ++i) action[i] = clampf(mean[i], -1.0f, 1.0f);
}

static void reference_at(const dpc_reference_t *ref, float blend,
                         float out[DPC_LEG_DIM]) {
    int k;
    if (ref->count <= 0) {
        out[0] = out[1] = out[2] = out[3] = 0.0f;
        return;
    }
    if (blend <= ref->progress[0]) {
        for (k = 0; k < DPC_LEG_DIM; ++k) out[k] = ref->leg_q[k];
        return;
    }
    if (blend >= ref->progress[ref->count - 1]) {
        const float *last = ref->leg_q + (size_t)(ref->count - 1) * DPC_LEG_DIM;
        for (k = 0; k < DPC_LEG_DIM; ++k) out[k] = last[k];
        return;
    }
    for (k = 0; k + 1 < ref->count; ++k) {
        if (blend >= ref->progress[k] && blend <= ref->progress[k + 1]) {
            float p0 = ref->progress[k];
            float p1 = ref->progress[k + 1];
            float t = (p1 - p0) > 1e-12f ? (blend - p0) / (p1 - p0) : 0.0f;
            const float *q0 = ref->leg_q + (size_t)k * DPC_LEG_DIM;
            const float *q1 = ref->leg_q + (size_t)(k + 1) * DPC_LEG_DIM;
            int j;
            for (j = 0; j < DPC_LEG_DIM; ++j) out[j] = q0[j] + t * (q1[j] - q0[j]);
            return;
        }
    }
    {
        const float *last = ref->leg_q + (size_t)(ref->count - 1) * DPC_LEG_DIM;
        for (k = 0; k < DPC_LEG_DIM; ++k) out[k] = last[k];
    }
}

/* Derived frame quantities. R = R_base * chassis_axes (policy frame to world). */
static void frame_terms(const dpc_params_t *p, const dpc_input_t *in,
                        float r_out[3][3], float gravity[3], float angular[3],
                        float linear[3]) {
    float rb[3][3];
    float c[3][3];
    float g_base[3];
    int i, j;
    quat_to_rot(in->quat_wxyz, rb);
    for (i = 0; i < 3; ++i)
        for (j = 0; j < 3; ++j) c[i][j] = p->chassis_axes[i][j];
    if (r_out != 0) mat3_mul(rb, c, r_out);
    /* World gravity expressed in base axes: -R_base[2][:]. */
    g_base[0] = -rb[2][0];
    g_base[1] = -rb[2][1];
    g_base[2] = -rb[2][2];
    for (i = 0; i < 3; ++i) {
        float g = 0.0f, w = 0.0f, v = 0.0f;
        for (j = 0; j < 3; ++j) {
            /* C^T * base-frame vector. */
            g += c[j][i] * g_base[j];
            w += c[j][i] * in->gyro_body_rad_s[j];
            if (j < 2) v += c[j][i] * in->lin_vel_body_m_s[j];
        }
        gravity[i] = g;
        angular[i] = w;
        linear[i] = v;
    }
}

static void latch_hold(dpc_state_t *s, const dpc_input_t *in) {
    s->hold_xy[0] = in->position_xy_m[0];
    s->hold_xy[1] = in->position_xy_m[1];
    s->hold_heading_rad = in->heading_rad;
}

static void clear_history(dpc_state_t *s) {
    memset(s->prev_action, 0, sizeof(s->prev_action));
    memset(s->applied_wheels, 0, sizeof(s->applied_wheels));
}

void dpc_observe(const dpc_params_t *p, const dpc_input_t *in,
                 const dpc_state_t *s, const float leg_reference[DPC_LEG_DIM],
                 float phase, int idle, float obs[DPC_OBS_DIM]) {
    float r[3][3], gravity[3], angular[3], linear[3];
    float dx, dy, local_x, local_y, heading_error;
    int i;

    frame_terms(p, in, r, gravity, angular, linear);

    obs[0] = 0.25f * angular[0];
    obs[1] = 0.25f * angular[1];
    obs[2] = 0.25f * angular[2];
    obs[3] = gravity[0];
    obs[4] = gravity[1];
    obs[5] = gravity[2];
    obs[6] = 2.0f * in->cmd_forward_m_s;
    obs[7] = 0.25f * in->cmd_yaw_rad_s;
    for (i = 0; i < DPC_LEG_DIM; ++i)
        obs[8 + i] = in->q_leg_rad[i] - p->nominal_leg_q_rad[i];
    for (i = 0; i < DPC_ACT_DIM; ++i)
        obs[12 + i] = 0.05f * in->dq_active_rad_s[i];
    for (i = 0; i < 4; ++i) obs[18 + i] = s->prev_action[i];
    for (i = 0; i < 2; ++i) obs[22 + i] = s->applied_wheels[i];

    dx = in->position_xy_m[0] - s->hold_xy[0];
    dy = in->position_xy_m[1] - s->hold_xy[1];
    local_x = r[0][0] * dx + r[1][0] * dy;
    local_y = r[0][1] * dx + r[1][1] * dy;
    heading_error = atan2f(sinf(in->heading_rad - s->hold_heading_rad),
                           cosf(in->heading_rad - s->hold_heading_rad));
    if (idle) {
        obs[24] = 5.0f * local_x;
        obs[25] = 5.0f * local_y;
        obs[26] = sinf(heading_error);
        obs[27] = cosf(heading_error) - 1.0f;
    } else {
        obs[24] = 0.0f;
        obs[25] = 0.0f;
        obs[26] = 0.0f;
        obs[27] = 0.0f;
    }
    obs[28] = 2.0f * linear[0];
    obs[29] = 2.0f * linear[1];

    if (s->mode == DPC_MODE_MOTION) {
        obs[30] = obs[31] = obs[32] = obs[33] = 0.0f;
        obs[35] = 1.0f;
    } else {
        for (i = 0; i < DPC_LEG_DIM; ++i)
            obs[30 + i] = leg_reference[i] - p->nominal_leg_q_rad[i];
        obs[35] = phase;
    }
    obs[34] = 5.0f * (in->hip_height_m - p->target_hip_height_m);

    for (i = 0; i < DPC_OBS_DIM; ++i) obs[i] = clampf(obs[i], -DPC_CLIP, DPC_CLIP);
}

void dpc_init(dpc_state_t *state, const dpc_params_t *params, const dpc_input_t *in) {
    (void)params;
    memset(state, 0, sizeof(*state));
    state->mode = DPC_MODE_MOTION;
    state->acquired = 1;
    state->prev_idle = 1;
    latch_hold(state, in);
    state->phase = 1.0f;
    {
        int i;
        for (i = 0; i < DPC_LEG_DIM; ++i) state->leg_reference_rad[i] = 0.0f;
    }
}

void dpc_step(const dpc_actor_t *motion_actor, const dpc_actor_t *getup_actor,
              const dpc_reference_t *getup_reference, const dpc_params_t *params,
              const dpc_input_t *in, dpc_state_t *state, dpc_output_t *out) {
    const float dt = params->control_period_s;
    float r[3][3], gravity[3], angular[3], linear[3];
    float tilt;
    int idle;
    int switched_to_motion = 0;
    int i;

    frame_terms(params, in, r, gravity, angular, linear);
    tilt = acosf(clampf(-gravity[2], -1.0f, 1.0f));
    idle = is_idle(in->cmd_forward_m_s, in->cmd_yaw_rad_s);

    /* ---- timers and mode transitions, using the current measurement ---- */
    if (state->mode == DPC_MODE_GETUP) {
        state->getup_elapsed_s += dt;
        if (tilt < params->settle_tilt_rad &&
            fabsf(in->virtual_leg_length_m - params->target_leg_length_m) <=
                params->settle_leg_length_m) {
            state->settle_timer_s += dt;
        } else {
            state->settle_timer_s = 0.0f;
        }
        if (state->settle_timer_s >= params->getup_settle_seconds - 1e-6f) {
            state->mode = DPC_MODE_MOTION;
            state->acquired = 1;
            state->phase = 1.0f;
            latch_hold(state, in);
            clear_history(state);
            state->settle_timer_s = 0.0f;
            state->prev_idle = idle;
            switched_to_motion = 1;
        } else if (state->getup_elapsed_s >= params->getup_deadline_seconds - 1e-6f) {
            state->mode = DPC_MODE_FAULT;
            state->getup_failed = 1;
        }
    }

    if (state->mode == DPC_MODE_MOTION && !switched_to_motion) {
        if (tilt > params->fall_tilt_rad ||
            in->virtual_leg_length_m > params->fall_leg_length_m) {
            state->fall_timer_s += dt;
        } else {
            state->fall_timer_s = 0.0f;
        }
        /* Small epsilon absorbs float accumulation so the timer fires on the
         * same tick as the double-precision reference. */
        if (state->fall_timer_s >= params->fall_hold_s - 1e-6f) {
            state->mode = DPC_MODE_GETUP;
            state->acquired = 0;
            state->getup_failed = 0;
            state->getup_elapsed_s = 0.0f;
            state->fall_timer_s = 0.0f;
            state->settle_timer_s = 0.0f;
            state->phase = 0.0f;
            clear_history(state);
            /* Prone training episodes latch the hold at the prone pose. */
            latch_hold(state, in);
            state->prev_idle = idle;
        } else {
            if (idle && !state->prev_idle) latch_hold(state, in);
            state->prev_idle = idle;
        }
    }

    /* ---- guided reference and phase ---- */
    if (state->mode == DPC_MODE_GETUP) {
        float t_ref = state->getup_elapsed_s + params->getup_reference_offset_s;
        float blend = smoothstep01(t_ref / params->getup_rise_seconds);
        float phase = 0.9f;
        if (params->getup_phase_seconds > 0.0f)
            phase = 0.9f * t_ref / params->getup_phase_seconds;
        if (phase > 0.9f) phase = 0.9f;
        if (phase < 0.0f) phase = 0.0f;
        state->phase = phase;
        reference_at(getup_reference, blend, state->leg_reference_rad);
    } else {
        for (i = 0; i < DPC_LEG_DIM; ++i)
            state->leg_reference_rad[i] = params->nominal_leg_q_rad[i];
        if (state->mode == DPC_MODE_MOTION) state->phase = 1.0f;
    }

    /* ---- observation and actor ---- */
    dpc_observe(params, in, state, state->leg_reference_rad, state->phase,
                (state->mode == DPC_MODE_GETUP) ? 1 : idle, out->obs);

    if (state->mode == DPC_MODE_MOTION) {
        dpc_actor_forward(motion_actor, out->obs, out->action);
    } else if (state->mode == DPC_MODE_GETUP) {
        dpc_actor_forward(getup_actor, out->obs, out->action);
    } else {
        for (i = 0; i < DPC_ACT_DIM; ++i) out->action[i] = 0.0f;
    }

    /* ---- decode and low-level targets ---- */
    out->leg_kp = params->rise_leg_kp;
    out->leg_kd = params->rise_leg_kd;
    out->wheel_kv = params->wheel_kv;
    out->wheel_torque_limit_nm = params->wheel_torque_limit_nm;

    if (state->mode == DPC_MODE_MOTION) {
        float desired[2];
        float common, previous_common, limited_common, differential;
        desired[0] = clampf(out->action[4] - out->action[5], -1.0f, 1.0f);
        desired[1] = clampf(out->action[4] + out->action[5], -1.0f, 1.0f);
        common = 0.5f * (desired[0] + desired[1]);
        previous_common = 0.5f * (state->applied_wheels[0] + state->applied_wheels[1]);
        if (params->wheel_slew_limit > 0.0f) {
            float delta = clampf(common - previous_common,
                                 -params->wheel_slew_limit, params->wheel_slew_limit);
            limited_common = previous_common + delta;
        } else {
            limited_common = common;
        }
        differential = 0.5f * (desired[1] - desired[0]);
        state->applied_wheels[0] = clampf(limited_common - differential, -1.0f, 1.0f);
        state->applied_wheels[1] = clampf(limited_common + differential, -1.0f, 1.0f);
        for (i = 0; i < DPC_LEG_DIM; ++i) {
            float target = params->nominal_leg_q_rad[i] +
                           params->leg_action_scale_rad * out->action[i];
            out->leg_target_rad[i] = clampf(target, params->leg_low_rad[i],
                                            params->leg_high_rad[i]);
        }
        out->leg_kp = params->leg_kp;
        out->leg_kd = params->leg_kd;
        out->leg_torque_limit_nm = params->leg_torque_limit_nm;
    } else if (state->mode == DPC_MODE_GETUP) {
        int high_gain = state->getup_elapsed_s < params->getup_rise_gain_s;
        for (i = 0; i < DPC_WHEEL_DIM; ++i)
            state->applied_wheels[i] = clampf(out->action[4 + i], -1.0f, 1.0f);
        for (i = 0; i < DPC_LEG_DIM; ++i) {
            float target = in->q_leg_rad[i] +
                           params->getup_leg_target_scale_rad * out->action[i];
            out->leg_target_rad[i] = clampf(target, params->leg_low_rad[i],
                                            params->leg_high_rad[i]);
        }
        out->leg_kp = high_gain ? params->rise_leg_kp : params->standing_leg_kp;
        out->leg_kd = high_gain ? params->rise_leg_kd : params->standing_leg_kd;
        out->leg_torque_limit_nm =
            (state->getup_elapsed_s < params->getup_peak_window_s)
                ? params->getup_peak_torque_limit_nm
                : params->getup_rated_torque_limit_nm;
    } else { /* FAULT: hold joints, stop wheels, normal limits */
        for (i = 0; i < DPC_LEG_DIM; ++i) out->leg_target_rad[i] = in->q_leg_rad[i];
        state->applied_wheels[0] = 0.0f;
        state->applied_wheels[1] = 0.0f;
        out->leg_kp = params->standing_leg_kp;
        out->leg_kd = params->standing_leg_kd;
        out->leg_torque_limit_nm = params->getup_rated_torque_limit_nm;
    }

    for (i = 0; i < DPC_WHEEL_DIM; ++i) {
        float target = state->applied_wheels[i] *
                       params->wheel_action_scale_rad_s *
                       params->wheel_action_sign[i];
        out->wheel_target_rad_s[i] = clampf(target,
                                            -params->wheel_speed_limit_rad_s,
                                            params->wheel_speed_limit_rad_s);
        out->applied_wheel_cmd[i] = state->applied_wheels[i];
        state->prev_action[4 + i] = out->action[4 + i];
    }
    for (i = 0; i < 4; ++i) state->prev_action[i] = out->action[i];

    out->mode = state->mode;
    out->acquired = state->acquired;
    out->getup_failed = state->getup_failed;
    out->phase = state->phase;
    for (i = 0; i < DPC_LEG_DIM; ++i) out->leg_reference_rad[i] = state->leg_reference_rad[i];
    out->tilt_rad = tilt;
    out->fall_timer_s = state->fall_timer_s;
    out->settle_timer_s = state->settle_timer_s;
    out->getup_elapsed_s = state->getup_elapsed_s;
}
