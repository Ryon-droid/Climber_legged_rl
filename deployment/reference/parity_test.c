/*
 * Host tests for the dual-policy reference controller.
 *
 *   ./parity_test parity_vectors.txt
 *
 * 1. Actor parity: C forward vs the exported SB3/numpy actions (< 1e-5).
 * 2. Observation frame: standing quaternion gives policy-frame gravity -Z.
 * 3. Fall detection: 0.3 s prone enters GETUP and clears dims 18-23.
 * 4. Hold re-latch: entering GETUP zeroes the hold error.
 * 5. Hand-off: 1.0 s upright + 135 mm settles into MOTION.
 * 6. Deadline: prone past 10 s raises getup_failed and enters FAULT.
 * 7. MOTION common-mode slew <= 0.05; GETUP wheels are not slew-limited.
 */
#include "generated/deployment_assets.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

#define CHECK(cond, ...)                                            \
    do {                                                            \
        if (!(cond)) {                                              \
            printf("FAIL %s:%d ", __FILE__, __LINE__);              \
            printf(__VA_ARGS__);                                    \
            printf("\n");                                           \
            failures++;                                             \
        }                                                           \
    } while (0)

static int near(float a, float b, float tol) { return fabsf(a - b) <= tol; }

static void mat_mul(const float a[3][3], const float b[3][3], float out[3][3]) {
    int i, j, k;
    for (i = 0; i < 3; ++i)
        for (j = 0; j < 3; ++j) {
            float s = 0.0f;
            for (k = 0; k < 3; ++k) s += a[i][k] * b[k][j];
            out[i][j] = s;
        }
}

static void rot_to_quat(const float r[3][3], float q[4]) {
    float trace = r[0][0] + r[1][1] + r[2][2];
    float s;
    if (trace > 0.0f) {
        s = sqrtf(trace + 1.0f) * 2.0f;
        q[0] = 0.25f * s;
        q[1] = (r[2][1] - r[1][2]) / s;
        q[2] = (r[0][2] - r[2][0]) / s;
        q[3] = (r[1][0] - r[0][1]) / s;
    } else if (r[0][0] > r[1][1] && r[0][0] > r[2][2]) {
        s = sqrtf(1.0f + r[0][0] - r[1][1] - r[2][2]) * 2.0f;
        q[0] = (r[2][1] - r[1][2]) / s;
        q[1] = 0.25f * s;
        q[2] = (r[0][1] + r[1][0]) / s;
        q[3] = (r[0][2] + r[2][0]) / s;
    } else if (r[1][1] > r[2][2]) {
        s = sqrtf(1.0f + r[1][1] - r[0][0] - r[2][2]) * 2.0f;
        q[0] = (r[0][2] - r[2][0]) / s;
        q[1] = (r[0][1] + r[1][0]) / s;
        q[2] = 0.25f * s;
        q[3] = (r[1][2] + r[2][1]) / s;
    } else {
        s = sqrtf(1.0f + r[2][2] - r[0][0] - r[1][1]) * 2.0f;
        q[0] = (r[1][0] - r[0][1]) / s;
        q[1] = (r[0][2] + r[2][0]) / s;
        q[2] = (r[1][2] + r[2][1]) / s;
        q[3] = 0.25f * s;
    }
    {
        float n = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
        int i;
        for (i = 0; i < 4; ++i) q[i] /= n;
    }
}

static void level_quat(const dpc_params_t *p, float q[4]) {
    float rb[3][3];
    int i, j;
    for (i = 0; i < 3; ++i)
        for (j = 0; j < 3; ++j) rb[i][j] = p->chassis_axes[j][i];
    rot_to_quat(rb, q);
}

static void tilted_quat(const dpc_params_t *p, float q[4]) {
    /* World rotation pi about x, composed with the standing base orientation. */
    float world[3][3] = {{1, 0, 0}, {0, -1, 0}, {0, 0, -1}};
    float ct[3][3], rb[3][3];
    int i, j;
    for (i = 0; i < 3; ++i)
        for (j = 0; j < 3; ++j) ct[i][j] = p->chassis_axes[j][i];
    mat_mul(world, ct, rb);
    rot_to_quat(rb, q);
}

static dpc_input_t base_input(const dpc_params_t *p, int prone) {
    dpc_input_t in;
    int i;
    memset(&in, 0, sizeof(in));
    if (prone) tilted_quat(p, in.quat_wxyz);
    else level_quat(p, in.quat_wxyz);
    for (i = 0; i < DPC_LEG_DIM; ++i) in.q_leg_rad[i] = p->nominal_leg_q_rad[i];
    in.hip_height_m = p->target_hip_height_m;
    in.virtual_leg_length_m = p->target_leg_length_m;
    in.heading_rad = 0.0f;
    return in;
}

static void actor_parity(const char *path) {
    FILE *file = fopen(path, "r");
    char tag;
    int count_m = 0, count_g = 0;
    float err_m = 0.0f, err_g = 0.0f;
    if (file == NULL) {
        printf("FAIL cannot open %s\n", path);
        failures++;
        return;
    }
    while (1) {
        float obs[DPC_OBS_DIM];
        float expected[DPC_ACT_DIM];
        float actual[DPC_ACT_DIM];
        int i;
        if (fscanf(file, " %c", &tag) != 1) break;
        for (i = 0; i < DPC_OBS_DIM; ++i) {
            if (fscanf(file, "%f", &obs[i]) != 1) break;
        }
        for (i = 0; i < DPC_ACT_DIM; ++i) {
            if (fscanf(file, "%f", &expected[i]) != 1) break;
        }
        if (tag == 'm') {
            int j;
            dpc_actor_forward(&dpc_motion_actor, obs, actual);
            for (j = 0; j < DPC_ACT_DIM; ++j) {
                float e = fabsf(actual[j] - expected[j]);
                if (e > err_m) err_m = e;
            }
            count_m++;
        } else if (tag == 'g') {
            int j;
            dpc_actor_forward(&dpc_getup_actor, obs, actual);
            for (j = 0; j < DPC_ACT_DIM; ++j) {
                float e = fabsf(actual[j] - expected[j]);
                if (e > err_g) err_g = e;
            }
            count_g++;
        }
    }
    fclose(file);
    printf("actor parity: motion n=%d max=%.3e, getup n=%d max=%.3e\n",
           count_m, err_m, count_g, err_g);
    CHECK(count_m > 0 && count_g > 0, "no parity vectors parsed");
    CHECK(err_m < 1e-5f, "motion actor parity %.3e", err_m);
    CHECK(err_g < 1e-5f, "getup actor parity %.3e", err_g);
}

static void test_observation_frame(const dpc_params_t *p) {
    dpc_input_t in = base_input(p, 0);
    dpc_state_t st;
    dpc_output_t out;
    int i;
    dpc_init(&st, p, &in);
    dpc_step(&dpc_motion_actor, &dpc_getup_actor, &dpc_getup_reference, p, &in, &st, &out);
    CHECK(out.mode == DPC_MODE_MOTION, "expected MOTION");
    CHECK(near(out.obs[5], -1.0f, 1e-5f), "gravity z %.6f", out.obs[5]);
    CHECK(near(out.obs[3], 0.0f, 1e-5f) && near(out.obs[4], 0.0f, 1e-5f),
          "gravity xy %.6f %.6f", out.obs[3], out.obs[4]);
    for (i = 0; i < DPC_LEG_DIM; ++i)
        CHECK(near(out.obs[8 + i], 0.0f, 1e-6f), "leg error %d", i);
    for (i = 0; i < 4; ++i)
        CHECK(near(out.obs[24 + i], 0.0f, 1e-6f), "hold error %d", i);
    CHECK(near(out.obs[30], 0.0f, 1e-6f) && near(out.obs[35], 1.0f, 1e-6f),
          "MOTION get-up slots");
}

static void test_fall_and_relatch(const dpc_params_t *p) {
    dpc_input_t in = base_input(p, 0);
    dpc_state_t st;
    dpc_output_t out;
    int step, entered = -1;
    in.position_xy_m[0] = 1.0f;
    in.position_xy_m[1] = 2.0f;
    in.heading_rad = 0.7f;
    dpc_init(&st, p, &in);
    in.position_xy_m[0] = 1.3f;
    in.position_xy_m[1] = 2.2f;
    in.heading_rad = 0.9f;
    dpc_step(&dpc_motion_actor, &dpc_getup_actor, &dpc_getup_reference, p, &in, &st, &out);
    CHECK(fabsf(out.obs[24]) + fabsf(out.obs[25]) > 0.5f,
          "hold error should be visible while displaced");

    for (step = 0; step < 200; ++step) {
        in = base_input(p, 1);
        in.position_xy_m[0] = 1.3f;
        in.position_xy_m[1] = 2.2f;
        in.heading_rad = 0.9f;
        dpc_step(&dpc_motion_actor, &dpc_getup_actor, &dpc_getup_reference, p, &in, &st, &out);
        if (out.mode == DPC_MODE_GETUP) {
            entered = step;
            break;
        }
    }
    CHECK(entered == 29, "fall detection entered at step %d, expected 29", entered);
    if (entered == 29) {
        int i;
        for (i = 0; i < 6; ++i)
            CHECK(near(out.obs[18 + i], 0.0f, 1e-7f), "history slot %d not cleared", 18 + i);
        CHECK(near(out.obs[24], 0.0f, 1e-6f) && near(out.obs[25], 0.0f, 1e-6f),
              "hold not re-latched: %.6f %.6f", out.obs[24], out.obs[25]);
        CHECK(near(out.obs[30],
                   dpc_getup_reference.leg_q[0] - p->nominal_leg_q_rad[0], 1e-4f),
              "GETUP reference slot %.6f", out.obs[30]);
        CHECK(near(out.obs[35], 0.0f, 1e-6f), "GETUP phase should start at 0");
    }
}

static void test_settle_handoff(const dpc_params_t *p) {
    dpc_input_t in = base_input(p, 1);
    dpc_state_t st;
    dpc_output_t out;
    int i;
    dpc_init(&st, p, &in);
    for (i = 0; i < 40; ++i)
        dpc_step(&dpc_motion_actor, &dpc_getup_actor, &dpc_getup_reference, p, &in, &st, &out);
    CHECK(out.mode == DPC_MODE_GETUP, "expected GETUP before settle");

    in = base_input(p, 0);
    for (i = 0; i < 150; ++i)
        dpc_step(&dpc_motion_actor, &dpc_getup_actor, &dpc_getup_reference, p, &in, &st, &out);
    CHECK(out.mode == DPC_MODE_MOTION, "settle did not hand off: mode %d", out.mode);
    CHECK(out.acquired == 1, "hand-off did not acquire standing control");
    CHECK(near(out.phase, 1.0f, 1e-6f), "hand-off phase %.3f", out.phase);
    CHECK(out.getup_failed == 0, "unexpected getup failure");
    CHECK(near(out.obs[24], 0.0f, 1e-5f) && near(out.obs[25], 0.0f, 1e-5f),
          "hold not re-latched at hand-off");
}

static void test_deadline(const dpc_params_t *p) {
    dpc_input_t in = base_input(p, 1);
    dpc_state_t st;
    dpc_output_t out;
    int i;
    dpc_init(&st, p, &in);
    in.virtual_leg_length_m = 0.35f;
    for (i = 0; i < 40; ++i)
        dpc_step(&dpc_motion_actor, &dpc_getup_actor, &dpc_getup_reference, p, &in, &st, &out);
    CHECK(out.mode == DPC_MODE_GETUP, "expected GETUP");
    for (i = 0; i < 1200; ++i)
        dpc_step(&dpc_motion_actor, &dpc_getup_actor, &dpc_getup_reference, p, &in, &st, &out);
    CHECK(out.mode == DPC_MODE_FAULT, "deadline did not fault: mode %d", out.mode);
    CHECK(out.getup_failed == 1, "getup_failed not raised");
    CHECK(near(out.wheel_target_rad_s[0], 0.0f, 1e-6f) &&
          near(out.wheel_target_rad_s[1], 0.0f, 1e-6f), "FAULT wheels not zeroed");
}

static void test_slew(const dpc_params_t *p) {
    dpc_input_t in = base_input(p, 0);
    dpc_state_t st;
    dpc_output_t out;
    float previous = 0.0f;
    int i;
    dpc_init(&st, p, &in);
    for (i = 0; i < 40; ++i) {
        in.cmd_forward_m_s = (i % 2 == 0) ? 0.3f : -0.3f;
        in.cmd_yaw_rad_s = (i % 2 == 0) ? 0.0f : 0.2f;
        dpc_step(&dpc_motion_actor, &dpc_getup_actor, &dpc_getup_reference, p, &in, &st, &out);
        {
            float common = 0.5f * (out.applied_wheel_cmd[0] + out.applied_wheel_cmd[1]);
            CHECK(fabsf(common - previous) <= p->wheel_slew_limit + 1e-5f,
                  "MOTION common-mode jump %.6f", common - previous);
            previous = common;
        }
    }
}

static void test_getup_wheels_not_slewed(const dpc_params_t *p) {
    dpc_input_t in = base_input(p, 1);
    dpc_state_t st;
    dpc_output_t out;
    int i;
    dpc_init(&st, p, &in);
    for (i = 0; i < 40; ++i)
        dpc_step(&dpc_motion_actor, &dpc_getup_actor, &dpc_getup_reference, p, &in, &st, &out);
    CHECK(out.mode == DPC_MODE_GETUP, "expected GETUP");
    CHECK(near(out.applied_wheel_cmd[0], out.action[4], 1e-7f) &&
          near(out.applied_wheel_cmd[1], out.action[5], 1e-7f),
          "GETUP wheels must bypass the slew limiter");
}

static void test_reference_table(const dpc_params_t *p) {
    const dpc_reference_t *ref = &dpc_getup_reference;
    int i;
    CHECK(ref->count > 1, "empty reference table");
    CHECK(near(ref->progress[0], 0.0f, 1e-6f), "reference must start at 0");
    CHECK(near(ref->progress[ref->count - 1], 1.0f, 1e-6f), "reference must end at 1");
    for (i = 1; i < ref->count; ++i)
        CHECK(ref->progress[i] >= ref->progress[i - 1], "reference progress not monotonic");
    for (i = 0; i < DPC_LEG_DIM; ++i)
        CHECK(near(ref->leg_q[(ref->count - 1) * DPC_LEG_DIM + i],
                   p->nominal_leg_q_rad[i], 1e-5f),
              "reference endpoint %d is not nominal", i);
}

int main(int argc, char **argv) {
    const dpc_params_t p = dpc_default_params;
    if (argc < 2) {
        printf("usage: %s parity_vectors.txt\n", argv[0]);
        return 2;
    }
    printf("%s\n", dpc_assets_provenance);
    actor_parity(argv[1]);
    test_observation_frame(&p);
    test_fall_and_relatch(&p);
    test_settle_handoff(&p);
    test_deadline(&p);
    test_slew(&p);
    test_getup_wheels_not_slewed(&p);
    test_reference_table(&p);
    if (failures == 0) {
        printf("ALL CHECKS PASSED\n");
        return 0;
    }
    printf("%d CHECK(S) FAILED\n", failures);
    return 1;
}
