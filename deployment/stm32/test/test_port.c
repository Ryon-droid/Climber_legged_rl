/*
 * Host test for the CHASSIS port layer. Feeds a synthetic standing pose and
 * checks: calibration, enable guard, command ramp, watchdog, torque/current
 * limits and the telemetry snapshot. No hardware and no ARM toolchain needed.
 */
#include <math.h>
#include <stdio.h>

#include "chassis_task.h"
#include "IMU_task.h"
#include "rl_controller_task.h"

Chassis_s CHASSIS;
volatile ImuDebug_s g_imu_debug;

static Imu_t s_imu;
static uint32_t s_now_ms;
static int s_failures;

#define CHECK(cond, msg)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            printf("FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__);          \
            ++s_failures;                                                   \
        }                                                                   \
    } while (0)

static void tick(void) {
    ++s_now_ms;
    rl_controller_1khz(s_now_ms);
}

static void set_standing_pose(void) {
    int i;
    for (i = 0; i < 2; ++i) {
        CHASSIS.fdb.leg[i].joint.Phi1 = 3.144f;
        CHASSIS.fdb.leg[i].joint.Phi4 = 0.0f;
        CHASSIS.fdb.leg[i].joint.dPhi1 = 0.0f;
        CHASSIS.fdb.leg[i].joint.dPhi4 = 0.0f;
        CHASSIS.fdb.leg[i].rod.L0 = 0.135f;
        CHASSIS.fdb.leg[i].rod.Phi0 = 1.5707963f;
    }
    CHASSIS.fdb.body.pitch = 0.0f;
}

static int outputs_within_limits(void) {
    int i;
    for (i = 0; i < 4; ++i) {
        const float t = CHASSIS.joint_motor[i].set.tor;
        if (!isfinite(t) || fabsf(t) > 35.001f) return 0;
    }
    for (i = 0; i < 2; ++i) {
        const float c = CHASSIS.wheel_motor[i].set.curr;
        if (!isfinite(c) || fabsf(c) > 16384.001f) return 0;
    }
    return 1;
}

int main(void) {
    const dpc_output_t *out;
    rl_debug_t dbg;
    int i, k;

    CHASSIS.imu = &s_imu;
    /* Standing mount rotation: policy frame R = I. */
    s_imu.angle[0] = 0.0f;
    s_imu.angle[1] = 1.181927f;
    s_imu.angle[2] = 0.0f;
    g_imu_debug.ready = 1u;
    g_imu_debug.valid_attitude = 1u;
    for (i = 0; i < 4; ++i) {
        CHASSIS.joint_motor[i].offline = 0u;
        CHASSIS.joint_motor[i].set.tor = 0.0f;
    }
    for (i = 0; i < 2; ++i) {
        CHASSIS.wheel_motor[i].offline = 0u;
        CHASSIS.wheel_motor[i].fdb.vel = 0.0f;
        CHASSIS.wheel_motor[i].set.curr = 0.0f;
    }
    set_standing_pose();

    rl_controller_init();

    /* Enable must refuse before the encoder offset is captured. */
    CHECK(rl_controller_enable() == -2, "enable should reject uncalibrated q");
    rl_controller_get_debug(&dbg);
    CHECK(dbg.fault == RL_FAULT_NOT_CALIBRATED, "fault code after enable refusal");

    CHECK(rl_controller_calibrate_standing() == 0, "calibrate_standing");
    CHECK(rl_controller_enable() == 0, "enable after calibration");
    CHECK(rl_controller_state() == RL_STATE_RUNNING, "state RUNNING");

    /* First 100 Hz frame: q must be exactly nominal at the captured pose. */
    tick();
    rl_controller_get_debug(&dbg);
    for (i = 0; i < 4; ++i) {
        CHECK(fabsf(dbg.q_measured_rad[i] -
                    dpc_default_params.nominal_leg_q_rad[i]) < 1e-4f,
              "q equals nominal after calibration");
    }
    out = rl_controller_output();
    CHECK(out != 0, "output available");
    CHECK(out != 0 && fabsf(out->tilt_rad) < 0.02f, "zero tilt at standing");
    CHECK(out != 0 && fabsf(out->obs[34]) < 0.1f, "hip height observation");
    CHECK(out != 0 && out->mode == 0, "MOTION at standing");

    /* Command ramp: a 1 m/s step must not reach the policy in one 100 Hz
     * frame (10 ms x 0.5 m/s^2 = 0.005 m/s, obs 6 is 2x the command). */
    rl_controller_set_command(1.0f, 0.0f);
    for (k = 0; k < 10; ++k) tick();
    out = rl_controller_output();
    CHECK(out != 0 && out->obs[6] < 0.02f, "ramp blocks the first-frame step");
    for (k = 0; k < 999; ++k) {
        tick();
        CHECK(outputs_within_limits(), "outputs within limits");
    }
    out = rl_controller_output();
    CHECK(out != 0 && out->obs[6] > 0.9f, "ramp reaches the target after 1 s");

    /* Bench torque scale: 20% caps the joint torque at 7 Nm. */
    rl_controller_set_torque_scale(0.2f);
    for (k = 0; k < 20; ++k) tick();
    for (i = 0; i < 4; ++i) {
        CHECK(fabsf(CHASSIS.joint_motor[i].set.tor) <= 7.001f,
              "bench torque scale caps joint torque");
    }
    for (i = 0; i < 2; ++i) {
        CHECK(fabsf(CHASSIS.wheel_motor[i].set.curr) <= 3277.0f,
              "bench torque scale caps wheel current");
    }
    rl_controller_set_torque_scale(1.0f);

    /* Watchdog: a gap over 50 ms latches FAULT and zeroes the outputs. */
    s_now_ms += 100u;
    rl_controller_1khz(s_now_ms);
    rl_controller_get_debug(&dbg);
    CHECK(dbg.state == RL_STATE_FAULT, "watchdog state FAULT");
    CHECK(dbg.fault == RL_FAULT_WATCHDOG, "watchdog fault code");
    CHECK(CHASSIS.joint_motor[0].set.tor == 0.0f, "watchdog zeroes joint torque");
    CHECK(CHASSIS.wheel_motor[0].set.curr == 0.0f, "watchdog zeroes wheel current");

    rl_controller_disable();
    CHECK(rl_controller_state() == RL_STATE_DISABLED, "disable state");

    /* Sensor fault: valid attitude disappears while RUNNING. */
    CHECK(rl_controller_enable() == 0, "re-enable before sensor test");
    g_imu_debug.valid_attitude = 0u;
    tick();
    rl_controller_get_debug(&dbg);
    CHECK(dbg.state == RL_STATE_FAULT, "sensor fault state");
    CHECK(dbg.fault == RL_FAULT_SENSOR, "sensor fault code");
    g_imu_debug.valid_attitude = 1u;

    if (s_failures == 0) {
        printf("PASS: port host test\n");
        return 0;
    }
    printf("%d failure(s)\n", s_failures);
    return 1;
}
