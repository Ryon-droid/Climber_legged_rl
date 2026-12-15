#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "climber_controller.hpp"
#include "climber_hooks.hpp"
#include "climber_math_core.hpp"
#include "climber_params.hpp"
#include "climber_rl_policy.hpp"
#include "golden_mujoco_vectors.hpp"

extern "C" {
#if CLIMBER_CUBEAI_ENABLE_STABLE
#include "stable.h"
#include "stable_data.h"
#endif
#if CLIMBER_CUBEAI_ENABLE_SPIN
#include "spin.h"
#include "spin_data.h"
#endif
#if CLIMBER_CUBEAI_ENABLE_JUMP
#include "jump.h"
#include "jump_data.h"
#endif
#if CLIMBER_CUBEAI_ENABLE_UPSTAIRS
#include "upstairs.h"
#include "upstairs_data.h"
#endif
}

using namespace climber_deploy;
using namespace climber_deploy_test;

namespace {

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::printf("CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);                 \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                                      \
    do {                                                                                           \
        const float va = static_cast<float>(a);                                                    \
        const float vb = static_cast<float>(b);                                                    \
        const float diff = std::fabs(va - vb);                                                     \
        if (diff > static_cast<float>(tol)) {                                                      \
            std::printf("CHECK_NEAR FAILED at %s:%d: |%g - %g| = %g > %g\n",                       \
                        __FILE__, __LINE__, va, vb, diff, static_cast<float>(tol));                \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

// ==================== Mock CubeAI C Runtime ====================
struct MockModelState {
    int dummy_net = 1;
    ai_u8 obs_buf[kObsSize * sizeof(float)]{};
    ai_u8 hist_buf[kObsHistorySize * sizeof(float)]{};
    ai_u8 out_buf[kActionSize * sizeof(float)]{};
    ai_buffer in_bufs[2]{};
    ai_buffer out_bufs[1]{};
    float fill_action = 0.0f;
    bool inject_error = false;
    uint32_t run_count = 0U;
};

#define DEFINE_MOCK_CUBEAI(LOWER, FILL_VAL)                                                        \
    MockModelState g_mock_##LOWER{1, {}, {}, {}, {}, {}, FILL_VAL, false, 0U};                     \
    extern "C" ai_error ai_##LOWER##_create_and_init(                                              \
        ai_handle* net, const ai_handle act[], const ai_handle w) {                                \
        (void)act;                                                                                 \
        (void)w;                                                                                   \
        *net = &g_mock_##LOWER.dummy_net;                                                          \
        g_mock_##LOWER.in_bufs[0] = {g_mock_##LOWER.obs_buf, kObsSize * sizeof(float)};            \
        g_mock_##LOWER.in_bufs[1] = {g_mock_##LOWER.hist_buf, kObsHistorySize * sizeof(float)};    \
        g_mock_##LOWER.out_bufs[0] = {g_mock_##LOWER.out_buf, kActionSize * sizeof(float)};        \
        return {AI_ERROR_NONE, 0};                                                                 \
    }                                                                                              \
    extern "C" ai_buffer* ai_##LOWER##_inputs_get(ai_handle net, ai_u16* count) {                  \
        (void)net;                                                                                 \
        *count = 2;                                                                                \
        return g_mock_##LOWER.in_bufs;                                                             \
    }                                                                                              \
    extern "C" ai_buffer* ai_##LOWER##_outputs_get(ai_handle net, ai_u16* count) {                 \
        (void)net;                                                                                 \
        *count = 1;                                                                                \
        return g_mock_##LOWER.out_bufs;                                                            \
    }                                                                                              \
    extern "C" ai_i32 ai_##LOWER##_run(ai_handle net, ai_buffer* inputs, ai_buffer* outputs) {     \
        (void)net;                                                                                 \
        (void)inputs;                                                                              \
        g_mock_##LOWER.run_count++;                                                                \
        if (g_mock_##LOWER.inject_error) {                                                         \
            return 0;                                                                              \
        }                                                                                          \
        auto* out = AI_BUFFER_DATA(&outputs[0], ai_float);                                         \
        for (size_t i = 0; i < kActionSize; ++i) {                                                 \
            out[i] = g_mock_##LOWER.fill_action + 0.01f * static_cast<float>(i);                   \
        }                                                                                          \
        return 1;                                                                                  \
    }                                                                                              \
    extern "C" ai_error ai_##LOWER##_get_error(ai_handle net) {                                    \
        (void)net;                                                                                 \
        return {AI_ERROR_INIT_FAILED, 42};                                                         \
    }

#if CLIMBER_CUBEAI_ENABLE_STABLE
DEFINE_MOCK_CUBEAI(stable, 0.10f)
#endif
#if CLIMBER_CUBEAI_ENABLE_SPIN
DEFINE_MOCK_CUBEAI(spin, 0.20f)
#endif
#if CLIMBER_CUBEAI_ENABLE_JUMP
DEFINE_MOCK_CUBEAI(jump, 0.30f)
#endif
#if CLIMBER_CUBEAI_ENABLE_UPSTAIRS
DEFINE_MOCK_CUBEAI(upstairs, 0.40f)
#endif

// ==================== Test 1: MuJoCo Golden Vectors Parity ====================
void testGoldenMuJoCoParity() {
    const HardwareCalibration cal = HardwareCalibration::mujocoClosedDefault();
    const PolicyParams params = PolicyParamsTable::stableParams();
    MathCore math;

    float max_obs_err = 0.0f;
    float max_hist_err = 0.0f;
    float max_tau_err = 0.0f;
    float max_heat_err = 0.0f;

    for (size_t step = 0; step < kGoldenStepCount; ++step) {
        const GoldenStep& gs = kGoldenSteps[step];

        RawSensorInput raw{};
        raw.gyro_imu = gs.raw_gyro_cad;
        raw.quat_imu_wxyz = gs.raw_quat_cad_wxyz;
        raw.raw_q_policy_order = gs.raw_q;
        raw.raw_qd_policy_order = gs.raw_qd;
        raw.imu_online = true;
        math.updateSensors(raw, cal);

        CommandInput cmd{};
        cmd.vx = gs.cmd_vx;
        cmd.yaw_rate = gs.cmd_yaw;
        cmd.height = gs.cmd_height;
        cmd.mode = ChassisMode::Stable;

        std::array<float, kObsSize> obs{};
        math.buildObservation(cmd, params, obs);
        math.updateObservationHistory(obs);

        for (size_t i = 0; i < kObsSize; ++i) {
            const float err = std::fabs(obs[i] - gs.expected_obs[i]);
            if (err > max_obs_err) max_obs_err = err;
            CHECK_NEAR(obs[i], gs.expected_obs[i], 1.0e-5f);
        }

        const auto& hist = math.observationHistory();
        for (size_t i = 0; i < kObsHistorySize; ++i) {
            const float err = std::fabs(hist[i] - gs.expected_obs_history[i]);
            if (err > max_hist_err) max_hist_err = err;
            CHECK_NEAR(hist[i], gs.expected_obs_history[i], 1.0e-5f);
        }

        math.commitPolicyAction(gs.expected_action);

        std::array<float, kDofCount> tau{};
        for (size_t sub = 0; sub < kGoldenSubsteps; ++sub) {
            math.updateSensorsDirect(
                math.angVelChassis(),
                math.projectedGravityChassis(),
                gs.sub_q_policy[sub],
                gs.sub_qd_policy[sub]);
            math.computePolicyTorques(gs.expected_action, params, kGoldenSimDt, true, tau);
        }

        for (size_t i = 0; i < kDofCount; ++i) {
            const float err = std::fabs(tau[i] - gs.expected_last_tau_policy[i]);
            if (err > max_tau_err) max_tau_err = err;
            CHECK_NEAR(tau[i], gs.expected_last_tau_policy[i], 5.0e-5f);
        }
        for (size_t i = 0; i < kLegDofCount; ++i) {
            const float err = std::fabs(math.legHeat()[i] - gs.expected_end_heat[i]);
            if (err > max_heat_err) max_heat_err = err;
            CHECK_NEAR(math.legHeat()[i], gs.expected_end_heat[i], 1.0e-5f);
        }
    }

    std::printf(
        "[PASS] testGoldenMuJoCoParity (%zu steps x %zu substeps): max_obs_err=%.2e, max_hist_err=%.2e, max_tau_err=%.2e, max_heat_err=%.2e\n",
        kGoldenStepCount, kGoldenSubsteps, max_obs_err, max_hist_err, max_tau_err, max_heat_err);
}

// ==================== Test 2: Quaternion & IMU Rotation ====================
void testQuaternionAndRotation() {
    // Identity quat -> [0, 0, -1]
    auto g0 = MathCore::computeProjectedGravity({1.0f, 0.0f, 0.0f, 0.0f});
    CHECK_NEAR(g0[0], 0.0f, 1e-6f);
    CHECK_NEAR(g0[1], 0.0f, 1e-6f);
    CHECK_NEAR(g0[2], -1.0f, 1e-6f);

    // Unnormalized quat -> still normalized
    auto g1 = MathCore::computeProjectedGravity({3.0f, 0.0f, 0.0f, 0.0f});
    CHECK_NEAR(g1[2], -1.0f, 1e-6f);

    // +90 deg pitch around +Y (nose down): gravity points along +X
    const float s45 = std::sqrt(0.5f);
    auto gp = MathCore::computeProjectedGravity({s45, 0.0f, s45, 0.0f});
    CHECK_NEAR(gp[0], 1.0f, 1e-5f);
    CHECK_NEAR(gp[1], 0.0f, 1e-5f);
    CHECK_NEAR(gp[2], 0.0f, 1e-5f);

    // +90 deg roll around +X (left side up): gravity points along -Y
    auto gr = MathCore::computeProjectedGravity({s45, s45, 0.0f, 0.0f});
    CHECK_NEAR(gr[0], 0.0f, 1e-5f);
    CHECK_NEAR(gr[1], -1.0f, 1e-5f);
    CHECK_NEAR(gr[2], 0.0f, 1e-5f);

    // Zero-norm defensive fallback
    auto gz = MathCore::computeProjectedGravity({0.0f, 0.0f, 0.0f, 0.0f});
    CHECK_NEAR(gz[2], -1.0f, 1e-6f);

    std::printf("[PASS] testQuaternionAndRotation\n");
}

// ==================== Test 3: Thermal Limiter & Overspeed ====================
void testThermalLimiter() {
    ThermalPeakTorqueLimiter lim;
    lim.configure(20.0f, 40.0f, 0.6f, 2.4f, 15.0f, 0.15f);

    // Safe bring-up mode clamps at rated 20 Nm
    std::array<float, 4> in_tau{35.0f, -35.0f, 25.0f, -10.0f};
    std::array<float, 4> vel{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> out{};
    lim.apply(in_tau, vel, 0.002f, false, out);
    CHECK_NEAR(out[0], 20.0f, 1e-5f);
    CHECK_NEAR(out[1], -20.0f, 1e-5f);
    CHECK_NEAR(out[2], 20.0f, 1e-5f);
    CHECK_NEAR(out[3], -10.0f, 1e-5f);

    // Peak burst mode allows 40 Nm initially then derates to 20 Nm after sustained burst
    lim.reset();
    lim.apply({40.0f, -40.0f, 10.0f, 0.0f}, vel, 0.002f, true, out);
    CHECK_NEAR(out[0], 40.0f, 1e-5f);
    CHECK_NEAR(out[1], -40.0f, 1e-5f);

    for (int i = 0; i < 400; ++i) {
        lim.apply({40.0f, 0.0f, 0.0f, 0.0f}, vel, 0.002f, true, out);
    }
    CHECK(lim.heat()[0] > 0.90f && lim.heat()[0] < 1.0f);
    CHECK(out[0] < 25.0f);
    for (int i = 0; i < 800; ++i) {
        lim.apply({40.0f, 0.0f, 0.0f, 0.0f}, vel, 0.002f, true, out);
    }
    CHECK(out[0] >= 20.0f && out[0] < 21.5f);

    // Overspeed protection zeroes torque pushing in velocity direction
    lim.reset();
    lim.apply({15.0f, -15.0f, 15.0f, -15.0f}, {16.0f, 16.0f, -16.0f, -16.0f}, 0.002f, true, out);
    CHECK_NEAR(out[0], 0.0f, 1e-6f);
    CHECK_NEAR(out[1], -15.0f, 1e-6f);
    CHECK_NEAR(out[2], 15.0f, 1e-6f);
    CHECK_NEAR(out[3], 0.0f, 1e-6f);

    std::printf("[PASS] testThermalLimiter\n");
}

// ==================== Test 4: Dual-Rate Cadence & Multi-Model ====================
void testCadenceAndModels() {
    auto& backend = CubeAiRlPolicy::getInstance();
    CHECK(backend.init());
    CHECK(backend.hasModel(ModelId::Stable));

    ClimberController ctrl;
    CHECK(ctrl.init(&backend, HardwareCalibration::identity(), SafetyConfig::safeBringup()));

    RawSensorInput raw{};
    raw.quat_imu_wxyz = {1.0f, 0.0f, 0.0f, 0.0f};
    raw.raw_q_policy_order = {kNominalQ1, kNominalQ4, 0.0f, kNominalQ1, kNominalQ4, 0.0f};
    raw.imu_online = true;

    CommandInput cmd{};
    cmd.mode = ChassisMode::Stable;
    cmd.height = 0.16f;

    g_mock_stable.run_count = 0U;
    uint32_t t = 0U;
    for (int tick = 0; tick < 12; ++tick) {
        raw.sensor_timestamp_ms = t;
        const ControlOutput out = ctrl.step500Hz(t, raw, cmd);
        CHECK(out.fault_flags == kFaultNone);
        CHECK(out.active_model == ModelId::Stable);
        CHECK(!out.model_fallback);
        const bool expected_infer = (tick % 5 == 0);
        CHECK(out.ran_inference == expected_infer);
        CHECK_NEAR(out.actions[0], 0.10f, 1e-5f);
        t += 2U;
    }
    CHECK(g_mock_stable.run_count == 3U);

    // Switch to Spin: must immediately trigger inference on first tick (tick 0 of new mode)
    cmd.mode = ChassisMode::Spin;
    raw.sensor_timestamp_ms = t;
    const ControlOutput spin_out = ctrl.step500Hz(t, raw, cmd);
    CHECK(spin_out.ran_inference);
#if CLIMBER_CUBEAI_ENABLE_SPIN
    CHECK(spin_out.active_model == ModelId::Spin);
    CHECK(!spin_out.model_fallback);
    CHECK_NEAR(spin_out.actions[0], 0.20f, 1e-5f);
#else
    CHECK(spin_out.active_model == ModelId::Stable);
    CHECK(spin_out.model_fallback);
    CHECK_NEAR(spin_out.actions[0], 0.10f, 1e-5f);
#endif

#if CLIMBER_CUBEAI_ENABLE_JUMP && CLIMBER_CUBEAI_ENABLE_UPSTAIRS
    cmd.mode = ChassisMode::Jump;
    t += 2U;
    raw.sensor_timestamp_ms = t;
    const ControlOutput jump_out = ctrl.step500Hz(t, raw, cmd);
    CHECK(jump_out.ran_inference);
    CHECK(jump_out.active_model == ModelId::Jump);
    CHECK(!jump_out.model_fallback);
    CHECK_NEAR(jump_out.actions[0], 0.30f, 1e-5f);

    cmd.mode = ChassisMode::Upstairs;
    t += 2U;
    raw.sensor_timestamp_ms = t;
    const ControlOutput up_out = ctrl.step500Hz(t, raw, cmd);
    CHECK(up_out.ran_inference);
    CHECK(up_out.active_model == ModelId::Upstairs);
    CHECK(!up_out.model_fallback);
    CHECK_NEAR(up_out.actions[0], 0.40f, 1e-5f);
#endif

    std::printf("[PASS] testCadenceAndModels\n");
}

// ==================== Test 5: Safety, Power, Recover FSM, CAN Map ====================
void testSafetyPowerRecoverCan() {
    auto& backend = CubeAiRlPolicy::getInstance();
    DefaultWheelPowerLimiter power_lim;
    DefaultRecoverFsm recover_fsm;

    HardwareCalibration cal = HardwareCalibration::identity();
    cal.motor_sign = {1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f};
    cal.dof_to_channel = {
        MotorChannel::kCanLeftFront,
        MotorChannel::kCanLeftRear,
        MotorChannel::kCanLeftWheel,
        MotorChannel::kCanRightFront,
        MotorChannel::kCanRightRear,
        MotorChannel::kCanRightWheel,
    };

    SafetyConfig safety = SafetyConfig::safeBringup();
    safety.max_tilt_deg = 40.0f;
    safety.sensor_timeout_ms = 20U;

    ClimberController ctrl;
    CHECK(ctrl.init(&backend, cal, safety, &power_lim, &recover_fsm));

    RawSensorInput raw{};
    raw.quat_imu_wxyz = {1.0f, 0.0f, 0.0f, 0.0f};
    raw.imu_online = true;
    raw.sensor_timestamp_ms = 100U;

    // 1. Power Limiter preserves leg torques & clamps wheels + scales vx
    CommandInput cmd{};
    cmd.mode = ChassisMode::Stable;
    cmd.vx = 2.0f;
    PowerTelemetry pwr{};
    pwr.telemetry_valid = true;
    pwr.buffer_energy_j = 10.0f;  // critical -> clamps wheel to min 1.5 Nm
    pwr.supercap_voltage_v = 24.0f;

    float test_vx = 2.0f;
    float test_yaw = 1.0f;
    power_lim.scaleCommand(pwr, test_vx, test_yaw);
    CHECK_NEAR(test_vx, 0.70f, 1e-5f);  // 2.0 * 0.35

    std::array<float, kDofCount> sample_torques{18.0f, -18.0f, 4.9f, 18.0f, -18.0f, -4.9f};
    power_lim.limitTorques(pwr, {}, sample_torques);
    CHECK_NEAR(sample_torques[DofIndex::kLeftWheel], 1.5f, 1e-5f);
    CHECK_NEAR(sample_torques[DofIndex::kRightWheel], -1.5f, 1e-5f);
    CHECK_NEAR(sample_torques[DofIndex::kLeftFront], 18.0f, 1e-5f);

    // 2. Tilt > 40 deg latches fault; only Stop + clearFaults clears it
    const float rad60 = 60.0f * kDegToRad;
    raw.quat_imu_wxyz = {std::cos(rad60 * 0.5f), 0.0f, std::sin(rad60 * 0.5f), 0.0f};
    ControlOutput o1 = ctrl.step500Hz(102U, raw, cmd, pwr);
    CHECK((o1.fault_flags & kFaultTiltExceeded) != 0U);
    CHECK(o1.torques_zeroed);
    for (float ct : o1.can_torques) {
        CHECK_NEAR(ct, 0.0f, 1e-6f);
    }

    // Upright again without Stop -> fault stays latched
    raw.quat_imu_wxyz = {1.0f, 0.0f, 0.0f, 0.0f};
    ControlOutput o2 = ctrl.step500Hz(104U, raw, cmd, pwr);
    CHECK((o2.fault_flags & kFaultTiltExceeded) != 0U);
    CHECK(o2.torques_zeroed);
    CHECK(!ctrl.clearFaults(ChassisMode::Stable));

    // Switch to Stop and clearFaults -> clears cleanly
    cmd.mode = ChassisMode::Stop;
    CHECK(ctrl.clearFaults(ChassisMode::Stop));
    ControlOutput o3 = ctrl.step500Hz(106U, raw, cmd, pwr);
    CHECK(o3.fault_flags == kFaultNone);

    // 3. Sensor timeout fault
    cmd.mode = ChassisMode::Stable;
    raw.sensor_timestamp_ms = 50U;
    ControlOutput o4 = ctrl.step500Hz(110U, raw, cmd, pwr);
    CHECK((o4.fault_flags & kFaultSensorTimeout) != 0U);
    CHECK(o4.torques_zeroed);
    CHECK(ctrl.clearFaults(ChassisMode::Stop));

    // 4. Motor offline fault
    raw.sensor_timestamp_ms = 112U;
    raw.motor_online[4] = false;
    ControlOutput o5 = ctrl.step500Hz(112U, raw, cmd, pwr);
    CHECK((o5.fault_flags & kFaultMotorOffline) != 0U);
    CHECK(o5.torques_zeroed);
    raw.motor_online[4] = true;
    CHECK(ctrl.clearFaults(ChassisMode::Stop));

    // 5. CubeAI inference error latches kFaultInference
    g_mock_stable.inject_error = true;
    raw.sensor_timestamp_ms = 114U;
    ControlOutput o6 = ctrl.step500Hz(114U, raw, cmd, pwr);
    CHECK((o6.fault_flags & kFaultInference) != 0U);
    CHECK(o6.torques_zeroed);
    g_mock_stable.inject_error = false;
    CHECK(ctrl.clearFaults(ChassisMode::Stop));

    // 6. CAN channel & sign mapping
    const std::array<float, kDofCount> pt{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const auto ct = MathCore::mapPolicyTorquesToCan(pt, cal);
    CHECK_NEAR(ct[MotorChannel::kCanLeftFront], 1.0f, 1e-6f);
    CHECK_NEAR(ct[MotorChannel::kCanLeftRear], 2.0f, 1e-6f);
    CHECK_NEAR(ct[MotorChannel::kCanLeftWheel], 3.0f, 1e-6f);
    CHECK_NEAR(ct[MotorChannel::kCanRightFront], -4.0f, 1e-6f);
    CHECK_NEAR(ct[MotorChannel::kCanRightRear], -5.0f, 1e-6f);
    CHECK_NEAR(ct[MotorChannel::kCanRightWheel], -6.0f, 1e-6f);

    // 7. 5-state DefaultRecoverFsm transitions
    recover_fsm.reset();
    std::array<float, kDofCount> rec_tau{};
    RecoverInput r_in{};
    r_in.now_ms = 0U;
    r_in.pitch_rad = 1.4f;
    recover_fsm.computeRecoverTorques(r_in, rec_tau);
    CHECK(recover_fsm.state() == RecoverState::PositiveSwing);

    r_in.now_ms = 700U;
    r_in.gyro_chassis = {0.0f, 0.0f, 0.0f};
    recover_fsm.computeRecoverTorques(r_in, rec_tau);
    CHECK(recover_fsm.state() == RecoverState::PositiveSecondSwing);

    r_in.now_ms = 900U;
    r_in.pitch_rad = 0.2f;
    recover_fsm.computeRecoverTorques(r_in, rec_tau);
    CHECK(recover_fsm.state() == RecoverState::FinalStand);
    CHECK(recover_fsm.isRecovered());

    r_in.now_ms = 1000U;
    r_in.pitch_rad = -1.4f;
    recover_fsm.computeRecoverTorques(r_in, rec_tau);
    CHECK(recover_fsm.state() == RecoverState::NegativeSwing);

    r_in.now_ms = 1700U;
    recover_fsm.computeRecoverTorques(r_in, rec_tau);
    CHECK(recover_fsm.state() == RecoverState::NegativeSecondSwing);

    r_in.now_ms = 1900U;
    r_in.pitch_rad = -0.1f;
    recover_fsm.computeRecoverTorques(r_in, rec_tau);
    CHECK(recover_fsm.state() == RecoverState::FinalStand);
    CHECK(recover_fsm.isRecovered());

    std::printf("[PASS] testSafetyPowerRecoverCan\n");
}

}  // namespace

int main() {
    testGoldenMuJoCoParity();
    testQuaternionAndRotation();
    testThermalLimiter();
    testCadenceAndModels();
    testSafetyPowerRecoverCan();
    std::printf("ALL TESTS PASSED\n");
    return 0;
}
