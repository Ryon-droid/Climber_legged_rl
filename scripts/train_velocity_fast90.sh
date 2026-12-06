#!/usr/bin/env bash
# Speed first, pushes second. Restart from the completed 0.6 m/s stage at
# 1.1 m/s with a larger wheel-action envelope (28 rad/s) so the common-mode
# command keeps headroom for balance. Speed stages use a narrow mass/COM
# randomization; push stages widen it before adding 40/70/90 N impulses.
set -euo pipefail
CLIMBER_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CLIMBER_PYTHON="${CLIMBER_PYTHON:-$HOME/.venvs/climber_rl_20261104/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "$CLIMBER_ROOT"

BASE="configs/robot/cad_balance_spring208_phase3d1_velocity_yaw_fast90.yaml"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="outputs/cad_velocity_fast90/${STAMP}"
mkdir -p "$OUT"
PARENT="outputs/mujoco_runs/speed_06_20261205_162853/final_policy.zip"

if [[ ! -f "$PARENT" ]]; then
  echo "missing warm-start checkpoint: $PARENT" >&2
  exit 1
fi

run_stage() {
  local tag="$1" scale="$2" cmd="$3" steps="$4" warm="$5" push_max="$6" push_prob="$7"
  local cfg="$OUT/${tag}.yaml"
  local run="${tag}_${STAMP}"

  "$CLIMBER_PYTHON" - "$BASE" "$cfg" "$scale" "$cmd" "$push_max" "$push_prob" <<'PY'
import sys, yaml
src, dst = sys.argv[1], sys.argv[2]
scale, cmd, push_max, push_prob = (float(value) for value in sys.argv[3:7])
with open(src) as handle:
    cfg = yaml.safe_load(handle)
cfg["control"]["wheel_action_scale_rad_s"] = scale
cfg["control"]["wheel_speed_limit_rad_s"] = 45.0
# residual_limit 与 scale 反比：保持偏航轮差速(residual_limit*scale)跨 stage 一致。
# 否则 scale 增大后同一 residual 输出产生更大偏航，破坏 speed_11(scale28) 标定。
cfg["training"].setdefault("yaw_residual", {})["residual_limit"] = round(0.45 * 28.0 / scale, 4)
cfg["task"]["command_forward_m_s"] = [-cmd, cmd]
cfg["task"]["command_yaw_rad_s"] = [-2.0, 2.0]
cfg["task"]["velocity_commands"]["ramp_seconds"] = max(3.0, cmd)
if push_max <= 0.0:
    cfg["push"]["enabled"] = False
    cfg["robustness"]["base_mass_delta_kg"] = [-0.5, 1.0]
    cfg["robustness"]["base_com_delta_xyz_m"] = [0.01, 0.01, 0.01]
else:
    low, high = 10.0, push_max
    first = low + (high - low) / 3.0
    second = low + 2.0 * (high - low) / 3.0
    cfg["push"].update({
        "enabled": True,
        "force_N": [low, high],
        "episode_probability": push_prob,
        "interval_seconds": [8.0, 10.0],
        "first_push_seconds": 3.0,
        "force_bands": [
            {"force_N": [low, first], "probability": 0.5},
            {"force_N": [first, second], "probability": 0.3},
            {"force_N": [second, high], "probability": 0.2},
        ],
    })
    cfg["robustness"]["base_mass_delta_kg"] = [-1.0, 2.0]
    cfg["robustness"]["base_com_delta_xyz_m"] = [0.02, 0.02, 0.02]
with open(dst, "w") as handle:
    yaml.safe_dump(cfg, handle, sort_keys=False, allow_unicode=True)
PY

  echo "== ${tag}: action_scale=${scale} rad/s, command=+/-${cmd} m/s, steps=${steps}, push=${push_max} N @ ${push_prob}"
  echo "== warm_start=${warm}"
  "$CLIMBER_PYTHON" scripts/prepare_cad_dynamics.py --config "$cfg" \
    > "$OUT/${tag}_prepare.log" 2>&1
  "$CLIMBER_PYTHON" scripts/smoke_mujoco.py --config "$cfg" --steps 200 \
    > "$OUT/${tag}_smoke.log" 2>&1
  "$CLIMBER_PYTHON" -u scripts/train.py --backend cad-dynamics --config "$cfg" \
    --warm-start "$warm" --device cpu --num-envs 8 \
    --total-timesteps "$steps" --run-name "$run" 2>&1 | tee "$OUT/${tag}.log"

  local final="outputs/mujoco_runs/${run}/final_policy.zip"
  if [[ ! -f "$final" ]]; then
    echo "missing stage result: $final" >&2
    exit 1
  fi
  echo "$final"
}

# 已固化 2.1m/s 模型（consolidated/climber_2p1mps）；从它带停止航向闭环修正重训，
# 让策略适配修正、收紧运动段 yaw 跟踪
S3="outputs/consolidated/climber_2p1mps/climber_100000_steps.zip"
S4="$(run_stage speed_21 50.0 2.1 300000 "$S3" 0 0 | tail -n 1)"
P1="$(run_stage push_40 50.0 2.1 400000 "$S4" 40 0.5 | tail -n 1)"
P2="$(run_stage push_70 50.0 2.1 400000 "$P1" 70 0.75 | tail -n 1)"
P3="$(run_stage push_90 50.0 2.1 600000 "$P2" 90 0.9 | tail -n 1)"
echo "$P3" > "$OUT/final_policy_path.txt"
echo "DONE ${P3}"
