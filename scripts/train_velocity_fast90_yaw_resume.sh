#!/usr/bin/env bash
# Resume the speed/push chain from the completed speed_11 stage with the
# S5b-12 yaw/diagonal curriculum already present in the base config:
# annealed yaw kernel, yaw action shaping/bootstrap, and a combined-command
# yaw ramp.  speed_16 is rerun from the speed_11 final policy so the fix
# applies immediately instead of waiting for the old speed_16 to finish.
set -euo pipefail
CLIMBER_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CLIMBER_PYTHON="${CLIMBER_PYTHON:-$HOME/.venvs/climber_rl/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "$CLIMBER_ROOT"

BASE="configs/robot/cad_balance_spring208_phase3d1_velocity_yaw_fast90.yaml"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="outputs/cad_velocity_fast90/${STAMP}"
mkdir -p "$OUT"
PARENT="outputs/mujoco_runs/speed_11_20261205_191615/final_policy.zip"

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

S3="$(run_stage speed_16 40.0 1.6 1600000 "$PARENT" 0 0 | tail -n 1)"
S4="$(run_stage speed_20 50.0 2.0 2000000 "$S3" 0 0 | tail -n 1)"
P1="$(run_stage push_40 50.0 2.0 800000 "$S4" 40 0.5 | tail -n 1)"
P2="$(run_stage push_70 50.0 2.0 1200000 "$P1" 70 0.75 | tail -n 1)"
P3="$(run_stage push_90 50.0 2.0 2400000 "$P2" 90 0.9 | tail -n 1)"
echo "$P3" > "$OUT/final_policy_path.txt"
echo "DONE ${P3}"
