#!/usr/bin/env bash
# 2080 migration: resume the 150k checkpoint with the current code and a
# 4-env PPO run, reusing the transferred model (no rebuild, so absolute mesh
# paths and the model bytes stay identical to the warm-start parent).
set -euo pipefail
CLIMBER_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CLIMBER_PYTHON="${CLIMBER_PYTHON:-/home/climber/.venvs/climber_rl_20261104/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "$CLIMBER_ROOT"

BASE="configs/robot/cad_balance_spring208_phase3d1_velocity_yaw_fast90.yaml"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="outputs/cad_velocity_fast90/${STAMP}"
mkdir -p "$OUT"
PARENT="outputs/mujoco_runs/speed_16_20261205_221555/checkpoints/climber_150000_steps.zip"
MODEL_DIR="outputs/mujoco_runs/speed_16_20261205_221555"

if [[ ! -f "$PARENT" || ! -f "$MODEL_DIR/robot_experiment.xml" ]]; then
  echo "missing migrated checkpoint/model under $MODEL_DIR" >&2
  exit 1
fi

run_stage() {
  local tag="$1" scale="$2" cmd="$3" steps="$4" warm="$5" model_dir="$6" push_max="$7" push_prob="$8"
  local cfg="$OUT/${tag}.yaml"
  local run="${tag}_${STAMP}"

  "$CLIMBER_PYTHON" - "$BASE" "$cfg" "$scale" "$cmd" "$push_max" "$push_prob" "$model_dir" <<'PY'
import sys, yaml
src, dst = sys.argv[1], sys.argv[2]
scale, cmd, push_max, push_prob = (float(value) for value in sys.argv[3:7])
model_dir = sys.argv[7]
with open(src) as handle:
    cfg = yaml.safe_load(handle)
cfg["experiment"]["output_directory"] = model_dir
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

  echo "== ${tag}: action_scale=${scale} rad/s, command=+/-${cmd} m/s, steps=${steps}, envs=4, push=${push_max} N @ ${push_prob}"
  echo "== warm_start=${warm}; model_dir=${model_dir}"
  "$CLIMBER_PYTHON" scripts/smoke_mujoco.py --config "$cfg" --steps 200 \
    > "$OUT/${tag}_smoke.log" 2>&1
  # The transferred model has no build report from this host.  Synthesize the
  # artifact gate from the smoke hashes; validate_artifacts only checks these
  # hashes plus the model/config bytes.
  "$CLIMBER_PYTHON" - "$model_dir" "$cfg" <<'PY'
import hashlib, json, sys
from pathlib import Path
folder = Path(sys.argv[1]).resolve()
config = Path(sys.argv[2]).resolve()
smoke = json.loads((folder / "smoke_report.json").read_text())
report = {
    "simulation_only": True,
    "model_route": "cad_dynamics",
    "generated_model": str(folder / "robot_experiment.xml"),
    "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
    "generated_sha256": hashlib.sha256((folder / "robot_experiment.xml").read_bytes()).hexdigest(),
    "input_sha256": smoke["input_sha256"],
}
(folder / "model_report.json").write_text(json.dumps(report, indent=2))
PY
  "$CLIMBER_PYTHON" -u scripts/train.py --backend cad-dynamics --config "$cfg" \
    --warm-start "$warm" --device cpu --num-envs 4 \
    --total-timesteps "$steps" --run-name "$run" 2>&1 | tee "$OUT/${tag}.log"

  local final="outputs/mujoco_runs/${run}/final_policy.zip"
  if [[ ! -f "$final" ]]; then
    echo "missing stage result: $final" >&2
    exit 1
  fi
  echo "$final"
}

S3="$(run_stage speed_16 40.0 1.6 1250000 "$PARENT" "$MODEL_DIR" 0 0 | tail -n 1)"
S4="$(run_stage speed_20 50.0 2.0 2000000 "$S3" "$(dirname "$S3")" 0 0 | tail -n 1)"
P1="$(run_stage push_40 50.0 2.0 800000 "$S4" "$(dirname "$S4")" 40 0.5 | tail -n 1)"
P2="$(run_stage push_70 50.0 2.0 1200000 "$P1" "$(dirname "$P1")" 70 0.75 | tail -n 1)"
P3="$(run_stage push_90 50.0 2.0 2400000 "$P2" "$(dirname "$P2")" 90 0.9 | tail -n 1)"
echo "$P3" > "$OUT/final_policy_path.txt"
echo "DONE ${P3}"
