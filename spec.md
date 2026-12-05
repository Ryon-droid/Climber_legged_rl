# S2：208 mm phase1 鲁棒起身

## 1. 目标

从 S1B 定版策略热启动，在 208 mm 气弹簧模型上做小步鲁棒微调：

- 训练 3 个相近的俯卧初始位姿（后移 335.195 / 338.195 / 341.195 mm）；
- 加入整体俯仰/横滚各 ±0.25°、初始线速度各 ±0.002 m/s、角速度各 ±0.01 rad/s 的复位扰动；
- 保持既有站姿与起身能力不退化；
- 不加入外力推扰，不做速度指令，不改弹簧/质量/控制参数。

速度跟踪留到后续阶段。

## 2. 已确认约束

- S1B 策略：远端 `outputs/mujoco_runs/imitation_handcrafted_v6_20261123/policy_after_dagger_2.zip`，36 维观测、6 维动作、单 actor、`history_frames: 1`、`getup.policy_control`。
- S1B 同级目录已有 `config.yaml`、`robot_experiment.xml`、`model_report.json`、`getup_poses.json`，可直接作为 `--warm-start` 父策略。
- `train.py --warm-start` 只强制 `mass/physics/control/spring` 一致，允许修改 `task/reward/getup/training`；`--resume` 才要求全部一致。
- 观测形状同为 36 维，无需输入层扩展或裁剪。
- 修改任何被 CAD 输入哈希覆盖的配置/源码后，必须重跑 `scripts/prepare_spring208.py`，否则 `RuntimeError: CAD dynamics inputs or checks changed`。
- 现有 `train()` 在 `training.action_std` 存在时会在热启动后重置 `log_std`；但 `freeze_action_std` 目前只对 `HistoryStandingPolicy` 生效，对 S1B 的普通 `MlpPolicy` 不生效，需要补一行。

## 3. 方案

### 3.1 代码修改

文件：`source/climber_legged_rl/mujoco_training.py`

在 `load_warm_start` 的 `old_shape == new_shape` 分支中，对非 `HistoryStandingPolicy` 的策略同样应用 `freeze_action_std`：

```python
if not isinstance(previous.policy, HistoryStandingPolicy):
    fixed_std = settings.get('freeze_action_std', False)
    if type(fixed_std) is not bool:
        raise ValueError('freeze_action_std must be a boolean')
    previous.policy.log_std.requires_grad_(not fixed_std)
```

不修改环境、奖励、观测或动作映射。

### 3.2 训练配置

路径：`configs/robot/cad_balance_spring208_phase1.yaml`

以 `configs/robot/cad_balance_spring208_imitation.yaml` 为基底，只改以下键：

| 键 | 值 |
|---|---|
| `experiment.output_directory` | `outputs/cad_balance_spring208_phase1` |
| `experiment.approximation_notes` | 追加 S2 鲁棒微调说明 |
| `getup.rearward_offsets_m` | `[0.3351953692058811, 0.3381953692058811, 0.3411953692058811]` |
| `getup.stand_probability` | `0.1` |
| `getup.folded_reset_noise.enabled` | `true` |
| `getup.folded_reset_noise.roll_half_width_rad` | `0.004363323129985824` |
| `getup.folded_reset_noise.pitch_half_width_rad` | `0.004363323129985824` |
| `getup.folded_reset_noise.base_speed_half_width_m_s` | `0.002` |
| `getup.folded_reset_noise.base_rate_half_width_rad_s` | `0.01` |
| `training.action_std` | `[0.015, 0.015, 0.015, 0.015, 0.15, 0.15]` |
| `training.freeze_action_std` | `true` |
| `training.learning_rate` | `3.0e-06` |
| `training.clip_range` | `0.02` |
| `training.target_kl` | `0.003` |
| `training.n_epochs` | `2` |
| `training.n_steps` | `512` |
| `training.batch_size` | `256` |
| `training.gamma` | `0.999` |
| `training.gae_lambda` | `0.995` |
| `training.ent_coef` | `0.0` |
| `training.vf_coef` | `0.001` |
| `training.num_envs` | `4` |
| `training.seed` | `202623` |
| `training.total_timesteps` | `40000` |
| `training.checkpoint_steps` | `10000` |
| `training.evaluation_steps` | `10000` |
| `training.evaluation_all_poses` | `true` |
| `training.evaluation_pose_episodes` | `4` |
| `training.evaluation_standing_episodes` | `8` |
| `training.evaluate_initial_policy` | `true` |
| `training.evaluation_workers` | `4` |
| `training.reset_optimizer_on_warm_start` | `true` |
| `training.evaluation_push_episodes` | `0` |

删除 `imitation` 段；`mass/physics/control/spring/task/reward/push/balance_recovery` 全部保持 S1B 原值。

### 3.3 留出位姿配置

路径：`configs/robot/cad_balance_spring208_phase1_test.yaml`

与训练配置相同，但：

- `experiment.output_directory`: `outputs/cad_balance_spring208_phase1_test`
- `getup.rearward_offsets_m`: `[0.3336953692058811, 0.3366953692058811, 0.3396953692058811]`
- `getup.stand_probability`: `0.0`
- 仅用于生成留出位姿与独立评估，不参与训练或选模。

### 3.4 准备与训练

```bash
# 训练模型，并用 S1B 做严格迁移校验
python scripts/prepare_spring208.py \
  --config configs/robot/cad_balance_spring208_phase1.yaml \
  --parent outputs/mujoco_runs/imitation_handcrafted_v6_20261123/policy_after_dagger_2.zip

# 留出位姿模型
python scripts/prepare_spring208.py \
  --config configs/robot/cad_balance_spring208_phase1_test.yaml

# 训练
python scripts/train.py --backend cad-dynamics \
  --config configs/robot/cad_balance_spring208_phase1.yaml \
  --device cpu --num-envs 4 --total-timesteps 40000 \
  --warm-start outputs/mujoco_runs/imitation_handcrafted_v6_20261123/policy_after_dagger_2.zip \
  --run-name spring208_phase1_20261123
```

训练日志：`outputs/mujoco_runs/spring208_phase1_20261123/train.log`。

### 3.5 独立验收

用留出配置（3 个未参与训练的位姿）和新种子，对 S1B 父策略与训练选出的 `best/best_model.zip` 做配对评估：

1. **留出俯卧 24 回合**：3 个位姿 × 8 个种子（385000-385007）。
2. **原始俯卧 8 回合**：训练位姿 341.195 mm，种子 386000-386007。
3. **普通站姿 20 回合**：种子 91000-91019。
4. **困难站姿 4 回合**：种子 261409、262216、262217、262219。

通过门槛：

- 留出俯卧成功 ≥ 23/24（≥95%）；
- 原始俯卧 8/8；
- 普通站姿 20/20，且与父策略逐种子结果无退化；
- 困难站姿成功数不低于父策略；
- 所有回合 MuJoCo 数值警告为 0；
- 最大闭合误差 ≤ 10 mm，最大上止点穿透不超过既有验收值。

成功定义沿用环境：按时完成起身、进入站姿并保持到回合结束。

### 3.6 产物

- 训练目录：`outputs/mujoco_runs/spring208_phase1_20261123/`
- 选模记录：`evaluation_history.json`（或训练目录内既有选模文件）
- 独立评估：`phase1_assessment.json`
- 四件套：训练目录内 `config.yaml`、`robot_experiment.xml`、`model_report.json`、`getup_poses.json`

## 4. 非目标

- 不做速度跟踪、不加入推扰、不做质量/摩擦/延迟随机化。
- 不替换 S1B 基线；是否提升为基线由独立评估后的用户决定。
- 不宣称实机可运行。

## 5. 风险与回退

- 若留出俯卧 < 23/24 或站姿退化，S2 判定不通过，保留 S1B 为基线。
- 若 `prepare_spring208.py --parent` 迁移校验失败，不跳过校验，先修配置差异。
- 训练只 40k 步；若 40k 后仍不达标，不自动续训，汇报后由用户决定。
- 代码改动在 S2 验收通过前不提交 Git。
