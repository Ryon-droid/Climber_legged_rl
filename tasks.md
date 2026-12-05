# S2 208 mm phase1 鲁棒起身：任务清单

## T1 代码改动

- [x] T1.1 修改 `source/climber_legged_rl/mujoco_training.py`
  - `load_warm_start` 同形状分支对普通 `MlpPolicy` 应用 `freeze_action_std`；
  - 未配置时保持原行为。
- [x] T1.2 本地语法检查
  - `python -m compileall source scripts`

## T2 配置与准备

- [x] T2.1 新建 `configs/robot/cad_balance_spring208_phase1.yaml`
  - 按 `spec.md` 3.2 修改；
  - `mass/physics/control/spring/task/reward/push/balance_recovery` 与 S1B 一致。
- [x] T2.2 新建 `configs/robot/cad_balance_spring208_phase1_test.yaml`
  - 留出位姿：333.695 / 336.695 / 339.695 mm；
  - 独立输出目录。
- [x] T2.3 同步到远端 `climber@192.168.1.10:/home/climber/Climber_legged_rl`
- [x] T2.4 远端准备训练模型
  - `prepare_spring208.py --config ... --parent .../policy_after_dagger_2.zip`
  - 确认 `smoke_passed: true`、`strict_warm_start_validated: true`。
- [x] T2.5 远端准备留出位姿模型
  - `prepare_spring208.py --config ..._test.yaml`

## T3 训练

- [x] T3.1 远端后台启动 40k 步训练（4 环境，CPU），写入 `train.log`。
- [x] T3.2 监控每次选模评估：
  - 3 个训练位姿 × 4 回合；
  - 站姿 8 回合；
  - 记录 `COMBINED_EVALUATION`。
- [x] T3.3 确认训练正常结束，`status.json` 为 `completed`。

## T4 独立验收

- [x] T4.1 留出俯卧 24 回合（3 位姿 × 8 种子）。
- [x] T4.2 原始俯卧 8 回合。
- [x] T4.3 普通站姿 20 回合 + 困难站姿 4 回合。
- [x] T4.4 父策略 S1B 用完全相同种子配对评估。
- [x] T4.5 汇总 `phase1_assessment.json`，对照门槛判定。
- [x] T4.6 补齐训练目录四件套并计算 SHA256。

## T5 汇报与放行

- [x] T5.1 汇报训练曲线、选模成绩、独立验收结果与判定。
- [x] T5.2 列出产物路径与 SHA256。
- [ ] T5.3 等待用户放行；不自动续训、不自动替换 S1B 基线。
