# 双策略 C 参考实现

纯 C99、无动态分配、无框架依赖，用于对照固件实现和验证数值一致性。

| 文件 | 用途 |
|---|---|
| `dual_policy_controller.h/.c` | 36 维观测、双 actor 推理、动作解码、状态机、引导参考、slew |
| `generate_assets.py` | 从导出的 `interface.json` / `actor_numpy_weights.npz` 生成 C 权重、参数和参考表 |
| `make_parity_vectors.py` | 在训练环境生成 SB3 金标准动作向量 |
| `parity_test.c` | actor parity + 状态机/观测/slew 单测 |
| `assets/` | 导出契约与权重快照 |
| `generated/` | 生成产物，勿手改 |

## 构建

```bash
python3 generate_assets.py \
  --motion-weights assets/motion_weights.npz \
  --motion-interface assets/motion_interface.json \
  --getup-weights assets/getup_weights.npz \
  --getup-interface assets/getup_interface.json \
  --output generated/deployment_assets.c \
  --header generated/deployment_assets.h

make check
```

`generate_assets.py` 需要 numpy；`parity_test` 需要 gcc 与 `-lm`。

## 约束

- 两个 interface 的 `model_sha256` 必须一致，否则生成失败。
- `generate_assets.py` 会校验姿态参考表单调、终点等于 nominal。
- `parity_test` 的 actor 阈值是 `1e-5`；当前实测约 `3.6e-6`。
- 修改任何参数都应改导出契约或生成脚本，不要直接编辑 `generated/`。
