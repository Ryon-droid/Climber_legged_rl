# STM32 / STM32Cube.AI

部署芯片已确认：STM32H723VGTX，推理运行时计划采用 STM32Cube.AI。路线为：PC/GPU 训练 PPO → 导出 float32 确定性 actor 为固定形状 ONNX → Cube.AI 转换/验证 → STM32 推理。训练用 critic 和优化器不部署。

- 双策略：MOTION（36 维速度观测）+ GETUP（36 维起身观测），由固件状态机切换。
- 策略 100 Hz，底层 PD 1 kHz；观测单帧、clip ±10，输出 6 维。
- 关节顺序：左前、左后、右前、右后；轮顺序：左、右。MOTION 轮符号 `[+1, −1]`。
- 先保持 float32，完成 PyTorch/ONNX/Cube.AI/板端输出比较，再评估量化。
- 两个 actor 必须针对同一份 `cc223ab2…` 部署模型导出；MOTION 70/70、GETUP 8/10、状态机 10/10 均在该模型上取得。
- 当前已有 host 侧 C 参考实现与数值一致性测试，尚未完成 Cube.AI 转换和 MCU 适配。

文档与实现：

- 双策略状态机、36 维观测、引导参考、切换与 slew：[双策略起身固件状态机](../docs/双策略起身固件状态机.md)
- C 参考实现与 host 测试：[reference](reference/)
- 参考参数：[参考参数与STM32部署](../docs/参考参数与STM32部署.md)
- 实机字段：[hardware_calibration.yaml](../configs/robot/hardware_calibration.yaml)

旧策略与试训限幅不作为板端配置。
