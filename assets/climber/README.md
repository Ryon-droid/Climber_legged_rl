# Climber Isaac Gym / MuJoCo 模型资产

由 `scripts/export_climber_models.py` 从 CAD 动力学训练模型导出。

- 源模型：`outputs/mujoco_runs/speed_06_20261205_162853/robot_experiment.xml`
- `climber_closed.xml`：保留 6 个 `connect` 闭链（4 条腿 + 2 个气弹簧），6 个电机，
  另加 2 个恒力气弹簧执行器（每个 450 N，`nu=8`，前 6 个才是策略能控的电机）。
- `climber_open.urdf`：同一棵 body 树的纯开链版本，去掉全部 `equality`，保留
  23 links / 22 joints。
- `meshes/`：闭链 MJCF 使用的原始 CAD 分件网格。
- `urdf_meshes/`：每个 link 合并后的单个网格；`*_collision.stl` 是预计算的凸包
  （Isaac Gym/PhysX 对可动 link 本来也只保留凸包，这里提前算好，避免 base 的
  40 万三角面在加载时现场 cook）。

## 关键契约

总质量 16.463457 kg（与训练模型一致）。
策略动作顺序（6 维，训练/部署一致）：

```
0 left_link1_joint          1 left_link_rear_1_joint
2 right_link1_joint         3 right_rear_link1_joint
4 left_link_3_joint         5 right_link_3_joint
```

注意：MuJoCo 原始名字里含空格（`left_link 3_joint`），URDF 中统一替换为下划线。
关节限位、damping=0.05、armature 与训练模型一致；URDF 不表达 armature，Isaac Gym
侧需在 asset options 或 DOF 属性里补。

Isaac Gym 会按树遍历重排 DOF（实测顺序不是 URDF 书写顺序），训练代码必须用
`dof_names` 按名字建索引，不能假设 0..5 就是动作顺序。

如果外部 runner 已经每步把 `450 N` 写进两个 gas slide 的 `qfrc_applied`，请先删除
`climber_closed.xml` 里的 `gas_spring_left/right` 两个 actuator，否则弹簧力会叠加成
`900 N`。

## 开链 URDF 的闭链注意事项

`climber_open.urdf` 去掉了 6 个等式约束，因此被动连杆（`left_link2`、后连杆组、
气弹簧缸/杆）在 Isaac Gym 里是自由关节。直接训练时它们会因重力塌陷，必须二选一：

1. 在环境侧对被动关节施加高刚度 PD，用闭链解算出的目标角驱动（等价于约束投影）；
2. 或把腿进一步抽象成“虚拟腿”串行链，训练后通过五连杆 IK 映射到 4 个曲柄电机。

闭链动力学请以 `climber_closed.xml` 为准（sim2sim、回放、力矩校验）。

## 验证结果

- 闭链关键帧最大约束误差：5.229e-09 m
- 导出闭链模型 vs 源训练模型 0.2 s 逐步轨迹最大误差：
  0.000e+00
- 气弹簧实际广义力：[450.0, 450.0] N
- URDF 与 MJCF 同一 qpos 下 FK 最大位置误差：
  8.978e-14 m，
  最大旋转矩阵误差：4.134e-13
- URDF 网格缺失：无

## 重新生成

```bash
python scripts/export_climber_models.py \
  --source outputs/mujoco_runs/speed_06_20261205_162853/robot_experiment.xml
```

## 每个 link 的网格规模

- `base`: 362 个 CAD 分件, 405101 三角面, 碰撞凸包 296 面
- `left_link1`: 12 个 CAD 分件, 10568 三角面, 碰撞凸包 710 面
- `left_link2`: 14 个 CAD 分件, 10215 三角面, 碰撞凸包 136 面
- `base_linkother2`: 1 个 CAD 分件, 140 三角面, 碰撞凸包 68 面
- `left_link_3`: 17 个 CAD 分件, 20853 三角面, 碰撞凸包 292 面
- `left_link_rear3`: 7 个 CAD 分件, 1376 三角面, 碰撞凸包 144 面
- `left_link_rear4`: 2 个 CAD 分件, 416 三角面, 碰撞凸包 100 面
- `base_linkother`: 1 个 CAD 分件, 140 三角面, 碰撞凸包 68 面
- `left_gas_cylinder`: 2 个 CAD 分件, 674 三角面, 碰撞凸包 148 面
- `left_gas_rod`: 2 个 CAD 分件, 434 三角面, 碰撞凸包 82 面
- `left_link_rear_1`: 6 个 CAD 分件, 4424 三角面, 碰撞凸包 366 面
- `left_link_reear2`: 2 个 CAD 分件, 436 三角面, 碰撞凸包 90 面
- `right_link1`: 10 个 CAD 分件, 10232 三角面, 碰撞凸包 748 面
- `right_link2`: 21 个 CAD 分件, 12503 三角面, 碰撞凸包 152 面
- `right_other_2_link`: 1 个 CAD 分件, 140 三角面, 碰撞凸包 68 面
- `right_link_3`: 29 个 CAD 分件, 20531 三角面, 碰撞凸包 310 面
- `right_rear_link3`: 5 个 CAD 分件, 1088 三角面, 碰撞凸包 116 面
- `right_rear_link_4`: 4 个 CAD 分件, 704 三角面, 碰撞凸包 142 面
- `right_other_1_link`: 1 个 CAD 分件, 140 三角面, 碰撞凸包 68 面
- `right_gas_cylinder`: 2 个 CAD 分件, 674 三角面, 碰撞凸包 142 面
- `right_gas_rod`: 2 个 CAD 分件, 434 三角面, 碰撞凸包 82 面
- `right_rear_link1`: 5 个 CAD 分件, 4328 三角面, 碰撞凸包 358 面
- `right_rear_link2`: 3 个 CAD 分件, 580 三角面, 碰撞凸包 84 面
