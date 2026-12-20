# XTYF_Balance_wheellegbot

A visual pretest for XTYF's balance rifle in 2026.

基于 **ROS 2 Jazzy + Gazebo Sim** 的双轮腿平衡机器人仿真：将两段腿等效为可变腿长的单节虚拟腿，用 LQR 同时完成平衡、腿长/腿角维持、速度跟踪与机动控制，并通过 Gazebo 的 `ros2_control` effort 接口直接驱动六个关节电机。

---

## 功能概览

- 双轮腿机器人 URDF/Xacro 模型：机体 + 左右两套两段式腿 + 两个驱动轮，带 IMU。
- Gazebo Sim 8 + `gz_ros2_control` 仿真，六个关节均使用力矩（effort）控制。
- 启动保护：Gazebo 先暂停、控制器先加载配置，控制器激活后再解除暂停，避免机器人开机前倒下。
- 基于虚拟腿模型的 8 状态 LQR 平衡控制：
  - 控制虚拟腿长 `L`、虚拟腿角 `theta_leg`、轮子速度、机体俯仰。
  - 支持加减速时的腿部姿态/力矩前馈，让腿主动参与机动。
- 运动控制接口：订阅 `/cmd_vel`，支持前进、后退、转向及组合运动。
- 偏航角速度 PI + 左右腿剪刀模态 PD + 差动轮力矩前馈补偿。
- Roll 姿态 PD 稳定（左右腿支撑力差）。
- 发布平面里程计 `/odom`（20 Hz）。
- 自带 `teleop_twist_keyboard` 启动项（需要 `xterm`）。

---

## 环境与依赖

推荐环境：

- Ubuntu 24.04
- ROS 2 Jazzy
- Gazebo Sim（`gz sim` 8 / Harmonic）
- Python 3.12（系统 `/usr/bin/python3`）

主要 ROS 包：

- `ros_gz_sim`、`ros_gz_bridge`、`ros_gz`
- `gz_ros2_control` / `controller_manager`、`joint_state_broadcaster`、`forward_command_controller`
- `robot_state_publisher`、`xacro`
- `teleop_twist_keyboard`
- `geometry_msgs`、`sensor_msgs`、`nav_msgs`、`std_msgs`、`controller_manager_msgs`

> 注意：本包 Python 节点使用 `#!/usr/bin/python3`，不要在 conda 环境中改成 `#!/usr/bin/env python3`。如果 `python3` 被 conda 的 Python 3.13 覆盖，可能找不到 ROS 2 Jazzy 的 `rclpy` 扩展。

---

## 目录结构

```text
src/balance_bot/
├── CMakeLists.txt
├── package.xml
├── config/
│   └── controllers.yaml             # 100 Hz ros2_control 控制器配置
├── launch/
│   └── control.launch.py            # 一键启动 Gazebo + 控制器 + teleop
├── src/
│   ├── initial_pose_controller.py   # 核心 LQR/运动控制/里程计节点
│   ├── startup_activator.py         # 激活控制器并解除 Gazebo 暂停
│   └── controller.cpp               # 占位 C++ 文件（当前控制逻辑在 Python 中）
└── urdf/
    ├── bot_with_sensors.xacro       # 含 IMU 的机器人总装
    ├── wheel_leg_initial_pose.xacro # 机体、左右腿和 ros2_control 接口
    └── leg_initial_pose_module.xacro# 腿几何/质量/关节限位宏
```

---

## 构建与启动

### 1. 克隆仓库

```bash
git clone https://github.com/Alexei-the-rookie/XTYF_Balance_wheellegbot.git
```

将仓库放入一个 ROS 2 工作区（例如 `~/dev_ws/src/`）：

```bash
cd ~/dev_ws
```

### 2. 编译

```bash
source /opt/ros/jazzy/setup.bash
colcon build --packages-select balance_bot
source install/setup.bash
```

### 3. 启动仿真

```bash
ros2 launch balance_bot control.launch.py
```

启动后会：

1. 打开 Gazebo Sim 空世界（初始为暂停状态）；
2. 以 `(0, 0, 0.234)` 生成 `wheel_leg_robot`；
3. 桥接 Gazebo 的 `/imu` 与 `/clock`；
4. 以 `--inactive` 方式加载并配置所有控制器；
5. `startup_activator.py` 调用 `/controller_manager/switch_controller` 激活控制器，并调用 Gazebo `/world/empty/control` 解除暂停；
6. 启动 `initial_pose_controller.py`，等待关节状态与六个关节控制器话题就绪后开始 LQR 控制；
7. 弹出 `xterm` 窗口运行 `teleop_twist_keyboard`。

> 若系统没有安装 `xterm`，`teleop_twist_keyboard` 会启动失败，但机器人控制器仍可运行，直接通过 `/cmd_vel` 话题发送速度命令即可。

---

## 运动控制

### 键盘遥控

启动完成后，在 `xterm` 焦点窗口中使用 `teleop_twist_keyboard` 默认按键：

```text
   u    i    o
   j    k    l
   m    ,    .
```

- `i` / `,`：前进 / 后退
- `j` / `l`：左转 / 右转
- `k`：停止
- `q` / `z`：整体增减最大速度
- `w` / `x`：仅增减线速度
- `e` / `c`：仅增减角速度

### 通过话题直接控制

```bash
# 前进
ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.2}, angular: {z: 0.0}}"

# 前进并转向
ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.4}, angular: {z: 1.0}}"

# 后退并反向转向
ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: -0.3}, angular: {z: -0.8}}"

# 停车
ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist "{}"
```

控制命令说明：

- `/cmd_vel` 命令是**保持型**的：控制器不会自动超时清零；停止时必须发送零速度，或在 teleop 窗口按 `k`。
- 控制器对命令进行限幅：
  - 最大线速度 `0.8 m/s`
  - 最大偏航角速度 `2.0 rad/s`
- 速度参考经过平滑模型处理，并带有加速度/加加速度限制，避免姿态前馈突变。

---

## 控制器原理

### 1. 虚拟腿建模

机器人左右腿完全相同并镜像布置。每段腿几何参数：

- 大腿 `l1 = 0.230 m`
- 小腿 `l2 = 0.287 m`
- 轮子半径 `R_w = 0.058 m`

将髋关节角 `q1` 与膝关节角 `q2` 映射到虚拟腿坐标 `[L, theta_leg]`：

```text
x = -l1 * sin(q1) - l2 * sin(q1 + q2)
z = -l1 * cos(q1) - l2 * cos(q1 + q2)
L = sqrt(x^2 + z^2)
theta_leg = atan2(-x, -z)
```

平衡参考腿长：

```text
L_ref = 0.176 m
```

在 `L_ref` 下，机体水平时的重力自平衡虚拟腿角由数值求解得到：

```text
theta_ref ≈ -0.1474 rad  (约 -8.44°)
```

对应静态重力前馈：

```text
u_ff = [F ≈ 77.94 N, Tv = 0 Nm, Tw = 0 Nm]
```

其中 `F` 为每条腿的虚拟腿推力，`Tv` 为每条腿的虚拟腿力矩，`Tw` 为每个轮子的驱动力矩。

### 2. 对称 LQR 平衡控制

取广义坐标：

```text
q = [L, theta_leg, theta_w, phi]
```

其中 `theta_w` 为轮子相对转角，`phi` 为机体俯仰角。状态向量为：

```text
s = [L, Ldot, theta_leg, dtheta_leg, theta_w, dtheta_w, phi, dphi]
```

控制器在初始化时根据 URDF 中的质量/惯量/几何参数数值计算 4 自由度平面动力学模型 `A/B`，并求解连续时间 LQR 代数 Riccati 方程：

```text
Q = diag([100.0, 10.0, 2.5, 0.25, 0.0, 0.01, 5.0, 0.5])
R = diag([0.01, 10.0, 1.0])
```

- 轮子绝对位置权重为 `0`（`Q[4] = 0`），控制采用纯速度环，不锁死轮子绝对位置，避免加速时位置误差造成轮速超调。
- 轮速误差由 `Q[5] = 0.01` 控制；这个值兼顾响应速度与约两步控制延迟下 8 Hz 轮速模态的阻尼。

LQR 输出对称输入 `[F, Tv, Tw]`，再通过当前髋/膝关节雅可比分配到左右腿各关节：

```text
tau_leg = J^T @ [F_leg, Tv_leg]
```

左右两侧按镜像关系处理，右轮力矩命令取反。

### 3. 加速度前馈与腿部机动辅助

在 `init_lqr()` 中，控制器先利用线性化模型求解“每 `1 m/s²` 前向加速度”对应的准稳态解：

```text
z = [dL, dtheta_leg, dphi, dF, dTv, dTw]
```

约束为：

```text
[Lddot, theta_leg_ddot, theta_w_ddot, phiddot] = [0, 0, 1/R_w, 0]
```

采用加权最小范数解，并将机体俯仰偏移权重设得较大（`w_phi = 10`），因此加速时优先由虚拟腿的倾角/腿长变化改变重心来产生加速度，而不是大幅倾斜机体。

由控制器初始化时根据模型自动计算的对应系数如下（每 `1 m/s²`）：

```text
dL      ≈ -0.01146 m
dtheta  ≈ +0.14036 rad
dphi    ≈ +0.0136 rad
dF      ≈ -0.0016 N
dTv     ≈ -0.3245 Nm
dTw     ≈ +0.6279 Nm
```

这些量按 `accel_ff_scale = 0.6` 乘以当前参考加速度 `a_ref` 后，分别叠加到 LQR 的状态参考和输入前馈中：

- `L_ref_dyn = L_ref + dL * a_ff`
- `theta_ref_dyn = theta_ref + dtheta * a_ff`
- `phi_ref_dyn = dphi * a_ff`
- `u_ff_dyn = u_ff + [dF, dTv, dTw] * a_ff`

速度参考由平滑参考模型生成：

```text
a_des = clip(ref_speed_kp * (cmd_linear - v_ref), ±max_linear_accel)
a_ref += clip(a_des - a_ref, ±max_linear_jerk * dt)
v_ref += a_ref * dt
```

因此加速/减速时，LQR 会同时驱动虚拟腿姿态和轮子力矩，使加速更灵敏且机体保持接近水平。

### 4. 偏航、剪刀模态与 Roll

- **偏航角速度 PI**：根据 IMU `yaw_vel` 与 `yaw_rate_ref` 的误差生成差动轮力矩 `Tw_diff`，左右轮分别施加 `-Tw_diff` / `+Tw_diff`。
- **剪刀模态 PD**：用左右虚拟腿角差 `theta_diff` 与其角速度差进行 PD 稳定；同时用 `scissor_comp_gain ≈ -4.07` 前馈抵消差动轮力矩对左右腿剪刀模态的激励。
- **Roll PD**：根据 IMU roll/roll_vel 生成左右腿支撑力差 `F_roll = 1000 * roll + 50 * roll_vel`，再限幅分配到左右虚拟腿力。

### 5. 里程计

`/odom` 每 20 Hz 发布一次：

- 姿态四元数来自 IMU。
- 偏航角由 IMU yaw 提供。
- 线速度由左右轮绝对滚动角速度的平均值乘以轮半径得到。
- 位置在世界系中按当前航向积分：
  - `odom_x += v * cos(yaw) * dt`
  - `odom_y += v * sin(yaw) * dt`
- 角速度为 IMU yaw 角速度。

> `/odom` 是基于轮速和 IMU 航向的近似平面里程计，不包含打滑估计、地面摩擦建模或 SLAM 校正，长时间运行会有累积漂移；本仿真主要用于控制验证而非精确定位。

---

## 主要参数

所有关键参数位于 [`src/balance_bot/src/initial_pose_controller.py`](src/balance_bot/src/initial_pose_controller.py) 中。

| 参数 | 数值 | 说明 |
|---|---:|---|
| `target_height` / `L_ref` | `0.176 m` | 标称虚拟腿长 |
| `theta_ref` | `-0.1474 rad` | 平衡虚拟腿倾角（数值求解） |
| `max_linear_speed` | `0.80 m/s` | 最大前进/后退速度 |
| `max_angular_speed` | `2.0 rad/s` | 最大偏航角速度 |
| `max_linear_accel` | `1.2 m/s²` | 参考线加速度上限 |
| `max_angular_accel` | `4.0 rad/s²` | 参考角加速度上限 |
| `max_linear_jerk` | `20.0 m/s³` | 参考加加速度上限 |
| `ref_speed_kp` | `8.0 1/s` | 速度参考模型比例增益 |
| `accel_ff_scale` | `0.6` | 腿姿/力矩加速度前馈比例 |
| `kp_yaw_rate` | `3.0 Nm/(rad/s)` | 偏航角速度 P 增益 |
| `ki_yaw_rate` | `4.0 Nm/rad` | 偏航角速度 I 增益 |
| `max_tw_diff` | `6.0 Nm` | 差动轮力矩限幅 |
| `kp_theta_diff` | `20.0 Nm/rad` | 剪刀模态角度 P 增益 |
| `kd_theta_diff` | `2.5 Nm·s/rad` | 剪刀模态角速度 D 增益 |
| `max_wheel_torque` | `15.0 Nm` | 单轮力矩上限（与 URDF/ros2_control 一致） |
| `max_hip_torque` | `30.0 Nm` | 髋关节力矩上限 |
| `max_knee_torque` | `50.0 Nm` | 膝关节力矩上限 |

### URDF / ros2_control 限位

- 髋关节物理角度范围：`-2.6 ~ -0.5 rad`，力矩限幅 `±30 Nm`，速度限位 `10 rad/s`
- 膝关节物理角度范围：`0.5 ~ 3.0 rad`，力矩限幅 `±50 Nm`，速度限位 `10 rad/s`
- 轮关节为 `continuous`，`ros2_control` effort 限幅 `±15 Nm`
- 控制器初始折叠姿态使虚拟腿长为 `0.176 m`，生成器 `create` 的初始高度为 `z = 0.234 m`
- `controllers.yaml` 中 `update_rate: 100 Hz`，`use_sim_time: true`，`enforce_command_limits: true`

> 若修改 `target_height`，需要同步修改 URDF 中 `virtual_leg_target_length` 与 `control.launch.py` 中 `create` 的 `-z` 高度，并重新验证静态平衡点、重力前馈和 LQR。

---

## ROS 接口

### 订阅

| 话题 | 类型 | 说明 |
|---|---|---|
| `/cmd_vel` | `geometry_msgs/msg/Twist` | 线速度 `linear.x` 与偏航角速度 `angular.z` |
| `/imu` | `sensor_msgs/msg/Imu` | Gazebo IMU，用于 pitch/roll/yaw 及角速度 |
| `/joint_states` | `sensor_msgs/msg/JointState` | 关节位置/速度/力矩反馈 |
| `/clock` | `rosgraph_msgs/msg/Clock` | Gazebo 仿真时间（桥接节点提供） |

### 发布

| 话题 | 类型 | 说明 |
|---|---|---|
| `/odom` | `nav_msgs/msg/Odometry` | 20 Hz 平面里程计 |
| `/left_hip_joint_controller/commands` | `std_msgs/msg/Float64MultiArray` | 左髋力矩命令 [Nm] |
| `/left_knee_joint_controller/commands` | `std_msgs/msg/Float64MultiArray` | 左膝力矩命令 [Nm] |
| `/left_wheel_joint_controller/commands` | `std_msgs/msg/Float64MultiArray` | 左轮力矩命令 [Nm] |
| `/right_hip_joint_controller/commands` | `std_msgs/msg/Float64MultiArray` | 右髋力矩命令 [Nm] |
| `/right_knee_joint_controller/commands` | `std_msgs/msg/Float64MultiArray` | 右膝力矩命令 [Nm] |
| `/right_wheel_joint_controller/commands` | `std_msgs/msg/Float64MultiArray` | 右轮力矩命令 [Nm] |

### 服务调用

- `startup_activator.py` 调用 `/controller_manager/switch_controller` 激活全部控制器；
- 通过 `gz service -s /world/empty/control` 解除 Gazebo 暂停。

---

## 启动与测试提示

正常启动时，日志中应看到类似信息：

```text
LQR增益矩阵计算成功
LQR除轮子位置零模态外稳定（纯速度控制）
控制器已激活: joint_state_broadcaster, ...
Gazebo 仿真已解除暂停
所有关节控制器已连接，开始执行 LQR 控制！
```

### 常见问题

1. **Gazebo 一直暂停，机器人不动**
   - 确认日志中 `startup_activator` 已成功激活控制器并打印 `Gazebo 仿真已解除暂停`。
   - 确认没有终端把启动过程中断；本仓库的启动脚本使用 `/usr/bin/python3` 绝对路径。
   - 若手动使用 `gz sim`，记得在控制器激活后再解除暂停，以免机器人无控制倒下。

2. **Python 节点报 `rclpy` / `_rclpy_pybind11` 错误**
   - 检查是否某个 `python3` 指向 conda Python 3.13：
     ```bash
     which python3
     /usr/bin/python3 --version
     ```
   - 本包脚本 shebang 已固定为 `#!/usr/bin/python3`，不要改为 `#!/usr/bin/env python3`。

3. **机器人启动后立即倒下**
   - 检查 `controllers.yaml` 是否被正确安装到 `install/balance_bot/share/balance_bot/config/`；
   - 检查 `robot_description` 是否正常加载、IMU 与 `/joint_states` 是否收到数据；
   - 确认初始生成高度仍为 `z=0.234`，且 URDF 中的 `virtual_leg_target_length` 为 `0.176`。

4. **`teleop_twist_keyboard` 窗口没弹出**
   - 系统可能没有安装 `xterm`。可直接使用上面的 `ros2 topic pub` 示例控制，或使用无界面终端手动发布 `/cmd_vel`。

5. **`/odom` 轨迹漂移**
   - 这是基于轮速和 IMU 航向的近似里程计，长时间运行存在累积误差，属于当前仿真的预期限制。

---

## 已验证行为

在无界面 Gazebo（`gz_args: '-s empty.sdf'`，100 Hz 控制）中验证过：

- 初始静态平衡：长时保持 pitch/roll 接近 `0°`，虚拟腿长 `L ≈ 0.176 m`，腿角 `theta_leg ≈ -0.147 rad`。
- 前进/后退速度控制：线速度阶跃响应稳定，命令幅值在 `±0.8 m/s` 内平滑跟踪。
- 最大组合运动：`0.8 m/s + 2.0 rad/s` 转向可稳定跟踪，机体最大俯仰约 `2.3°`，roll 小于 `1°`。
- 反向组合运动：从正向运动切换到 `-0.6 m/s / -1.5 rad/s` 时能够平滑过渡并保持平衡。
- 停车：发送零速度后回到静态平衡，最终轮速近似为 0，机体姿态回正。
- 控制力矩均在限幅内，Gazebo 无 ODE/运行错误。

---

## 当前限制与后续方向

- 控制器采用左右对称的平面 4 自由度虚拟腿模型；偏航采用独立 PI + 剪刀模态 PD，不是完整三维全身动力学控制。
- 只控制平衡和速度，不支持主动高度变化、跳跃、坡面/扰动自适应或打滑估计。
- `/cmd_vel` 没有自动超时停止保护；输入设备断开时需要外部看门狗或显式发送零速度。
- 运动控制以仿真验证为目的，尚未提供真实硬件发送接口（当前 `ros2_control` 接口为 Gazebo effort 接口）。
- 若后续需要更强转向机动性，可在现有模型基础上扩展偏航与左右腿差动模态的联合 LQR。

---

## Use it well for Robomaster development.

