# XTYF_Balance_wheellegbot
A visual pretest for XTYF's balance rifle in 2026.

### Working in Ubuntu 24.04 & ROS2 Jazzy environment.

### You should clone this repository to your local ROS2 workspace as follow:
```bash
git clone https://github.com/Alexei-the-rookie/XTYF_Balance_wheellegbot.git
```
### Then use these steps to open the Wheeleg-robot control sim:
```bash
source /opt/ros/jazzy/setup.bash
colcon build --packages-select balance_bot
source install/setup.bash
ros2 launch balance_bot control.launch.py
```

### 运动控制
- 启动后会自动弹出 `teleop_twist_keyboard` 窗口，也可以用话题直接发速度命令：

```bash
# 前进/后退/转向（持续发布；在另一个终端发送零速度停止）
ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.2}, angular: {z: 0.0}}"
ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.2}, angular: {z: 0.5}}"

# 停止
ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist "{}"
```

- 控制器会把速度命令平滑限幅（最大 0.8 m/s、2.0 rad/s），并将平面里程计发布到 `/odom`。速度命令是保持型的（无超时），停止时需发送零速度或使用 teleop 的停止键。
- 注意：机器人需要靠自身重心前移/腿部姿态来平衡，停下后不锁死轮子绝对位置；这是速度控制模式。

## Use it well for Robomaster development.
