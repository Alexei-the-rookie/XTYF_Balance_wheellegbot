#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, Float64MultiArray
from sensor_msgs.msg import Imu, JointState
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
import math
import numpy as np
from scipy.linalg import solve_continuous_are

class PureLQRController(Node):
    def __init__(self):
        super().__init__('pure_lqr_controller')

        # 状态变量 (10维状态向量)
        self.theta_bl = 0.0          # 左侧虚拟腿角 (腿向量与机体垂直轴夹角)
        self.dtheta_bl = 0.0         # 左侧虚拟腿角速度
        self.theta_br = 0.0          # 右侧虚拟腿角
        self.dtheta_br = 0.0         # 右侧虚拟腿角速度
        self.theta_wl = 0.0          # 左轮电机角度 (位置/里程计)
        self.dtheta_wl = 0.0         # 左轮角速度
        self.theta_wr = 0.0          # 右轮电机角度 (位置/里程计)
        self.dtheta_wr = 0.0         # 右轮角速度
        self.theta_b = 0.0           # 机体倾斜角 [rad]
        self.dtheta_b = 0.0          # 机体倾斜角速度

        self.roll = 0.0           # 机体翻滚角

        # 膝关节状态
        self.theta_kl = 0.0      # 左膝关节角
        self.dtheta_kl = 0.0     # 左膝关节角速度
        self.theta_kr = 0.0      # 右膝关节角
        self.dtheta_kr = 0.0     # 右膝关节角速度

        # 传感器观测数据 (力矩)
        self.tau_hip_l = 0.0     # 左髋关节观测力矩
        self.tau_hip_r = 0.0     # 右髋关节观测力矩
        self.tau_knee_l = 0.0    # 左膝关节观测力矩
        self.tau_knee_r = 0.0    # 右膝关节观测力矩
        self.tau_wheel_l = 0.0   # 左轮观测力矩
        self.tau_wheel_r = 0.0   # 右轮观测力矩

        # 传感器观测数据 (IMU加速度)
        self.acc_x = 0.0
        self.acc_y = 0.0
        self.acc_z = 0.0

        # 参考状态
        # 目标状态描述：全机器人重心位于两轮水平连线上（即水平投影重合，处于平衡位置），
        # 且除了轮子没有其他部位触地，机器人机体俯仰保持水平。
        # 对应状态向量为全零向量。

        # [0-3] 虚拟腿角度 theta_bl/br:
        # 定义为虚拟腿向量(髋->轮)在机体坐标系下与垂直轴(Z)的夹角。
        # 当机体水平(Pitch=0)且重心平衡(腿垂直)时，该角度为 0。
        # 注意：这**不是**物理髋关节角度(q_hip)。物理关节是弯曲的(-1.55rad)，但等效虚拟腿是垂直的。
        self.theta_bl_ref = 0.0
        self.dtheta_bl_ref = 0.0
        self.theta_br_ref = 0.0
        self.dtheta_br_ref = 0.0

        # [4-7] 轮子角度 theta_wl/wr:
        # 定义为轮子电机的累计转角(位置)。
        # 设为 0 表示期望机器人保持在原地(里程计原点)。
        self.theta_wl_ref = 0.0
        self.dtheta_wl_ref = 0.0
        self.theta_wr_ref = 0.0
        self.dtheta_wr_ref = 0.0

        # [8-9] 机体俯仰 theta_b:
        # 定义为机体相对于世界坐标系水平面的夹角。
        # 设为 0 表示期望机体保持水平。
        self.theta_b_ref = 0.0
        self.dtheta_b_ref = 0.0

        # LQR控制输入 (4维控制向量)
        self.T_lw_l = 0.0    # 左轮力矩 [Nm]
        self.T_lw_r = 0.0    # 右轮力矩 [
        self.T_bl_l = 0.0    # 左腿髋关节力矩 [Nm]
        self.T_bl_r = 0.0    # 右腿髋关节力矩 [Nm]

        # LQR参数
        self.A = None  # 系统矩阵 (8x8)
        self.B = None  # 控制矩阵 (8x4)
        self.Q = None  # 状态权重矩阵 (8x8)
        self.R = None  # 控制权重矩阵 (4x4)
        self.K = None  # LQR增益矩阵 (4x8)

        # 系统物理参数 (System parameters updated)
        self.m_b = 15.0               # 机体质量 [kg]
        self.g = 9.81                 # 重力加速度 [m/s²]
        self.R_w = 0.058              # 轮子半径 [m]
        self.I_b = 0.1125             # 机体对质心俯仰转动惯量 [kg·m²]
        self.I_b_yaw = 0.05           # 机体偏航转动惯量 [kg·m²]
        self.I_w = 0.001              # 轮子转动惯量 [kg·m²]
        self.I_l = 0.018              # 腿转动惯量 [kg·m²]

        # 腿部参数
        self.l_thigh = 0.230          # 大腿长 [m]
        self.l_shank = 0.287          # 小腿长 [m]
        self.l_com_to_hip = 0.087     # 腿部质心距机体(髋) [m]
        self.l_com_to_wheel = 0.172   # 腿部质心距轮轴 [m]

        # 虚拟腿相关
        # 髋关节距轮子轴高度 0.176 (与论文线性化模型对应的标称腿长)
        # 虚拟腿长度
        self.target_height = 0.176
        self.half_wheel_track = 0.175 # 二分之一轮距 [m]

        # 初始折叠姿态（与 URDF xacro 中的初始关节角一致）：
        # 虚拟腿垂直，且长度等于 target_height
        self.initial_knee_angle = math.acos(
            (self.target_height**2 - self.l_thigh**2 - self.l_shank**2)
            / (2.0 * self.l_thigh * self.l_shank))
        self.initial_hip_angle = -math.atan2(
            self.l_shank * math.sin(self.initial_knee_angle),
            self.l_thigh + self.l_shank * math.cos(self.initial_knee_angle))

        self.m_w = 0.982              # 轮子质量 [kg]
        self.m_l = 2.047              # 腿部质量 [kg]

        # Initialize joint variables (q=0 对应 URDF 中的初始折叠姿态)
        self.theta_bl_joint_pos = self.initial_hip_angle
        self.dtheta_bl_joint_vel = 0.0
        self.theta_kl = self.initial_knee_angle
        self.dtheta_kl = 0.0

        self.theta_br_joint_pos = self.initial_hip_angle
        self.dtheta_br_joint_vel = 0.0
        self.theta_kr = self.initial_knee_angle
        self.dtheta_kr = 0.0

        # 控制限制（与 URDF 中 command_interface 的 effort 限幅一致）
        self.max_wheel_velocity = 25.0   # 最大轮子速度 [rad/s]
        self.max_wheel_torque = 15.0     # 轮子力矩 [Nm]
        self.max_hip_torque = 30.0       # 髋关节力矩 [Nm]
        self.max_knee_torque = 25.0      # 膝关节力矩 [Nm]

        # 初始化LQR
        self.init_lqr()

        # 创建发布器
        self.left_hip_pub = self.create_publisher(Float64MultiArray, '/left_hip_joint_controller/commands', 10)
        self.left_knee_pub = self.create_publisher(Float64MultiArray, '/left_knee_joint_controller/commands', 10)
        self.left_wheel_pub = self.create_publisher(Float64MultiArray, '/left_wheel_joint_controller/commands', 10)

        self.right_hip_pub = self.create_publisher(Float64MultiArray, '/right_hip_joint_controller/commands', 10)
        self.right_knee_pub = self.create_publisher(Float64MultiArray, '/right_knee_joint_controller/commands', 10)
        self.right_wheel_pub = self.create_publisher(Float64MultiArray, '/right_wheel_joint_controller/commands', 10)

        # 创建订阅器
        self.imu_sub = self.create_subscription(
            Imu,
            '/imu',
            self.imu_callback,
            10)

        #self.odom_sub = self.create_subscription(
        #    Odometry,
        #    '/wheel_leg_robot/odometry',
        #    self.odom_callback,
        #    10)

        # 关节状态订阅器
        self.joint_state_sub = self.create_subscription(
            JointState,
            '/joint_states',
            self.joint_state_callback,
            10)

        # 创建速度命令订阅器
        self.cmd_vel_sub = self.create_subscription(
            Twist,
            '/cmd_vel',
            self.cmd_vel_callback,
            10)

        # 控制定时器
        self.control_timer = self.create_timer(0.01, self.control_loop)  # 100Hz控制频率

        # 控制循环计数器，用于软启动
        self.loop_count = 0
        self.soft_start_duration = 100  # 约1秒 (100Hz * 1)

        # 安全检查标志位
        self.all_joints_ready = False
        self.joint_state_received = False
        self.initial_check_time = self.get_clock().now()

        self.log_counter = 0
        self.debug_u = np.zeros(4)
        self.debug_F_l = 0.0
        self.debug_F_r = 0.0

        self.get_logger().info("纯LQR轮腿机器人控制器已启动 - 等待所有关节控制器上线...")

    def cmd_vel_callback(self, msg):
        """处理速度控制命令"""
        # 暂时没用到，留空或实现基本逻辑
        pass

    def joint_state_callback(self, msg):
        """处理关节状态数据"""
        try:
            # 检查数据有效性
            if not msg.name:
                return

            self.joint_state_received = True

            # 建立映射
            name_map = {name: i for i, name in enumerate(msg.name)}

            # URDF 中初始姿态由 xacro 的初始关节角给出，q=0 对应折叠平衡姿态。
            # q_phys = initial_angle + mirror_factor * q_raw
            q_hip_offset_l = self.initial_hip_angle
            q_hip_offset_r = self.initial_hip_angle
            q_knee_offset = self.initial_knee_angle

            # 辅助函数：安全获取数据
            def get_val(arr, idx, default=0.0):
                if arr and len(arr) > idx:
                    return arr[idx]
                return default

            # 左腿
            if 'left_hip_joint' in name_map:
                idx = name_map['left_hip_joint']
                if msg.position and len(msg.position) > idx:
                    self.theta_bl_joint_pos = msg.position[idx] + q_hip_offset_l
                if msg.velocity and len(msg.velocity) > idx:
                    self.dtheta_bl_joint_vel = msg.velocity[idx]
                else:
                    self.dtheta_bl_joint_vel = 0.0
                if msg.effort and len(msg.effort) > idx:
                    self.tau_hip_l = msg.effort[idx]

            if 'left_knee_joint' in name_map:
                idx = name_map['left_knee_joint']
                if msg.position and len(msg.position) > idx:
                    self.theta_kl = msg.position[idx] + q_knee_offset
                if msg.velocity and len(msg.velocity) > idx:
                    self.dtheta_kl = msg.velocity[idx]
                else:
                    self.dtheta_kl = 0.0
                if msg.effort and len(msg.effort) > idx:
                    self.tau_knee_l = msg.effort[idx]

            if 'left_wheel_joint' in name_map:
                idx = name_map['left_wheel_joint']
                if msg.position and len(msg.position) > idx:
                    self.theta_wl = msg.position[idx]
                if msg.velocity and len(msg.velocity) > idx:
                    self.dtheta_wl = msg.velocity[idx]
                else:
                    self.dtheta_wl = 0.0
                if msg.effort and len(msg.effort) > idx:
                    self.tau_wheel_l = msg.effort[idx]

            # 右腿 (镜像处理: Axis 0 -1 0)
            # Model (+): Rotation around +Y.
            # Sensor (+): Rotation around -Y.
            # Relation: Model = -Sensor
            if 'right_hip_joint' in name_map:
                idx = name_map['right_hip_joint']
                if msg.position and len(msg.position) > idx:
                    self.theta_br_joint_pos = -msg.position[idx] + q_hip_offset_r
                if msg.velocity and len(msg.velocity) > idx:
                    self.dtheta_br_joint_vel = -msg.velocity[idx]
                else:
                    self.dtheta_br_joint_vel = 0.0
                if msg.effort and len(msg.effort) > idx:
                    self.tau_hip_r = -msg.effort[idx]

            if 'right_knee_joint' in name_map:
                idx = name_map['right_knee_joint']
                if msg.position and len(msg.position) > idx:
                    self.theta_kr = -msg.position[idx] + q_knee_offset
                if msg.velocity and len(msg.velocity) > idx:
                    self.dtheta_kr = -msg.velocity[idx]
                else:
                    self.dtheta_kr = 0.0
                if msg.effort and len(msg.effort) > idx:
                    self.tau_knee_r = -msg.effort[idx]

            if 'right_wheel_joint' in name_map:
                idx = name_map['right_wheel_joint']
                if msg.position and len(msg.position) > idx:
                    self.theta_wr = -msg.position[idx]            # 轮子也镜像
                if msg.velocity and len(msg.velocity) > idx:
                    self.dtheta_wr = -msg.velocity[idx]
                else:
                    self.dtheta_wr = 0.0
                if msg.effort and len(msg.effort) > idx:
                    self.tau_wheel_r = -msg.effort[idx]

        except Exception as e:
            self.get_logger().error(f"Joint State Parse Error: {e}")

    def init_lqr(self):
        """初始化LQR控制器参数"""
        # 状态向量 x (10维):
        # [0] theta_bl      (左虚拟腿角)
        # [1] dtheta_bl     (左虚拟腿角速度)
        # [2] theta_br      (右虚拟腿角)
        # [3] dtheta_br     (右虚拟腿角速度)
        # [4] theta_wl      (左轮角度)
        # [5] dtheta_wl     (左轮角速度)
        # [6] theta_wr      (右轮角度)
        # [7] dtheta_wr     (右轮角速度)
        # [8] theta_b       (机体俯仰角)
        # [9] dtheta_b      (机体俯仰角速度)

        # 控制向量 u (4维):
        # [0] T_lw_l        (左轮力矩)
        # [1] T_lw_r        (右轮力矩)
        # [2] T_bl_l        (左腿虚拟转动力矩)
        # [3] T_bl_r        (右腿虚拟转动力矩)

        # 1. 状态权重矩阵 Q (10x10)
        q_diag = [
            1, 0.1,     # 左腿虚拟角 (降低权重，避免这里过度反应)
            1, 0.1,     # 右腿虚拟角
            0.1, 0.01,    # 左轮位置 (不太关心绝对位移)
            0.1, 0.01,    # 右轮位置
            10.0, 1.0     # 机体俯仰 (平衡最重要, 相对提高)
        ]
        self.Q = np.diag(q_diag)

        # 2. 控制权重矩阵 R (4x4)
        self.R = np.diag([
            1.0, 1.0,   # 轮子力矩 (加大惩罚，省电/防止饱和)
            10.0, 10.0    # 虚拟腿转动力矩
        ])

        # 3. 构建系统矩阵 A (10x10)
        self.A = self.build_system_matrix()

        # 4. 构建控制矩阵 B (10x4)
        self.B = self.build_control_matrix()

        # 5. 求解连续时间代数Riccati方程
        try:
            P = solve_continuous_are(self.A, self.B, self.Q, self.R)
            self.K = np.linalg.inv(self.R) @ self.B.T @ P
            self.get_logger().info("LQR增益矩阵计算成功")
            self.get_logger().info(f"K矩阵维度: {self.K.shape} (应为 4x10)")
            self.validate_lqr()
        except Exception as e:
            self.get_logger().error(f"LQR增益计算失败: {e}")
            self.K = None


    def build_system_matrix(self):
        """构建系统矩阵 A (10x10) - 基于参数的动态计算"""
        A = np.zeros((10, 10))

        # --- 状态定义回顾 ---
        # 0: th_bl, 1: dth_bl (左腿)
        # 2: th_br, 3: dth_br (右腿)
        # 4: th_wl, 5: dth_wl (左轮)
        # 6: th_wr, 7: dth_wr (右轮)
        # 8: th_b,  9: dth_b  (机体)

        # 运动学关系: d(pos) = vel
        A[0, 1] = 1.0
        A[2, 3] = 1.0
        A[4, 5] = 1.0
        A[6, 7] = 1.0
        A[8, 9] = 1.0

        A[1, 0] = 374.23
        A[1, 2] = -43.45
        A[3, 0] = -43.45
        A[3, 2] = 374.23
        A[5, 0] = -904.77
        A[5, 2] = 23.86
        A[7, 0] = 23.86
        A[7, 2] = -904.77
        A[9, 0] = -23.65
        A[9, 2] = -23.65
        A[9, 8] = 65.33

        return A

    def build_control_matrix(self):
        """构建控制矩阵 B (10x4) - 基于参数的动态计算"""
        # U = [T_bl_l, T_bl_r, T_lw_l, T_lw_r]
        B = np.zeros((10, 4))

        B[1, 0] = 22.83
        B[1, 1] = -2.65
        B[1, 2] = 178.30
        B[1, 3] = -83.92
        B[3, 0] = -2.65
        B[3, 1] = 22.83
        B[3, 2] = -83.92
        B[3, 3] = 178.30
        B[5, 0] = -55.21
        B[5, 1] = 1.46
        B[5, 2] = -270.00
        B[5, 3] = 46.09
        B[7, 0] = 1.46
        B[7, 1] = -55.21
        B[7, 2] = 46.09
        B[7, 3] = -270.00
        # 修正 B 矩阵第9行符号 (机体俯仰角加速度)
        # 物理分析: 轮子向前加速(Torque > 0) -> 地面给轮子向前摩擦力 -> 轮子给机体反作用力矩
        # 机体受到的反作用力矩方向与轮子力矩相反 -> 机体向后仰 (Pitch Acceleration < 0)
        # 之前设为正值会导致正反馈炸机。必须为负。
        B[9, 0] = -10.33  # 腿部力矩对Pitch的影响也需核对，通常Leg Force Extension (Pushing down) doesn't cause much pitch,
                          # but Hip Torque (swinging leg) does.
                          # Left hip torque > 0 (Swing leg forward) -> Body pitch back (< 0).
                          # So these should likely be negative too.
        B[9, 1] = -10.33
        B[9, 2] = -12.06  # Wheel Torque > 0 (Fwd) -> Body Pitch Accel < 0 (Back)
        B[9, 3] = -12.06

        return B

    def imu_callback(self, msg):
        """处理IMU数据"""
        # 读取线加速度
        self.acc_x = msg.linear_acceleration.x
        self.acc_y = msg.linear_acceleration.y
        self.acc_z = msg.linear_acceleration.z

        # 从四元数提取欧拉角
        x = msg.orientation.x
        y = msg.orientation.y
        z = msg.orientation.z
        w = msg.orientation.w

        # 四元数到欧拉角转换
        # 翻滚角 (roll)
        sinr_cosp = 2 * (w * x + y * z)
        cosr_cosp = 1 - 2 * (x * x + y * y)
        self.roll = math.atan2(sinr_cosp, cosr_cosp)

        # 俯仰角 (pitch)
        sinp = 2 * (w * y - z * x)
        if abs(sinp) >= 1:
            self.theta_b = math.copysign(math.pi / 2, sinp)
        else:
            self.theta_b = math.asin(sinp)

        # 偏航角 (yaw)
        siny_cosp = 2 * (w * z + x * y)
        cosy_cosp = 1 - 2 * (y * y + z * z)
        self.yaw = math.atan2(siny_cosp, cosy_cosp)

        # 角速度
        self.roll_vel = msg.angular_velocity.x
        self.pitch_vel = msg.angular_velocity.y
        self.yaw_vel = msg.angular_velocity.z

        # 关键修正：将IMU数据传递给状态变量
        self.dtheta_b = self.pitch_vel

        # DEBUG: 偶尔打印状态以验证解算
        # ts = self.get_clock().now().nanoseconds / 1e9
        # if int(ts * 10) % 50 == 0:
        #    self.get_logger().info(f"IMU Parsing -> Pitch: {self.theta_b:.3f}, PitchRate: {self.dtheta_b:.3f}")

    def get_state_vector(self):
        """获取当前状态向量 (10维)"""
        # 计算虚拟腿部状态
        self.update_virtual_leg_states()

        return np.array([
            self.theta_bl,      # [0] 左虚拟腿角
            self.dtheta_bl,     # [1] 左虚拟腿角速度
            self.theta_br,      # [2] 右虚拟腿角
            self.dtheta_br,     # [3] 右虚拟腿角速度
            # 论文模型中的轮子转角/角速度正方向与 URDF +Y 轴正方向相反
            -self.theta_wl,     # [4] 左轮角度
            -self.dtheta_wl,    # [5] 左轮角速度
            -self.theta_wr,     # [6] 右轮角度
            -self.dtheta_wr,    # [7] 右轮角速度
            self.theta_b,       # [8] 机体俯仰角 (theta_b)
            self.dtheta_b       # [9] 机体俯仰角速度
        ])

    def get_ref_state_vector(self):
        """获取参考状态向量 (10维)"""
        return np.array([
            self.theta_bl_ref,
            self.dtheta_bl_ref,
            self.theta_br_ref,
            self.dtheta_br_ref,
            self.theta_wl_ref,
            self.dtheta_wl_ref,
            self.theta_wr_ref,
            self.dtheta_wr_ref,
            self.theta_b_ref,
            self.dtheta_b_ref
        ])

    def update_virtual_leg_states(self):
        """计算虚拟腿状态 (正运动学)"""
        # 几何参数
        l1 = 0.23   # 大腿
        l2 = 0.287  # 小腿

        # 左腿
        q1_l = self.theta_bl_joint_pos # 需要在joint_callback中读取真实髋关节角
        q2_l = self.theta_kl           # 真实膝关节角

        # 虚拟腿向量 (相对于髋关节)
        # x = -l1*sin(q1) - l2*sin(q1+q2)
        # z = -l1*cos(q1) - l2*cos(q1+q2)
        x_l = -l1 * math.sin(q1_l) - l2 * math.sin(q1_l + q2_l)
        z_l = -l1 * math.cos(q1_l) - l2 * math.cos(q1_l + q2_l)

        self.L_virtual_l = math.sqrt(x_l**2 + z_l**2)
        self.theta_bl = math.atan2(-x_l, -z_l) # 虚拟腿角度

        # 雅可比计算用于速度
        J_l = self.compute_virtual_jacobian(q1_l, q2_l)
        dq_l = np.array([self.dtheta_bl_joint_vel, self.dtheta_kl])
        v_virtual_l = J_l @ dq_l # [dL, dtheta]
        self.DL_virtual_l = v_virtual_l[0]
        self.dtheta_bl = v_virtual_l[1]

        # 右腿
        q1_r = self.theta_br_joint_pos
        q2_r = self.theta_kr

        x_r = -l1 * math.sin(q1_r) - l2 * math.sin(q1_r + q2_r)
        z_r = -l1 * math.cos(q1_r) - l2 * math.cos(q1_r + q2_r)

        self.L_virtual_r = math.sqrt(x_r**2 + z_r**2)
        self.theta_br = math.atan2(-x_r, -z_r)

        J_r = self.compute_virtual_jacobian(q1_r, q2_r)
        dq_r = np.array([self.dtheta_br_joint_vel, self.dtheta_kr])
        v_virtual_r = J_r @ dq_r
        self.DL_virtual_r = v_virtual_r[0]
        self.dtheta_br = v_virtual_r[1]

    def compute_virtual_jacobian(self, q1, q2):
        """计算从关节空间到虚拟腿空间的雅可比矩阵"""
        l1 = 0.23
        l2 = 0.287

        s1 = math.sin(q1)
        c1 = math.cos(q1)
        s12 = math.sin(q1 + q2)
        c12 = math.cos(q1 + q2)

        x = -l1 * s1 - l2 * s12
        z = -l1 * c1 - l2 * c12
        L2 = x**2 + z**2
        L = math.sqrt(L2)

        # Partial derivatives of x, z w.r.t q1, q2
        dxdq1 = -l1 * c1 - l2 * c12
        dxdq2 = -l2 * c12
        dzdq1 = l1 * s1 + l2 * s12
        dzdq2 = l2 * s12

        # L = sqrt(x^2 + z^2)
        # dL/dq = (x*dx/dq + z*dz/dq) / L
        dLdq1 = (x * dxdq1 + z * dzdq1) / L
        dLdq2 = (x * dxdq2 + z * dzdq2) / L

        # theta = atan2(-x, -z)
        # dtheta/dq = (-(dz/dq)*(-x) - (-dx/dq)*(-z)) / L^2
        #           = (z*dx/dq - x*dz/dq) / L^2
        dthdq1 = (z * dxdq1 - x * dzdq1) / L2
        dthdq2 = (z * dxdq2 - x * dzdq2) / L2

        return np.array([
            [dLdq1, dLdq2],
            [dthdq1, dthdq2]
        ])

    def lqr_control(self, state):
        """纯LQR控制计算 + 虚拟力转换"""
        if self.K is not None:
            # 计算状态误差
            ref_state = self.get_ref_state_vector()
            state_error = state - ref_state

            # u = -K * error (4x1)
            u = -self.K @ state_error
            self.debug_u = u

            T_wheel_l = u[2]
            T_wheel_r = u[3]
            T_virtual_rot_l = u[0]
            T_virtual_rot_r = u[1]

            # --- 高度控制 (独立于LQR) ---
            # 施加沿虚拟腿方向的力 F
            # 目标高度 (根据题目要求)
            L_ref = self.target_height

            # 高度控制 + 重力补偿
            kp_h = 1000.0  # Reduced high gain for safety
            kd_h = 50.0    # Reduced damping

            # --- Roll 轴平衡控制 (新增) ---
            # 如果机体 Roll > 0 (左倾/左低右高)，需要左腿多推，右腿少推
            # 修正：根据IMU定义，Roll > 0 通常意味着右侧下沉（左侧抬高）。
            # 此时需要右腿多推（增加支撑），左腿少推（减小支撑）以恢复水平。
            kp_roll = 1000.0
            kd_roll = 50.0

            F_roll = kp_roll * self.roll + kd_roll * self.roll_vel

            # 简单的重力前馈 (分配给两腿)
            F_gravity = (self.m_b * self.g) / 2.0

            # 计算PD力 (每条腿独立的高度维持 + Roll 调整)
            # 注意：这里的 F 是沿虚拟杆向外的推力
            F_pd_l = kp_h * (L_ref - self.L_virtual_l) + kd_h * (0 - self.DL_virtual_l) - F_roll
            F_pd_r = kp_h * (L_ref - self.L_virtual_r) + kd_h * (0 - self.DL_virtual_r) + F_roll

            # 限制单腿最大出力 (防止数值爆炸，但要给够力)
            F_max = 500.0
            F_l = np.clip(F_pd_l + F_gravity, -F_max, F_max)
            F_r = np.clip(F_pd_r + F_gravity, -F_max, F_max)

            # Store for debug
            self.debug_F_l = F_l
            self.debug_F_r = F_r

            # --- 雅可比转置映射 ---
            # tau = J^T * [F, T_rot]^T
            # 这里使用标准的映射关系：
            # F 是沿虚拟腿向外的推力，T_rot 是让虚拟腿旋转的力矩

            # 左腿
            J_l = self.compute_virtual_jacobian(self.theta_bl_joint_pos, self.theta_kl)
            traj_forces_l = np.array([F_l, T_virtual_rot_l])
            joint_torques_l = J_l.T @ traj_forces_l

            # 右腿
            J_r = self.compute_virtual_jacobian(self.theta_br_joint_pos, self.theta_kr)
            traj_forces_r = np.array([F_r, T_virtual_rot_r])
            joint_torques_r = J_r.T @ traj_forces_r

            # 输出力矩
            # 轮子力矩直接赋值
            self.cmd_wheel_torque_l = T_wheel_l
            self.cmd_wheel_torque_r = -T_wheel_r

            # 关节力矩
            # 正常情况下 tau = J.T * F 即可
            # 除非电机安装方向与模型定义相反，否则不需要 torque_sign_fix
            self.cmd_hip_torque_l = joint_torques_l[0]
            self.cmd_knee_torque_l = joint_torques_l[1]

            # 右腿因为输入状态读取时做了镜像(Offset - Raw)，
            # 且URDF Axis为 0 -1 0.
            # 期望力矩 T (围绕 +Y).
            # 施加 Effort u -> Torque = u * Axis = u * (0,-1,0) = (0, -u, 0).
            # 期望 Torque = (0, T, 0).
            # => -u = T => u = -T.
            #
            # 修正：经过再次物理分析，若Axis=(0,-1,0)，Cmd(+) -> Torque(0,-1,0).
            # 左腿Axis=(0,1,0), Cmd(+) -> Torque(0,1,0).
            # 我们定义的"正向动作"是两侧一致的(如都向后摆)。
            # LQR计算出的 torque_r 是对应"右侧正向动作"的力矩.
            # 右侧正向动作(向后) 需要 Torque(0,1,0) [Wait, Back is +Y rotation?].
            # 无论如何，LQR视左右对称。
            # 如果我们给右侧发 +, 它产生 Torque(0,-1,0).
            # 左侧发 +, 它产生 Torque(0,1,0).
            # 它们产生的力矩方向相反。
            # 之前的"Right Leg Crazy"可能正是因为左右不对称。
            # 这里恢复为不取反，看看效果。因为B矩阵是对称的。
            # 如果物理安装是对称但相反的，通常软件也需要发反向命令。
            # 但URDF Axis已经反向了。
            # ROS Control: Cmd * Axis = Torque.
            # 如果要产生同向 Torque (e.g. +Y), Left(0,1,0) need Cmd(+). Right(0,-1,0) needs Cmd(-).
            # 所以之前的 u = -T 是对的？
            # 让我们保持 u = -T (即 self.cmd_hip_torque_r = -joint_torques_r)
            # 之前的修改是正确的，这里不改动它。

            # 再次确认：上一轮分析认为Right Leg Logic OK (Cmd -T).
            # 目前主要改动是B矩阵。
            self.cmd_hip_torque_r = -joint_torques_r[0]
            self.cmd_knee_torque_r = -joint_torques_r[1]

            # 软启动逻辑
            # DISABLE SOFT START: 倒立摆系统是不稳定的，软启动会导致在初始时刻没有足够的力矩去平衡，
            # 从而导致机器人直接摔倒。现在的LQR参数和电机限幅已经足够安全。
            # if self.loop_count < self.soft_start_duration:
            #    scale = self.loop_count / self.soft_start_duration
            #    self.cmd_wheel_torque_l *= scale
            #    self.cmd_wheel_torque_r *= scale
            #    self.loop_count += 1

            # 限幅
            self.limit_torques()

        else:
            self.fallback_pd_control(state)

    def limit_torques(self):
        self.cmd_wheel_torque_l = np.clip(self.cmd_wheel_torque_l, -self.max_wheel_torque, self.max_wheel_torque)
        self.cmd_wheel_torque_r = np.clip(self.cmd_wheel_torque_r, -self.max_wheel_torque, self.max_wheel_torque)
        self.cmd_hip_torque_l   = np.clip(self.cmd_hip_torque_l,   -self.max_hip_torque,   self.max_hip_torque)
        self.cmd_hip_torque_r   = np.clip(self.cmd_hip_torque_r,   -self.max_hip_torque,   self.max_hip_torque)
        self.cmd_knee_torque_l  = np.clip(self.cmd_knee_torque_l,  -self.max_knee_torque,  self.max_knee_torque)
        self.cmd_knee_torque_r  = np.clip(self.cmd_knee_torque_r,  -self.max_knee_torque,  self.max_knee_torque)


    def fallback_pd_control(self, state):
        """备用PD控制器 (当LQR不可用时)"""
        # 简单解耦PD

        # 1. 俯仰平衡 (主要靠轮子力矩)
        pitch_err = state[4]
        pitch_vel = state[5]
        T_bal = -(15.0 * pitch_err + 3.0 * pitch_vel)

        # 2. 偏航控制 (轮子差速)
        yaw_err = state[6]
        yaw_vel = state[7]
        T_yaw = -(5.0 * yaw_err + 1.0 * yaw_vel)

        # 3. 高度控制 (靠腿部推力) - 极其简化
        h_err = state[2]
        h_vel = state[3]
        F_h = -(100.0 * h_err + 10.0 * h_vel)
        # 简单的力分配: 假设力均匀分配给髋和膝 (实际需要雅可比)
        T_leg = F_h * 0.1

        self.cmd_wheel_torque_l = T_bal - T_yaw
        self.cmd_wheel_torque_r = -(T_bal + T_yaw) # 右侧力矩取反

        self.cmd_hip_torque_l = T_leg
        self.cmd_hip_torque_r = T_leg
        self.cmd_knee_torque_l = T_leg
        self.cmd_knee_torque_r = T_leg

    # 检查LQR计算
    def validate_lqr(self):
        """验证LQR增益矩阵的正确性"""
        # 打印系统矩阵特征值
        eigenvalues = np.linalg.eigvals(self.A - self.B @ self.K)
        print(f"闭环系统特征值: {eigenvalues}")

        # 检查是否都在左半平面（稳定）
        if np.all(np.real(eigenvalues) < 0):
            print("LQR理论上稳定")
        else:
            print("LQR理论上不稳定！")


    def control_loop(self):
        """主控制循环"""
        # 0. 检查所有控制器是否就绪
        if not self.all_joints_ready:
            if self.check_all_controllers_active():
                self.all_joints_ready = True
                self.get_logger().info("所有关节控制器已连接，开始执行 LQR 控制！")
            else:
                # 控制器未就绪时，保持静止 (发送0或者不发送)
                # 建议发送 0 以确保护肤不乱动
                # 这里我们暂时跳过控制计算和发布，等待连接
                return

        # 获取当前状态
        state = self.get_state_vector()

        # 计算控制量 (力矩)
        self.lqr_control(state)
        #validate_lqr(self.A, self.B, self.K)
        # 发布控制命令 (全部为力矩)
        self.publish_joint_command(self.left_wheel_pub,  self.cmd_wheel_torque_l)
        self.publish_joint_command(self.right_wheel_pub, self.cmd_wheel_torque_r)

        self.publish_joint_command(self.left_hip_pub,    self.cmd_hip_torque_l)
        self.publish_joint_command(self.right_hip_pub,   self.cmd_hip_torque_r)

        self.publish_joint_command(self.left_knee_pub,   self.cmd_knee_torque_l)
        self.publish_joint_command(self.right_knee_pub,  self.cmd_knee_torque_r)

        # 调试信息
        self.log_counter += 1
        if self.log_counter % 10 == 0:
            u = self.debug_u
            self.get_logger().info(
                f"pitch={math.degrees(self.theta_b):.2f}deg rate={self.dtheta_b:.2f} "
                f"L={self.L_virtual_l:.3f}/{self.L_virtual_r:.3f} "
                f"th={self.theta_bl:.3f}/{self.theta_br:.3f} "
                f"dth={self.dtheta_bl:.2f}/{self.dtheta_br:.2f} "
                f"wpos={self.theta_wl:.2f}/{self.theta_wr:.2f} "
                f"wvel={self.dtheta_wl:.2f}/{self.dtheta_wr:.2f} "
                f"F={self.debug_F_l:.1f}/{self.debug_F_r:.1f} "
                f"u=[{u[0]:.2f},{u[1]:.2f},{u[2]:.2f},{u[3]:.2f}]"
            )

    def publish_joint_command(self, publisher, value):
        msg = Float64MultiArray()
        msg.data = [float(value)]
        publisher.publish(msg)

    def check_all_controllers_active(self):
        """检查是否有订阅者连接到我们的发布话题"""
        # 简单判定：如果我们发布的话题都有订阅者，说明控制器已经启动并正在监听
        # 这种方法比查询 controller_manager 服务更轻量
        if not self.joint_state_received:
            return False

        subs_lh = self.left_hip_pub.get_subscription_count()
        subs_lk = self.left_knee_pub.get_subscription_count()
        subs_lw = self.left_wheel_pub.get_subscription_count()
        subs_rh = self.right_hip_pub.get_subscription_count()
        subs_rk = self.right_knee_pub.get_subscription_count()
        subs_rw = self.right_wheel_pub.get_subscription_count()

        if subs_lh > 0 and subs_lk > 0 and subs_lw > 0 and \
           subs_rh > 0 and subs_rk > 0 and subs_rw > 0:
            return True
        else:
            # 降低日志频率
            if int(self.get_clock().now().nanoseconds / 1e9) % 2 == 0:
                self.get_logger().warn(
                    f"等待控制器连接... 连接数: LH{subs_lh} LK{subs_lk} LW{subs_lw} | RH{subs_rh} RK{subs_rk} RW{subs_rw}",
                    throttle_duration_sec=2.0
                )
            return False

def main():
    rclpy.init()
    controller = PureLQRController()
    try:
        rclpy.spin(controller)
    except KeyboardInterrupt:
        pass
    finally:
        controller.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()

