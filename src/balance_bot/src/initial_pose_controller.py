#!/usr/bin/python3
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

        # 状态变量 (左右虚拟腿、轮子、机体姿态)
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

        # 平衡参考在 init_lqr 中根据重力平衡条件确定：
        # L_ref = target_height，theta_ref 使机体水平时 G_phi = 0，
        # 机体俯仰参考为 0；轮子采用速度控制（不反馈绝对位置）。

        # LQR参数（对称虚拟腿倒立摆模型：8 状态、3 输入）
        self.A = None  # 系统矩阵 (8x8)
        self.B = None  # 控制矩阵 (8x3)
        self.Q = None  # 状态权重矩阵 (8x8)
        self.R = None  # 控制权重矩阵 (3x3)
        self.K = None  # LQR增益矩阵 (3x8)

        # 系统物理参数 (System parameters updated)
        self.m_b = 15.0               # 机体质量 [kg]
        self.g = 9.81                 # 重力加速度 [m/s²]
        self.R_w = 0.058              # 轮子半径 [m]
        self.I_b = 0.1125             # 机体对质心俯仰转动惯量 [kg·m²]
        self.I_w = 0.001              # 轮子转动惯量 [kg·m²]

        # 腿部参数（两段腿由虚拟腿坐标 L、theta 反算关节角）
        self.l_thigh = 0.230          # 大腿长 [m]
        self.l_shank = 0.287          # 小腿长 [m]
        self.m_thigh = 1.02           # 大腿质量 [kg]
        self.m_shank = 1.027          # 小腿质量 [kg]
        self.l_thigh_com = 0.115      # 大腿质心到髋关节 [m]
        self.l_shank_com = 0.1435     # 小腿质心到膝关节 [m]
        self.I_thigh = 0.009          # 大腿绕质心 Y 轴惯量 [kg·m²]
        self.I_shank = 0.009          # 小腿绕质心 Y 轴惯量 [kg·m²]
        self.body_com_height = 0.05   # 机体质心在髋关节上方的高度 [m]

        # 虚拟腿相关
        self.target_height = 0.176    # 标称虚拟腿长 [m]
        self.half_wheel_track = 0.175 # 二分之一轮距 [m]
        self.m_w = 0.982              # 轮子质量 [kg]

        self.L_ref = self.target_height
        self.theta_ref = 0.0          # 在 init_lqr 中由重力平衡条件求解

        # 初始折叠姿态（与 URDF xacro 中的初始关节角一致）：
        # 虚拟腿垂直，且长度等于 target_height
        self.initial_knee_angle = math.acos(
            (self.target_height**2 - self.l_thigh**2 - self.l_shank**2)
            / (2.0 * self.l_thigh * self.l_shank))
        self.initial_hip_angle = -math.atan2(
            self.l_shank * math.sin(self.initial_knee_angle),
            self.l_thigh + self.l_shank * math.cos(self.initial_knee_angle))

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
        self.max_knee_torque = 50.0      # 膝关节力矩 [Nm]

        # 移动控制参数
        self.max_linear_speed = 0.80     # 最大前进/后退速度 [m/s]
        self.max_angular_speed = 2.0     # 最大偏航角速度 [rad/s]
        self.max_linear_accel = 1.2      # 线速度加速度上限 [m/s²]
        self.max_angular_accel = 4.0     # 角速度加速度上限 [rad/s²]
        self.max_linear_jerk = 20.0      # 参考加速度变化率上限 [m/s³]
        self.ref_speed_kp = 8.0          # 速度参考模型比例增益 [1/s]
        self.accel_ff_scale = 0.6        # 腿姿/力矩加速度前馈比例
        self.kp_yaw_rate = 3.0           # 偏航角速度 P 增益 [Nm/(rad/s)]
        self.ki_yaw_rate = 4.0           # 偏航角速度 I 增益 [Nm/rad]
        self.max_tw_diff = 6.0           # 差动轮力矩上限 [Nm]
        self.yaw_rate_integral = 0.0     # 偏航角速度误差积分 [rad]
        self.kp_theta_diff = 20.0        # 左右腿虚拟角差 PD 增益 [Nm/rad]
        self.kd_theta_diff = 2.5         # 左右腿虚拟角差速度增益 [Nm·s/rad]

        self.cmd_linear = 0.0            # /cmd_vel 目标线速度 [m/s]
        self.cmd_yaw_rate = 0.0          # /cmd_vel 目标偏航角速度 [rad/s]
        self.v_ref = 0.0                 # 限幅/平滑后的参考线速度 [m/s]
        self.a_ref = 0.0                 # 平滑后的参考线加速度 [m/s²]
        self.yaw_rate_ref = 0.0          # 限幅/斜坡后的参考偏航角速度 [rad/s]
        self.dtheta_w_ref = 0.0          # 平均轮角速度参考 [rad/s]

        # 初始化LQR
        self.init_lqr()

        # 里程计状态
        self.odom_x = 0.0
        self.odom_y = 0.0
        self.odom_counter = 0
        self.imu_orientation = None

        # 创建发布器
        self.left_hip_pub = self.create_publisher(Float64MultiArray, '/left_hip_joint_controller/commands', 10)
        self.left_knee_pub = self.create_publisher(Float64MultiArray, '/left_knee_joint_controller/commands', 10)
        self.left_wheel_pub = self.create_publisher(Float64MultiArray, '/left_wheel_joint_controller/commands', 10)

        self.right_hip_pub = self.create_publisher(Float64MultiArray, '/right_hip_joint_controller/commands', 10)
        self.right_knee_pub = self.create_publisher(Float64MultiArray, '/right_knee_joint_controller/commands', 10)
        self.right_wheel_pub = self.create_publisher(Float64MultiArray, '/right_wheel_joint_controller/commands', 10)
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)

        # 创建订阅器
        self.imu_sub = self.create_subscription(
            Imu,
            '/imu',
            self.imu_callback,
            10)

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
        self.debug_u = np.zeros(3)
        self.debug_F_l = 0.0
        self.debug_F_r = 0.0
        self.debug_Tw_diff = 0.0

        self.get_logger().info("纯LQR轮腿机器人控制器已启动 - 等待所有关节控制器上线...")

    def cmd_vel_callback(self, msg):
        """接收 /cmd_vel 速度命令并限幅"""
        self.cmd_linear = float(np.clip(msg.linear.x, -self.max_linear_speed,
                                        self.max_linear_speed))
        self.cmd_yaw_rate = float(np.clip(msg.angular.z, -self.max_angular_speed,
                                          self.max_angular_speed))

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
        """初始化虚拟腿倒立摆的对称 LQR 控制器"""
        # 参考平衡点：机体水平(phi=0)，虚拟腿倾斜到重力自平衡角度 theta_ref
        self.theta_ref = self._find_theta_ref()
        self.scissor_comp_gain = self._compute_scissor_comp_gain()
        q_ref = [self.L_ref, self.theta_ref, 0.0, 0.0]
        self.A, self.B, G_ref = self._build_full_linear_model(q_ref)
        # 广义力 Q = [2F, 2Tv, 2Tw, 0]，用前馈抵消常值重力项
        self.u_ff = np.array([0.5 * G_ref[0], 0.5 * G_ref[1], 0.0])
        self.accel_ref_gains = self._compute_accel_reference_gains()
        # 状态 = [L误差, Ldot, theta误差, dtheta, theta_w, dtheta_w, phi, dphi]
        # 权重取得较温和，保证 100 Hz 控制周期和 1~2 步延迟下仍稳定。
        # 轮子绝对位置权重设为 0：移动控制采用纯速度环，避免加速时位置误差
        # 累积后造成持续的轮速超调；轮子速度误差仍由 Q[5] 控制。
        # Q[5]=0.01 兼顾响应与 2 步延迟下约 8 Hz 轮速模态的阻尼。
        self.Q = np.diag([100.0, 10.0, 2.5, 0.25, 0.0, 0.01, 5.0, 0.5])
        self.R = np.diag([0.01, 10.0, 1.0])
        try:
            P = solve_continuous_are(self.A, self.B, self.Q, self.R)
            self.K = np.linalg.inv(self.R) @ self.B.T @ P
            self.get_logger().info("LQR增益矩阵计算成功")
            self.get_logger().info(f"K矩阵维度: {self.K.shape} (应为 3x8)")
            self.get_logger().info(
                f"平衡参考: L_ref={self.L_ref:.3f} m, theta_ref={self.theta_ref:.4f} rad, "
                f"u_ff=[F={self.u_ff[0]:.2f} N, Tv={self.u_ff[1]:.2f} Nm]")
            self.validate_lqr()
        except Exception as e:
            self.get_logger().error(f"LQR增益计算失败: {e}")
            self.K = None

    def _virtual_leg_joint_angles(self, L, theta):
        """由虚拟腿长 L 和相对机体倾角 theta 反算物理关节角 (q1, q2)。"""
        c = (L * L - self.l_thigh ** 2 - self.l_shank ** 2) / (
            2.0 * self.l_thigh * self.l_shank)
        c = max(-1.0, min(1.0, c))
        q2 = math.acos(c)
        alpha = math.atan2(self.l_shank * math.sin(q2),
                           self.l_thigh + self.l_shank * math.cos(q2))
        q1 = theta - alpha
        beta = q2 - alpha
        return q1, q2, beta

    def _bodies_state(self, q):
        """返回各刚体在 [L, theta, theta_w, phi] 下的质心位置与绝对转角。"""
        L, th, thw, ph = q
        q1, q2, beta = self._virtual_leg_joint_angles(L, th)
        chi = ph + th + beta + thw
        x_w = self.R_w * chi
        z_w = self.R_w
        x_h = x_w + L * math.sin(ph + th)
        z_h = self.R_w + L * math.cos(ph + th)
        x_b = x_h + self.body_com_height * math.sin(ph)
        z_b = z_h + self.body_com_height * math.cos(ph)
        a_t = ph + q1
        x_t = x_h - self.l_thigh_com * math.sin(a_t)
        z_t = z_h - self.l_thigh_com * math.cos(a_t)
        x_k = x_h - self.l_thigh * math.sin(a_t)
        z_k = z_h - self.l_thigh * math.cos(a_t)
        a_s = ph + q1 + q2
        x_s = x_k - self.l_shank_com * math.sin(a_s)
        z_s = z_k - self.l_shank_com * math.cos(a_s)
        return {
            'body': (x_b, z_b, ph),
            'thigh': (x_t, z_t, a_t),
            'shank': (x_s, z_s, a_s),
            'wheel': (x_w, z_w, chi),
        }

    def _potential(self, q):
        b = self._bodies_state(q)
        z_b = b['body'][1]
        z_t = b['thigh'][1]
        z_s = b['shank'][1]
        z_w = b['wheel'][1]
        return self.g * (self.m_b * z_b
                         + 2.0 * self.m_thigh * z_t
                         + 2.0 * self.m_shank * z_s
                         + 2.0 * self.m_w * z_w)

    def _gravity_vector(self, q):
        """∂V/∂q，q = [L, theta, theta_w, phi]"""
        q = np.asarray(q, dtype=float)
        G = np.zeros(4)
        eps = 1e-6
        for i in range(4):
            dq = np.zeros(4)
            dq[i] = eps
            G[i] = (self._potential(q + dq) - self._potential(q - dq)) / (2.0 * eps)
        return G

    def _find_theta_ref(self):
        """求机体水平时使广义重力力矩 G_phi 为零的虚拟腿倾角 theta_ref。"""
        def g_phi(theta):
            return self._gravity_vector([self.L_ref, theta, 0.0, 0.0])[3]

        lo, hi = -0.6, 0.2
        flo, fhi = g_phi(lo), g_phi(hi)
        if flo * fhi > 0.0:
            self.get_logger().warn("未找到 theta_ref 的根，回退为 0")
            return 0.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            fm = g_phi(mid)
            if flo * fm <= 0.0:
                hi = mid
            else:
                lo = mid
                flo = fm
        return 0.5 * (lo + hi)

    def _compute_accel_reference_gains(self, w_phi=10.0):
        """求解 1 m/s² 加速度对应的准稳态腿姿偏移与前馈输入。

        未知量 z = [dL, dtheta_leg, dphi, dF, dTv, dTw]，令线性化动力学满足
        [Lddot, theta_ddot, theta_w_ddot, phiddot] = [0, 0, 1/R_w, 0]。
        用加权最小范数解：w_phi 较大时主要靠虚拟腿摆动/伸缩改变重心来加速，
        机体俯仰偏移尽量小。
        """
        vel_rows = [1, 3, 5, 7]
        pos_cols = [0, 2, 4, 6]
        Aq = self.A[np.ix_(vel_rows, pos_cols)]
        Bq = self.B[vel_rows, :]
        M = np.hstack([Aq[:, [0, 1, 3]], Bq])
        target = np.array([0.0, 0.0, 1.0 / self.R_w, 0.0])
        W = np.diag([1.0, 1.0, w_phi, 1.0, 1.0, 1.0])
        Winv = np.linalg.inv(W)
        return Winv @ np.linalg.pinv(M @ Winv) @ target

    def _compute_scissor_comp_gain(self):
        """计算差动轮力矩对左右腿剪刀模态的广义力耦合系数。

        在机体高度固定、两轮接地的约束下，虚拟腿角 theta 与轮关节角 theta_w
        满足 theta_w = theta_w(theta)，返回 g = d(theta_w)/d(theta)。
        差动轮力矩 D（右轮 +D、左轮 -D）对剪刀坐标的广义力为 -2*g*D，
        因此需要 T_virtual_diff += g*D 来抵消它对剪刀模态的激励。
        """
        L = self.L_ref
        th = self.theta_ref
        eps = 1e-6
        _, _, beta_p = self._virtual_leg_joint_angles(L + eps, th)
        _, _, beta_m = self._virtual_leg_joint_angles(L - eps, th)
        dbeta_dL = (beta_p - beta_m) / (2.0 * eps)
        H = L * math.cos(th)
        return (-(H / self.R_w) / (math.cos(th) ** 2) - 1.0
                - dbeta_dL * L * math.tan(th))

    def _build_full_linear_model(self, q_ref):
        """在 q_ref 处线性化 4 自由度虚拟腿倒立摆模型。

        广义坐标 q = [L, theta, theta_w, phi]
        输入 u = [F(每条腿), Tv(每条腿), Tw(每个轮子)]
        状态顺序 s = [L, Ldot, theta, dtheta, theta_w, dtheta_w, phi, phi_dot]
        """
        q_ref = np.asarray(q_ref, dtype=float)
        eps = 1e-6

        def deriv(fun, q):
            out = np.zeros(4)
            for i in range(4):
                dq = np.zeros(4)
                dq[i] = eps
                out[i] = (fun(q + dq) - fun(q - dq)) / (2.0 * eps)
            return out

        mass = {'body': self.m_b, 'thigh': self.m_thigh,
                'shank': self.m_shank, 'wheel': self.m_w}
        inertia = {'body': self.I_b, 'thigh': self.I_thigh,
                   'shank': self.I_shank, 'wheel': self.I_w}
        count = {'body': 1, 'thigh': 2, 'shank': 2, 'wheel': 2}

        M = np.zeros((4, 4))
        for name in mass:
            def get_x(q, nm=name):
                return self._bodies_state(q)[nm][0]

            def get_z(q, nm=name):
                return self._bodies_state(q)[nm][1]

            def get_a(q, nm=name):
                return self._bodies_state(q)[nm][2]

            Jx = deriv(get_x, q_ref)
            Jz = deriv(get_z, q_ref)
            E = deriv(get_a, q_ref)
            w = count[name]
            M += w * (mass[name] * (np.outer(Jx, Jx) + np.outer(Jz, Jz))
                      + inertia[name] * np.outer(E, E))

        G = self._gravity_vector(q_ref)
        Kg = np.zeros((4, 4))
        for j in range(4):
            dq = np.zeros(4)
            dq[j] = eps
            Kg[:, j] = (self._gravity_vector(q_ref + dq)
                        - self._gravity_vector(q_ref - dq)) / (2.0 * eps)

        Bq = np.zeros((4, 3))
        Bq[0, 0] = 2.0   # 两条腿的虚拟腿力
        Bq[1, 1] = 2.0   # 两条腿的虚拟腿力矩
        Bq[2, 2] = 2.0   # 两个轮子的力矩

        M_inv = np.linalg.inv(M)
        Aq = -M_inv @ Kg
        Bq_dyn = M_inv @ Bq

        A = np.zeros((8, 8))
        B = np.zeros((8, 3))
        pos_idx = [0, 2, 4, 6]
        vel_idx = [1, 3, 5, 7]
        for i in range(4):
            A[pos_idx[i], vel_idx[i]] = 1.0
            for j in range(4):
                A[vel_idx[i], pos_idx[j]] = Aq[i, j]
            B[vel_idx[i], :] = Bq_dyn[i, :]

        self.M_linear = M
        self.Kg_linear = Kg
        return A, B, G

    def imu_callback(self, msg):
        """处理IMU数据"""
        # 读取线加速度
        self.acc_x = msg.linear_acceleration.x
        self.acc_y = msg.linear_acceleration.y
        self.acc_z = msg.linear_acceleration.z

        # 保存姿态四元数供里程计使用
        self.imu_orientation = (msg.orientation.x, msg.orientation.y,
                                msg.orientation.z, msg.orientation.w)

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
        """获取相对平衡点与当前加速度参考的 8 维 LQR 误差状态"""
        self.update_virtual_leg_states()
        L = 0.5 * (self.L_virtual_l + self.L_virtual_r)
        L_dot = 0.5 * (self.DL_virtual_l + self.DL_virtual_r)
        theta_leg = 0.5 * (self.theta_bl + self.theta_br)
        dtheta_leg = 0.5 * (self.dtheta_bl + self.dtheta_br)
        dtheta_w = 0.5 * (self.dtheta_wl + self.dtheta_wr)
        a_ff = self.accel_ff_scale * self.a_ref
        kL, k_theta, k_phi = self.accel_ref_gains[:3]
        return np.array([
            L - (self.L_ref + kL * a_ff),
            L_dot,
            theta_leg - (self.theta_ref + k_theta * a_ff),
            dtheta_leg,
            0.0,  # 纯速度控制，不反馈轮子绝对位置（Q[4]=0）
            dtheta_w - self.dtheta_w_ref,
            self.theta_b - k_phi * a_ff,
            self.dtheta_b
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

    def _update_motion_reference(self, dt):
        """平滑速度目标，并更新加速度前馈、平均轮速参考与偏航积分"""
        def approach(current, target, max_delta):
            delta = target - current
            if abs(delta) <= max_delta:
                return target
            return current + math.copysign(max_delta, delta)

        # 线速度参考：二阶参考模型 + 加速度/加加速度限制，避免姿态前馈阶跃
        a_des = float(np.clip(self.ref_speed_kp * (self.cmd_linear - self.v_ref),
                              -self.max_linear_accel, self.max_linear_accel))
        a_delta = float(np.clip(a_des - self.a_ref,
                                -self.max_linear_jerk * dt,
                                self.max_linear_jerk * dt))
        self.a_ref += a_delta
        v_new = self.v_ref + self.a_ref * dt
        if ((self.cmd_linear - self.v_ref) * (self.cmd_linear - v_new) <= 0.0
                and abs(a_des) < 0.05):
            v_new = self.cmd_linear
            self.a_ref = 0.0
        self.v_ref = float(np.clip(v_new, -self.max_linear_speed,
                                   self.max_linear_speed))
        self.dtheta_w_ref = self.v_ref / self.R_w

        self.yaw_rate_ref = approach(self.yaw_rate_ref, self.cmd_yaw_rate,
                                     self.max_angular_accel * dt)

        # 偏航角速度误差积分（限幅抗饱和；接近静止时衰减，避免残留差动力矩）
        yaw_err = self.yaw_rate_ref - self.yaw_vel
        if abs(self.yaw_rate_ref) < 0.02 and abs(self.yaw_vel) < 0.02:
            self.yaw_rate_integral *= math.exp(-dt / 0.5)
        else:
            self.yaw_rate_integral += yaw_err * dt
        if self.ki_yaw_rate > 0.0:
            int_limit = self.max_tw_diff / self.ki_yaw_rate
            self.yaw_rate_integral = float(np.clip(
                self.yaw_rate_integral, -int_limit, int_limit))
        else:
            self.yaw_rate_integral = 0.0

    def lqr_control(self, state_error):
        """LQR 计算 + 加速度腿姿前馈 + 虚拟腿力/力矩分配"""
        if self.K is not None:
            u = self.u_ff - self.K @ state_error
            a_ff = self.accel_ff_scale * self.a_ref
            u = u + self.accel_ref_gains[3:6] * a_ff
            self.debug_u = u
            self._apply_virtual_forces(u[0], u[1], u[2])
        else:
            self.fallback_pd_control(state_error)

    def _apply_virtual_forces(self, F, T_virtual, T_wheel):
        """把对称虚拟腿力 F、虚拟腿力矩 Tv、轮子力矩 Tw 映射到六个关节力矩。"""
        # Roll 平衡（左右腿支撑力差）
        F_roll = 1000.0 * self.roll + 50.0 * self.roll_vel

        F_max = 500.0
        F_l = float(np.clip(F - F_roll, -F_max, F_max))
        F_r = float(np.clip(F + F_roll, -F_max, F_max))
        self.debug_F_l = F_l
        self.debug_F_r = F_r

        # 偏航角速度 PI 反馈：右侧轮 +D、左侧轮 -D 产生 +Z 偏航力矩
        Tw_diff = (self.kp_yaw_rate * (self.yaw_rate_ref - self.yaw_vel)
                   + self.ki_yaw_rate * self.yaw_rate_integral)
        Tw_diff = float(np.clip(Tw_diff, -self.max_tw_diff, self.max_tw_diff))
        self.debug_Tw_diff = Tw_diff

        # 反对称模态 PD：左右腿虚拟角差，并前馈抵消差动轮力矩对剪刀模态的激励
        theta_diff = 0.5 * (self.theta_bl - self.theta_br)
        dtheta_diff = 0.5 * (self.dtheta_bl - self.dtheta_br)
        T_v_diff = (-(self.kp_theta_diff * theta_diff
                      + self.kd_theta_diff * dtheta_diff)
                    + self.scissor_comp_gain * Tw_diff)
        T_v_l = T_virtual + T_v_diff
        T_v_r = T_virtual - T_v_diff

        J_l = self.compute_virtual_jacobian(self.theta_bl_joint_pos, self.theta_kl)
        tau_l = J_l.T @ np.array([F_l, T_v_l])
        J_r = self.compute_virtual_jacobian(self.theta_br_joint_pos, self.theta_kr)
        tau_r = J_r.T @ np.array([F_r, T_v_r])

        T_wheel_l = T_wheel - Tw_diff
        T_wheel_r = T_wheel + Tw_diff
        # 左轮轴 +Y，右轮轴 -Y，因此右轮命令取反
        self.cmd_wheel_torque_l = float(T_wheel_l)
        self.cmd_wheel_torque_r = float(-T_wheel_r)

        self.cmd_hip_torque_l = tau_l[0]
        self.cmd_knee_torque_l = tau_l[1]
        self.cmd_hip_torque_r = -tau_r[0]
        self.cmd_knee_torque_r = -tau_r[1]

        self.limit_torques()

    def limit_torques(self):
        self.cmd_wheel_torque_l = np.clip(self.cmd_wheel_torque_l, -self.max_wheel_torque, self.max_wheel_torque)
        self.cmd_wheel_torque_r = np.clip(self.cmd_wheel_torque_r, -self.max_wheel_torque, self.max_wheel_torque)
        self.cmd_hip_torque_l   = np.clip(self.cmd_hip_torque_l,   -self.max_hip_torque,   self.max_hip_torque)
        self.cmd_hip_torque_r   = np.clip(self.cmd_hip_torque_r,   -self.max_hip_torque,   self.max_hip_torque)
        self.cmd_knee_torque_l  = np.clip(self.cmd_knee_torque_l,  -self.max_knee_torque,  self.max_knee_torque)
        self.cmd_knee_torque_r  = np.clip(self.cmd_knee_torque_r,  -self.max_knee_torque,  self.max_knee_torque)


    def fallback_pd_control(self, state_error):
        """备用 PD 控制器 (当 LQR 不可用时)"""
        L_err, L_dot, th_err, dth, th_w, dth_w, phi, dphi = state_error
        F = self.u_ff[0] - 500.0 * L_err - 30.0 * L_dot
        T_virtual = self.u_ff[1] - 10.0 * th_err - 1.0 * dth
        T_wheel = self.u_ff[2] - 20.0 * phi - 2.0 * dphi - 0.2 * dth_w
        self._apply_virtual_forces(F, T_virtual, T_wheel)

    # 检查LQR计算
    def validate_lqr(self):
        """验证LQR增益矩阵的正确性"""
        # 打印系统矩阵特征值
        eigenvalues = np.linalg.eigvals(self.A - self.B @ self.K)
        print(f"闭环系统特征值: {eigenvalues}")

        # 检查是否都在左半平面（轮子绝对位置没有反馈，允许一个零特征值）
        if np.all(np.real(eigenvalues) < -1e-6):
            print("LQR理论上稳定")
        elif np.all(np.real(eigenvalues) <= 1e-6):
            print("LQR除轮子位置零模态外稳定（纯速度控制）")
        else:
            print("LQR理论上不稳定！")


    def _update_odometry(self, dt):
        """使用轮子绝对滚动速度和 IMU 航向积分平面里程计（近似）。"""
        # 轮子绝对绕 +Y 转角速度 = 机体俯仰 + 髋/膝关节转动 + 轮关节相对转动
        chi_dot_l = (self.dtheta_b + self.dtheta_bl_joint_vel
                     + self.dtheta_kl + self.dtheta_wl)
        chi_dot_r = (self.dtheta_b + self.dtheta_br_joint_vel
                     + self.dtheta_kr + self.dtheta_wr)
        v = 0.5 * (chi_dot_l + chi_dot_r) * self.R_w
        self.odom_x += v * math.cos(self.yaw) * dt
        self.odom_y += v * math.sin(self.yaw) * dt
        return v

    def _publish_odometry(self, v):
        odom = Odometry()
        odom.header.stamp = self.get_clock().now().to_msg()
        odom.header.frame_id = 'odom'
        odom.child_frame_id = 'base_link'
        odom.pose.pose.position.x = float(self.odom_x)
        odom.pose.pose.position.y = float(self.odom_y)
        odom.pose.pose.position.z = 0.0
        if self.imu_orientation is not None:
            (odom.pose.pose.orientation.x,
             odom.pose.pose.orientation.y,
             odom.pose.pose.orientation.z,
             odom.pose.pose.orientation.w) = self.imu_orientation
        else:
            odom.pose.pose.orientation.z = math.sin(0.5 * self.yaw)
            odom.pose.pose.orientation.w = math.cos(0.5 * self.yaw)
        odom.twist.twist.linear.x = float(v)
        odom.twist.twist.linear.y = 0.0
        odom.twist.twist.angular.z = float(self.yaw_vel)
        for i in (0, 7, 14, 21, 28, 35):
            odom.pose.covariance[i] = 0.02
            odom.twist.covariance[i] = 0.05
        self.odom_pub.publish(odom)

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

        # 更新移动速度参考与平均轮速参考
        self._update_motion_reference(0.01)

        # 获取当前状态
        state = self.get_state_vector()

        # 计算控制量 (力矩)
        self.lqr_control(state)

        # 更新并发布里程计（20 Hz）
        v_odom = self._update_odometry(0.01)
        self.odom_counter += 1
        if self.odom_counter % 5 == 0:
            self._publish_odometry(v_odom)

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
                f"roll={math.degrees(self.roll):.2f}deg yaw={math.degrees(self.yaw):.2f}deg yawrate={self.yaw_vel:.2f} "
                f"vref={self.v_ref:.2f} aref={self.a_ref:.2f} yawref={self.yaw_rate_ref:.2f} Twdiff={self.debug_Tw_diff:.2f} "
                f"L={self.L_virtual_l:.3f}/{self.L_virtual_r:.3f} "
                f"Ld={self.DL_virtual_l:.2f}/{self.DL_virtual_r:.2f} "
                f"th={self.theta_bl:.3f}/{self.theta_br:.3f} "
                f"dth={self.dtheta_bl:.2f}/{self.dtheta_br:.2f} "
                f"wpos={self.theta_wl:.2f}/{self.theta_wr:.2f} "
                f"wvel={self.dtheta_wl:.2f}/{self.dtheta_wr:.2f} "
                f"F={self.debug_F_l:.1f}/{self.debug_F_r:.1f} "
                f"u=[F={u[0]:.1f},Tv={u[1]:.2f},Tw={u[2]:.2f}]"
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

