# nano lqr_control.launch.py
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch_ros.parameter_descriptions import ParameterValue

def generate_launch_description():
    pkg_share = FindPackageShare('balance_bot').find('balance_bot')

    # 使用带传感器的URDF
    urdf_file = os.path.join(pkg_share, 'urdf', 'bot_with_sensors.xacro')

    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                get_package_share_directory('ros_gz_sim'),
                'launch',
                'gz_sim.launch.py'
            ])
        ]),
        launch_arguments={'gz_args': 'empty.sdf'}.items()
    )

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{
            'use_sim_time': True,
            'robot_description': ParameterValue(Command(['xacro ', urdf_file]), value_type=str)
        }]
    )


    spawn_entity = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-name', 'wheel_leg_robot',
            '-topic', 'robot_description',
            '-x', '0.0', '-y', '0.0', '-z', '0.234'
        ]
    )

    # Bridge Gazebo IMU and Clock to ROS
    # Bridge both /clock and /world/empty/clock to ensure we catch the sim time
    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/imu@sensor_msgs/msg/Imu[gz.msgs.IMU',
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'
        ],
        output='screen'
    )

    # Event handler to spawn controllers after the robot is spawned
    from launch.actions import RegisterEventHandler
    from launch.event_handlers import OnProcessExit

    controllers = [
        'joint_state_broadcaster',
        'left_hip_joint_controller',
        'left_knee_joint_controller',
        'left_wheel_joint_controller',
        'right_hip_joint_controller',
        'right_knee_joint_controller',
        'right_wheel_joint_controller'
    ]

    # Gazebo 以暂停状态启动：先加载并配置控制器，避免机器人在控制上线前倒下
    configure_controllers = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['--inactive'] + controllers,
        parameters=[{'use_sim_time': True}],
        output='screen'
    )

    # 发出激活请求后再解除 Gazebo 暂停，保证控制循环接手时机器人姿态未变
    startup_activator = Node(
        package='balance_bot',
        executable='startup_activator.py',
        output='screen',
        parameters=[{'controllers': controllers}]
    )

    # Delay start of controllers until "create" (spawn_entity) finishes
    delay_controllers_after_spawn = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=spawn_entity,
            on_exit=[configure_controllers]
        )
    )

    activate_controllers_after_configure = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=configure_controllers,
            on_exit=[startup_activator]
        )
    )

    # 使用纯LQR控制器
    lqr_controller = Node(
        package='balance_bot',
        executable='initial_pose_controller.py',
        output='screen',
        parameters=[{'use_sim_time': True}]
    )

    # 键盘控制（可选）
    teleop_twist_keyboard = Node(
        package='teleop_twist_keyboard',
        executable='teleop_twist_keyboard',
        name='teleop_twist_keyboard',
        output='screen',
        prefix='xterm -e'
    )

    return LaunchDescription([
        gazebo_launch,
        robot_state_publisher,
        spawn_entity,
        bridge,
        delay_controllers_after_spawn,
        activate_controllers_after_configure,
        lqr_controller,
        teleop_twist_keyboard,
    ])