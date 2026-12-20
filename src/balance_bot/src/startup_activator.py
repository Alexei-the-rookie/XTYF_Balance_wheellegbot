#!/usr/bin/python3
import shutil
import subprocess
import time

import rclpy
from controller_manager_msgs.srv import SwitchController
from rclpy.node import Node


class StartupActivator(Node):
    def __init__(self):
        super().__init__('startup_activator')
        self.declare_parameter('controllers', ['joint_state_broadcaster'])
        self.declare_parameter('world_name', 'empty')
        self.declare_parameter('controller_manager', '/controller_manager')
        self.declare_parameter('switch_timeout_sec', 10.0)

        self.controllers = list(self.get_parameter('controllers').value)
        self.world_name = self.get_parameter('world_name').value
        self.controller_manager = self.get_parameter('controller_manager').value
        self.switch_timeout_sec = float(self.get_parameter('switch_timeout_sec').value)

    def activate_and_unpause(self):
        service_name = f'{self.controller_manager.rstrip("/")}/switch_controller'
        client = self.create_client(SwitchController, service_name)
        while not client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info(f'等待 {service_name} 服务...')

        request = SwitchController.Request()
        request.activate_controllers = self.controllers
        request.strictness = SwitchController.Request.BEST_EFFORT
        # 显式给足超时，避免 Gazebo 解除暂停较慢时按默认 1 s 超时退出
        request.timeout.sec = 5
        request.timeout.nanosec = 0
        future = client.call_async(request)

        # 先发出激活请求，再解除 Gazebo 暂停：物理开始前进时控制器已经就绪
        time.sleep(0.5)
        self._unpause_gazebo()

        rclpy.spin_until_future_complete(self, future, timeout_sec=self.switch_timeout_sec)
        if not future.done():
            self.get_logger().error('激活控制器超时')
            return False
        response = future.result()
        if response is None or not response.ok:
            message = '' if response is None else response.message
            self.get_logger().error(f'激活控制器失败: {message}')
            return False
        self.get_logger().info(f'控制器已激活: {", ".join(self.controllers)}')
        return True

    def _unpause_gazebo(self):
        gz = shutil.which('gz')
        if gz is None:
            raise RuntimeError('未找到 gz 可执行文件')
        service = f'/world/{self.world_name}/control'
        result = subprocess.run(
            [gz, 'service', '-s', service,
             '--reqtype', 'gz.msgs.WorldControl', '--reptype', 'gz.msgs.Boolean',
             '--timeout', '3000', '--req', 'pause: false'],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f'解除 Gazebo 暂停失败: {result.stderr or result.stdout}')
        self.get_logger().info('Gazebo 仿真已解除暂停')


def main():
    rclpy.init()
    node = StartupActivator()
    try:
        success = node.activate_and_unpause()
    except Exception as exc:
        node.get_logger().error(f'启动激活失败: {exc}')
        success = False
    finally:
        node.destroy_node()
        rclpy.shutdown()
    raise SystemExit(0 if success else 1)


if __name__ == '__main__':
    main()
