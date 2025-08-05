#!/usr/bin/env python3
import math

import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.time import Time

from sensor_msgs.msg import Imu
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped
from xycar_msgs.msg import XycarMotor
from std_msgs.msg import Bool

from tf_transformations import euler_from_quaternion


class PathFollower(Node):
    def __init__(self):
        super().__init__('path_follower')

        self.path = []
        self.yaw = 0.0
        self.prev_target_index = 0
        self.last_path_time = self.get_clock().now()
        self.turning_override = False

        # PID gains
        self.kp = 350
        self.ki = 0
        self.kd = 1
        self.integral = 0.0
        self.prev_error = 0.0
        self.is_cone_mode = False

        # Subscribers & Publishers
        self.create_subscription(Path, "/center_path_nav", self.path_callback, 10)
        self.create_subscription(Imu, "/imu", self.imu_callback, 10)
        self.control_pub = self.create_publisher(XycarMotor, "/xycar_motor", 10)
        self.cone_mode_pub = self.create_publisher(Bool, "/is_cone_mode", 10)

        # Control loop (20Hz)
        self.create_timer(0.05, self.control_loop)

    def imu_callback(self, msg):
        q = msg.orientation
        _, _, self.yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])

    def path_callback(self, msg):
        self.path = msg.poses
        self.prev_target_index = 0

        # 새 경로 수신 → cone_mode 활성화
        if not self.is_cone_mode:
            self.is_cone_mode = True
            self.cone_mode_pub.publish(Bool(data=True))
            self.get_logger().info("🟢 라바콘 모드 ON")

        self.get_logger().info(f"📅 새 경로 수신: {len(self.path)} 포인트")
        self.last_path_time = self.get_clock().now()

    def send_control(self, speed, steer):
        msg = XycarMotor()
        msg.angle = -steer
        msg.speed = speed
        self.control_pub.publish(msg)

    def turn_complete_log(self):
        self.is_cone_mode = False
        self.turning_override = False
        self.cone_mode_pub.publish(Bool(data=False))
        self.get_logger().info("↪️ 5초 우회전 완료 → 다음 주행 모드로 자동 전환")

    def control_loop(self):
        if not self.is_cone_mode or self.turning_override:
            return

        now = self.get_clock().now()
        # 경로가 2초 이상 수신되지 않았으면 우회전 수행
        if (now - self.last_path_time) > Duration(seconds=2.0):
            self.turning_override = True
            self.send_control(5.0, -50.0)
            self.get_logger().info("🔴 라바콘 모드 OFF → 3초간 우회전 시작")

            # 5초 후 다시 모드 해제
            self.create_timer(5.0, lambda: self.turn_complete_log(), callback_group=None)
            return

        if not self.path or self.prev_target_index >= len(self.path) - 2:
            self.get_logger().info("✅ 경로 끝에 도달. Pure Pursuit 제어 중단.")
            return

        lookahead = 1.5
        target = None

        for i in range(self.prev_target_index, len(self.path)):
            dx = self.path[i].pose.position.x
            dy = self.path[i].pose.position.y
            dist = math.hypot(dx, dy)
            if dist > lookahead:
                target = self.path[i]
                self.prev_target_index = i
                break

        if target is None:
            target = self.path[-1] if self.path else None
            if target is None:
                return

        dx = target.pose.position.x
        dy = target.pose.position.y

        alpha = math.atan2(dy, dx)
        L = 0.3
        steer_angle = math.atan2(2.0 * L * math.sin(alpha), lookahead)

        error = steer_angle
        self.integral += error
        derivative = error - self.prev_error
        self.prev_error = error

        steer = self.kp * error + self.ki * self.integral + self.kd * derivative
        steer = float(max(min(steer, 100), -100)) 

        speed = 15.0
        self.send_control(speed, steer)
        self.get_logger().info(
            f"[PP] target_idx={self.prev_target_index}, yaw={math.degrees(self.yaw):.1f}, alpha={math.degrees(alpha):.1f}, steer={steer:.2f}"
        )


def main(args=None):
    rclpy.init(args=args)
    node = PathFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("🔻 Keyboard Interrupt")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
