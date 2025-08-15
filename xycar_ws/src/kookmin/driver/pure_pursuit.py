#!/usr/bin/env python3
import math

import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
# ✅ Humble (및 이후 버전)에서 올바른 임포트
from rcl_interfaces.msg import SetParametersResult


from sensor_msgs.msg import Imu
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Bool, Float32MultiArray

from tf_transformations import euler_from_quaternion


class PathFollower(Node):
    def __init__(self):
        super().__init__('path_follower')

        # ── 상태 ───────────────────────────────────────────────
        self.path = []
        self.yaw = 0.0
        self.prev_target_index = 0
        self.last_path_time = self.get_clock().now()
        self.turning_override = False
        self.integral = 0.0
        self.prev_error = 0.0
        self.is_cone_mode = False

        # ── 파라미터 (런타임 변경 가능) ───────────────────────
        # PID
        self.declare_parameter('kp', 350.0)
        self.declare_parameter('ki', 1.0)
        self.declare_parameter('kd', 1.0)

        # 차량/PP
        self.declare_parameter('wheelbase', 0.33)           # L
        self.declare_parameter('lookahead', 0.8)           # Ld(설정값)
        self.declare_parameter('use_measured_lookahead', False)

        # ▶ 안정화 핵심: 기준점을 뒤로 미는 오프셋(+값일수록 뒤)
        self.declare_parameter('anchor_offset', 0.0)       # m

        # 주행
        self.declare_parameter('speed', 5.0)
        self.declare_parameter('max_steer', 100.0)

        # 캐시
        self.kp = float(self.get_parameter('kp').value)
        self.ki = float(self.get_parameter('ki').value)
        self.kd = float(self.get_parameter('kd').value)
        self.wheelbase = float(self.get_parameter('wheelbase').value)
        self.lookahead = float(self.get_parameter('lookahead').value)
        self.use_measured_lookahead = bool(self.get_parameter('use_measured_lookahead').value)
        self.anchor_offset = float(self.get_parameter('anchor_offset').value)
        self.speed = float(self.get_parameter('speed').value)
        self.max_steer = float(self.get_parameter('max_steer').value)

        self.add_on_set_parameters_callback(self._on_param_update)

        # ── 통신 ───────────────────────────────────────────────
        self.create_subscription(Path, "/center_path_nav", self.path_callback, 10)
        self.create_subscription(Imu, "/imu", self.imu_callback, 10)

        # 모터 퍼블리셔: Float32MultiArray [angle, speed]
        self.control_pub = self.create_publisher(Float32MultiArray, "/xycar_motor", 10)
        self.cone_mode_pub = self.create_publisher(Bool, "/is_cone_mode", 10)

        # 제어 루프 (20Hz)
        self.create_timer(0.05, self.control_loop)

    # 파라미터 업데이트 콜백
    def _on_param_update(self, params):
        for p in params:
            if p.name == 'kp': self.kp = float(p.value)
            elif p.name == 'ki': self.ki = float(p.value)
            elif p.name == 'kd': self.kd = float(p.value)
            elif p.name == 'wheelbase': self.wheelbase = float(p.value)
            elif p.name == 'lookahead': self.lookahead = float(p.value)
            elif p.name == 'use_measured_lookahead': self.use_measured_lookahead = bool(p.value)
            elif p.name == 'anchor_offset': self.anchor_offset = float(p.value)
            elif p.name == 'speed': self.speed = float(p.value)
            elif p.name == 'max_steer': self.max_steer = float(p.value)
        return SetParametersResult(successful=True)

    def imu_callback(self, msg: Imu):
        q = msg.orientation
        _, _, self.yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])

    def path_callback(self, msg: Path):
        self.path = msg.poses
        self.prev_target_index = 0

        # 새 경로 수신 → cone_mode 활성화
        if not self.is_cone_mode:
            self.is_cone_mode = True
            self.cone_mode_pub.publish(Bool(data=True))
            self.get_logger().info("🟢 라바콘 모드 ON")

        self.get_logger().info(f"📅 새 경로 수신: {len(self.path)} 포인트")
        self.last_path_time = self.get_clock().now()

    def send_control(self, speed: float, steer: float):
        """
        Float32MultiArray 포맷: data = [angle, speed]
        기존 관례에 맞춰 angle = -steer 로 전송
        """
        msg = Float32MultiArray()
        msg.data = [float(-steer), float(speed)]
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
            self.send_control(5.0, 50.0)
            self.get_logger().info("🔴 라바콘 모드 OFF → 5초간 우회전 시작")
            self.create_timer(5.0, self.turn_complete_log)
            return

        if not self.path or self.prev_target_index >= len(self.path) - 2:
            self.get_logger().info("✅ 경로 끝에 도달. Pure Pursuit 제어 중단.")
            return

        # ── 목표점 선택 (anchor_offset 반영) ───────────────────
        Ld_set = self.lookahead
        anchor = self.anchor_offset

        target: PoseStamped | None = None
        Ld_meas = None

        for i in range(self.prev_target_index, len(self.path)):
            dx = self.path[i].pose.position.x
            dy = self.path[i].pose.position.y
            # 원점을 뒤로 anchor만큼 민 것처럼 거리 계산
            dist_from_anchor = math.hypot(dx - anchor, dy)
            if dist_from_anchor > Ld_set:
                target = self.path[i]
                Ld_meas = dist_from_anchor
                self.prev_target_index = i
                break

        if target is None:
            target = self.path[-1] if self.path else None
            if target is None:
                return
            dx = target.pose.position.x
            dy = target.pose.position.y
            Ld_meas = math.hypot(dx - anchor, dy)

        # ── 조향 계산 (anchor_offset 반영) ─────────────────────
        dx = target.pose.position.x
        dy = target.pose.position.y

        # 뒤로 민 원점 기준 각도
        alpha = math.atan2(dy, (dx - anchor))

        # Pure Pursuit 곡률
        L = self.wheelbase
        Ld = Ld_meas if self.use_measured_lookahead else Ld_set
        steer_angle = math.atan2(2.0 * L * math.sin(alpha), Ld)

        # ── PID(미세 보정) ────────────────────────────────────
        error = steer_angle
        self.integral += error
        derivative = error - self.prev_error
        self.prev_error = error

        steer = self.kp * error + self.ki * self.integral + self.kd * derivative
        steer = max(min(steer, self.max_steer), -self.max_steer)

        self.send_control(self.speed, steer)
        self.get_logger().info(
            f"[PP] idx={self.prev_target_index}, yaw={math.degrees(self.yaw):.1f}, "
            f"alpha={math.degrees(alpha):.1f}, steer={steer:.2f}, "
            f"Ld({'meas' if self.use_measured_lookahead else 'set'})={Ld:.2f}, anchor={anchor:.2f}"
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
