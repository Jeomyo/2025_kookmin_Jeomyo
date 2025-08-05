#!/usr/bin/env python3
import rospy
import math
import tf
from sensor_msgs.msg import Imu
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped
from xycar_msgs.msg import XycarMotor
from std_msgs.msg import Bool

class PathFollower:
    def __init__(self):
        rospy.init_node("path_follower")

        self.path = []
        self.yaw = 0.0
        self.prev_target_index = 0
        self.last_path_time = rospy.Time.now()

        # PID gains
        self.kp = 350
        self.ki = 0
        self.kd = 1
        self.integral = 0.0
        self.prev_error = 0.0
        self.is_cone_mode = False

        # 우회전 제어 변수
        self.force_turning = False
        self.force_turning_done = False
        self.turn_start_time = None
        self.force_steer_angle = -40
        self.force_turn_duration = 10.0

        # 2점 경로 누적 카운트
        self.two_point_path_count = 0
        self.FORCE_TURN_TRIGGER_COUNT = 5

        # ROS
        rospy.Subscriber("/center_path_nav", Path, self.path_callback)
        rospy.Subscriber("/imu", Imu, self.imu_callback)
        self.control_pub = rospy.Publisher("/xycar_motor", XycarMotor, queue_size=1)
        self.cone_mode_pub = rospy.Publisher("/is_cone_mode", Bool, queue_size=1)

        self.ctrl_timer = rospy.Timer(rospy.Duration(0.05), self.control_loop)

    def imu_callback(self, msg):
        q = msg.orientation
        _, _, self.yaw = tf.transformations.euler_from_quaternion([q.x, q.y, q.z, q.w])

    def path_callback(self, msg):
        self.path = msg.poses
        self.prev_target_index = 0
        self.last_path_time = rospy.Time.now()

        # 라바콘 모드 ON
        if not self.is_cone_mode:
            self.is_cone_mode = True
            self.cone_mode_pub.publish(Bool(data=True))
            rospy.loginfo("🟢 라바콘 모드 ON")

        # ✅ 경로 길이가 정확히 2일 경우 누적 카운팅
        if len(msg.poses) == 2:
            self.two_point_path_count += 1
            rospy.loginfo(f"📥 2점 경로 수신 ({self.two_point_path_count}/{self.FORCE_TURN_TRIGGER_COUNT})")

    def send_control(self, speed, steer):
        msg = XycarMotor()
        msg.angle = -steer
        msg.speed = speed
        self.control_pub.publish(msg)

    def control_loop(self, event):
        now = rospy.Time.now()

        # ⛔ 라바콘 모드가 꺼져 있으면 아무것도 하지 않음
        if not self.is_cone_mode:
            return

        # ⏱ 라바콘 모드 타임아웃
        if (now - self.last_path_time).to_sec() > 3.0:
            self.is_cone_mode = False
            self.cone_mode_pub.publish(Bool(data=False))
            rospy.loginfo("🔴 라바콘 모드 OFF (타임아웃)")
            return

        if not self.path:
            return
        
        # ↪️ 강제 우회전 중일 때 조향 유지
        if self.force_turning:
            if (now - self.turn_start_time).to_sec() < self.force_turn_duration:
                self.send_control(3.0, self.force_steer_angle)
                rospy.loginfo("↪️ 강제 우회전 유지 중...")
                return
            else:
                self.force_turning = False
                self.force_turning_done = True
                self.is_cone_mode = False
                self.cone_mode_pub.publish(Bool(data=False))
                rospy.loginfo("✅ 강제 우회전 완료. 라바콘 모드 OFF")
                return

        # ✅ 2점 경로 다수 + 현재도 2점 → 강제 우회전 진입
        if (not self.force_turning_done and 
            self.two_point_path_count >= self.FORCE_TURN_TRIGGER_COUNT and 
            len(self.path) == 2):
            self.force_turning = True
            self.turn_start_time = now
            rospy.loginfo("⏩ 2점 경로 다수 + 현재도 2점 → 강제 우회전 진입")
            return

        # ▶️ Pure Pursuit 정상 주행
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
            target = self.path[-1]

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
        steer = max(min(steer, 100), -100)

        speed = 15.0
        self.send_control(speed, steer)
        rospy.loginfo(f"[PP] idx={self.prev_target_index}, α={math.degrees(alpha):.1f}, steer={steer:.2f}")

if __name__ == "__main__":
    try:
        PathFollower()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
