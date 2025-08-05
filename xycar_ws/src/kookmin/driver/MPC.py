#!/usr/bin/env python3
import rospy
import math
import tf
import numpy as np
from casadi import *
from sensor_msgs.msg import Imu
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped
from xycar_msgs.msg import XycarMotor
from std_msgs.msg import Bool

class MPCPathFollower:
    def __init__(self):
        rospy.init_node("mpc_path_follower")

        self.path = []
        self.yaw = 0.0
        self.last_path_time = rospy.Time.now()
        self.prev_target_index = 0
        self.turning_override = False
        self.is_cone_mode = False

        # 차량 상태 (base_link 기준이므로 항상 0)
        self.x = 0.0
        self.y = 0.0
        self.v = 5.0  # 속도 고정
        self.L = 0.3  # 축간거리

        # ROS 통신 설정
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

        if not self.is_cone_mode:
            self.is_cone_mode = True
            self.cone_mode_pub.publish(Bool(data=True))
            rospy.loginfo("🟢 라바콘 모드 ON")

        rospy.loginfo(f"📥 경로 수신: {len(self.path)} 포인트")

    def send_control(self, speed, steer):
        msg = XycarMotor()
        msg.angle = -steer
        msg.speed = speed
        self.control_pub.publish(msg)

    def turn_complete_log(self, event):
        self.is_cone_mode = False
        self.turning_override = False
        self.cone_mode_pub.publish(Bool(data=False))
        rospy.loginfo("↪️ 5초 우회전 완료 → 다음 모드 전환")

    def control_loop(self, event):
        if not self.is_cone_mode:
            return
        if self.turning_override:
            return

        now = rospy.Time.now()
        if (now - self.last_path_time).to_sec() > 2:
            self.turning_override = True
            self.send_control(5.0, -50.0)
            rospy.Timer(rospy.Duration(5.0), self.turn_complete_log, oneshot=True)
            rospy.loginfo("🛑 경로 없음: 5초간 우회전")
            return

        if not self.path or len(self.path) < 10:
            return

        # target_idx = self.find_nearest_index()
        # N = 10  # MPC 예측 지평
        # px = [self.path[i].pose.position.x for i in range(target_idx, min(target_idx + N, len(self.path)))]
        # py = [self.path[i].pose.position.y for i in range(target_idx, min(target_idx + N, len(self.path)))]

        # 새 코드
        px, py = self.extract_horizon_points(self.path, min_gap=0.5, N=10)

        if len(px) < 5:
            rospy.logwarn("❌ Horizon points 부족 — MPC 실행 생략")
            return

        delta = self.solve_mpc(self.x, self.y, self.yaw, self.v, px, py)
        if delta is None:
            return

        steer_deg = math.degrees(delta)
        steer_deg = max(min(steer_deg, 50), -50)

        self.send_control(10.0, steer_deg)
        rospy.loginfo(f"[MPC] steer={steer_deg:.2f}°, yaw={math.degrees(self.yaw):.1f}, horizon_pts={len(px)}")


    def find_nearest_index(self):
        return np.argmin([math.hypot(p.pose.position.x - self.x, p.pose.position.y - self.y) for p in self.path])
    
    def extract_horizon_points(self, path, min_gap=0.5, N=10):
        """
        차량 기준 경로에서 일정 거리(min_gap) 이상 떨어진 N개의 포인트 추출
        """
        px, py = [], []
        prev_x, prev_y = 0.0, 0.0
        count = 0

        for pose in path:
            x = pose.pose.position.x
            y = pose.pose.position.y
            dist = math.hypot(x - prev_x, y - prev_y)

            if dist >= min_gap or count == 0:
                px.append(x)
                py.append(y)
                prev_x, prev_y = x, y
                count += 1

            if count >= N:
                break

        return px, py

    def solve_mpc(self, x0, y0, yaw0, v, ref_x, ref_y, N=10, dt=0.1):
        try:
            opti = Opti()
            x = opti.variable(N+1)
            y = opti.variable(N+1)
            yaw = opti.variable(N+1)
            delta = opti.variable(N)

            opti.subject_to(x[0] == x0)
            opti.subject_to(y[0] == y0)
            opti.subject_to(yaw[0] == yaw0)

            cost = 0
            for t in range(N):
                cost += 20 * (x[t] - ref_x[t])**2 + 20 * (y[t] - ref_y[t])**2 + 0.05 * delta[t]**2
                opti.subject_to(x[t+1] == x[t] + v * cos(yaw[t]) * dt)
                opti.subject_to(y[t+1] == y[t] + v * sin(yaw[t]) * dt)
                opti.subject_to(yaw[t+1] == yaw[t] + v / self.L * tan(delta[t]) * dt)
                opti.subject_to(delta[t] <= np.deg2rad(40))
                opti.subject_to(delta[t] >= -np.deg2rad(40))

            opti.minimize(cost)
            opti.solver("ipopt", {"print_time": False}, {"print_level": 0})
            sol = opti.solve()

            return sol.value(delta[0])
        except Exception as e:
            rospy.logwarn(f"❌ MPC 최적화 실패: {e}")
            return None

if __name__ == "__main__":
    try:
        MPCPathFollower()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
