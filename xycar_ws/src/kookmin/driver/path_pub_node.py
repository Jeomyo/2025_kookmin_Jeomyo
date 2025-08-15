#=====================================================#
#ros2 버전 라바콘 경로 생성#
#!/usr/bin/env python3
import math
import numpy as np

from rclpy.node import Node
import rclpy
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import LaserScan
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import Path

from scipy.interpolate import splprep, splev

class ConeBoundaryBuilder(Node):
    def __init__(self):
        super().__init__('cone_boundary_builder')

        self.sub = self.create_subscription(
            LaserScan,
            '/filtered_scan',
            self.scan_callback,
            qos_profile_sensor_data  # ← 이거 추가!
        )
        self.left_pub = self.create_publisher(Marker, "/left_boundary", 1)
        self.right_pub = self.create_publisher(Marker, "/right_boundary", 1)
        self.center_pub = self.create_publisher(Marker, "/center_path", 1)
        self.center_path_pub = self.create_publisher(Path, "/center_path_nav", 1)
        self.pair_marker_pub = self.create_publisher(Marker, "/initial_pair", 1)


        self.min_range = 0.0
        self.max_range = 2.0
        self.frame_id = "base_link"

        self.lidar_offset_x = 0.0
        self.lidar_offset_y = 0.0

    def is_close(self, p1, p2, tol=1e-3):
        return abs(p1[0] - p2[0]) < tol and abs(p1[1] - p2[1]) < tol

    def compute_angle(self, v1, v2):
        dot = v1[0] * v2[0] + v1[1] * v2[1]
        norm1 = math.hypot(*v1)
        norm2 = math.hypot(*v2)
        if norm1 == 0 or norm2 == 0:
            return math.pi
        cos_theta = max(min(dot / (norm1 * norm2), 1.0), -1.0)
        return math.acos(cos_theta)

    def expand_boundary(self, candidates, start):
        path = [start]
        used = [start]
        prev = None
        curr = start

        MAX_TURN_RAD = math.radians(70.0)

        while True:
            best_score = float('inf')
            best_point = None
            forced_point = None  # ★ 강제 연결할 점

            for pt in candidates:
                if any(self.is_close(pt, u) for u in used):
                    continue
                if pt[0] < curr[0]:
                    continue

                vec_to_pt = (pt[0] - curr[0], pt[1] - curr[1])
                dist = math.hypot(*vec_to_pt)

                # ★ 0.38~0.42m이면 무조건 연결
                if 0.38 < dist < 0.42:
                    forced_point = pt
                    break  # 바로 확정

                if dist > 1.0:
                    continue

                if prev is not None:
                    prev_dir = (curr[0] - prev[0], curr[1] - prev[1])
                    angle = self.compute_angle(prev_dir, vec_to_pt)
                    if angle > MAX_TURN_RAD:
                        continue
                else:
                    angle = 0.0

                score = dist + 3.0 * angle

                if score < best_score:
                    best_score = score
                    best_point = pt

            # ★ 강제 연결 우선
            if forced_point is not None:
                chosen = forced_point
            else:
                chosen = best_point

            if chosen is None:
                break

            path.append(chosen)
            used.append(chosen)
            prev = curr
            curr = chosen

        return path


    def find_best_initial_pair(self, points, dist_threshold=1.0):
        best_score = -float('inf')
        best_pair = None
        for i in range(len(points)):
            for j in range(i + 1, len(points)):
                p1, p2 = points[i], points[j]
                center = ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)
                dist_to_robot = math.hypot(center[0], center[1])
                if dist_to_robot > dist_threshold:
                    continue
                y_diff = abs(p1[1] - p2[1])
                x_diff = abs(p1[0] - p2[0])
                if 0.7 <= y_diff <= 1.1 and x_diff < 0.2:
                    score = y_diff - 0.5 * x_diff
                    if score > best_score:
                        best_score = score
                        left = p1 if p1[1] > p2[1] else p2
                        right = p2 if p1[1] > p2[1] else p1
                        best_pair = (left, right)
        return best_pair

    def compute_center_path(self, left_path, right_path):
        min_len = min(len(left_path), len(right_path))
        center_path = []
        for i in range(min_len):
            x = (left_path[i][0] + right_path[i][0]) / 2.0
            y = (left_path[i][1] + right_path[i][1]) / 2.0
            center_path.append((x, y))
        return center_path

    def ensure_path_starts_at_origin(self, path):
        if len(path) < 1:
            return [(0.0, 0.0)]
        return [(0.0, 0.0)] + path

    def smooth_path(self, path, num_points=None):
        if len(path) < 4:
            return path
        if num_points is None:
            num_points = len(path) * 3
        x = [p[0] for p in path]
        y = [p[1] for p in path]
        tck, _ = splprep([x, y], s=1.0, k=3)
        u_fine = np.linspace(0, 1, num_points)
        x_fine, y_fine = splev(u_fine, tck)
        return list(zip(x_fine, y_fine))

    # (A) 헬퍼: 프레임 클리어
    def clear_markers(self, pub, frame_id, stamp):
        m = Marker()
        m.header.frame_id = frame_id
        m.header.stamp = stamp
        m.action = Marker.DELETEALL
        pub.publish(m)

    # (B) 마커 퍼블리시: frame_id, stamp 인자로 받도록 변경
    def publish_marker(self, path, pub, color, frame_id, stamp):
        m = Marker()
        m.header.frame_id = frame_id
        m.header.stamp = stamp
        m.ns = "cone_path"; m.id = 0
        m.type = Marker.LINE_STRIP; m.action = Marker.ADD
        m.scale.x = 0.05
        m.color.r, m.color.g, m.color.b, m.color.a = color[0], color[1], color[2], 1.0
        m.lifetime.sec = 0
        m.points = [Point(x=pt[0], y=pt[1], z=0.0) for pt in path]
        pub.publish(m)

    def visualize_initial_pair(self, p1, p2, frame_id, stamp):
        m = Marker()
        m.header.frame_id = frame_id
        m.header.stamp = stamp
        m.ns = "initial_pair"; m.id = 0
        m.type = Marker.LINE_STRIP; m.action = Marker.ADD
        m.scale.x = 0.1
        m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.0, 1.0, 1.0
        m.lifetime.sec = 1
        m.points = [Point(x=p1[0], y=p1[1], z=0.0), Point(x=p2[0], y=p2[1], z=0.0)]
        self.pair_marker_pub.publish(m)

    def publish_path(self, path_points, frame_id, stamp):
        path_msg = Path()
        path_msg.header.frame_id = frame_id
        path_msg.header.stamp = stamp
        for pt in path_points:
            pose = PoseStamped()
            pose.header.frame_id = frame_id
            pose.header.stamp = stamp
            pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = pt[0], pt[1], 0.0
            pose.pose.orientation.w = 1.0
            path_msg.poses.append(pose)
        self.center_path_pub.publish(path_msg)


    def apply_manual_offset(self, path):
        return [(x + self.lidar_offset_x, y + self.lidar_offset_y) for x, y in path]

    def scan_callback(self, msg):

        frame_id = msg.header.frame_id
        stamp = msg.header.stamp
        points = []
        angle_min = msg.angle_min
        angle_increment = msg.angle_increment
        for i, r in enumerate(msg.ranges):
            if self.min_range < r < self.max_range:
                angle = angle_min + i * angle_increment
                x = r * math.cos(angle)
                y = r * math.sin(angle)
                if x > 0:
                    points.append((x, y))

        if len(points) < 6:
            return

        best_pair = self.find_best_initial_pair(points, dist_threshold=0.2)
        if not best_pair:
            self.get_logger().info("🔍 No valid cone pair found within 1.0m. Retrying with 3.0m range...")
            best_pair = self.find_best_initial_pair(points, dist_threshold=0.4)
            if not best_pair:
                self.get_logger().info("❌ No valid cone pair found even with 3.0m range.")
                best_pair = self.find_best_initial_pair(points, dist_threshold=0.6)
                if not best_pair:
                    self.get_logger().info("❌ No valid cone pair found even with 5.0m range.")
                    return

        if best_pair:
            self.visualize_initial_pair(best_pair[0], best_pair[1], frame_id, stamp)
            
        right_path = self.expand_boundary(points, best_pair[1])      # 오른쪽 먼저
        used_set = right_path
        remaining_points = [pt for pt in points if not any(self.is_close(pt, u) for u in used_set)]
        left_path = self.expand_boundary(remaining_points, best_pair[0])  # 왼쪽 나중

        center_path = self.compute_center_path(left_path, right_path)
        center_path = self.ensure_path_starts_at_origin(center_path)
        smooth_center_path = self.smooth_path(center_path)

        left_path_offset = self.apply_manual_offset(left_path)
        right_path_offset = self.apply_manual_offset(right_path)
        center_path_offset = self.apply_manual_offset(smooth_center_path)


        self.publish_marker(left_path_offset,  self.left_pub,  (1.0, 0.5, 0.0), frame_id, stamp)
        self.publish_marker(right_path_offset, self.right_pub, (0.0, 0.5, 1.0), frame_id, stamp)
        self.publish_marker(center_path_offset,self.center_pub, (1.0, 1.0, 1.0), frame_id, stamp)
        self.publish_path(center_path_offset, frame_id, stamp)

def main(args=None):
    rclpy.init(args=args)
    node = ConeBoundaryBuilder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Keyboard interrupt, shutting down node.")
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
