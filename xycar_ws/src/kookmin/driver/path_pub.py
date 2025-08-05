#!/usr/bin/env python3
import rospy
import numpy as np
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped
from sklearn.cluster import DBSCAN
from scipy.interpolate import splprep, splev
from visualization_msgs.msg import Marker
from std_msgs.msg import ColorRGBA

class CenterPathFromVehicles:
    def __init__(self):
        rospy.init_node('center_path_from_vehicles')

        self.scan_sub = rospy.Subscriber("/scan", LaserScan, self.scan_callback)
        self.path_pub = rospy.Publisher("/center_path_nav", Path, queue_size=1)
        self.cluster_pub = rospy.Publisher("/clusters_marker", Marker, queue_size=1)

        self.frame_id = "base_link"

    def scan_callback(self, msg: LaserScan):
        # 1. Polar to Cartesian 변환
        ranges = np.array(msg.ranges)
        angles = np.linspace(msg.angle_min, msg.angle_max, len(ranges))

        if len(ranges) == 0:
            return

        xs = ranges * np.cos(angles)
        ys = ranges * np.sin(angles)
        points = np.vstack((xs, ys)).T

        # 2. 전방 영역(x > 1.5m)만 추출
        forward_points = points[points[:, 0] > 1.5]
        if len(forward_points) < 5:
            return

        # 3. DBSCAN으로 두 차량 클러스터 추출
        clustering = DBSCAN(eps=0.3, min_samples=3).fit(forward_points)
        labels = clustering.labels_

        unique_labels = set(labels)
        clusters = [forward_points[labels == l] for l in unique_labels if l != -1]

        if len(clusters) != 2:
            rospy.logwarn(f"[WARN] Detected {len(clusters)} clusters instead of 2")
            return

        # 4. 각 클러스터 중심 계산
        center_1 = np.mean(clusters[0], axis=0)
        center_2 = np.mean(clusters[1], axis=0)
        mid_point = (center_1 + center_2) / 2.0

        # 5. 차량 위치 (0,0) → 중간점까지 곡선 생성
        waypoints = np.array([
            [0.0, 0.0],
            mid_point
        ])
        x, y = waypoints[:, 0], waypoints[:, 1]

        try:
            # 포인트 수에 맞춰 k=1 또는 2로 설정 (에러 방지)
            tck, u = splprep([x, y], s=0, k=min(2, len(x) - 1))
            u_fine = np.linspace(0, 1, 20)
            x_fine, y_fine = splev(u_fine, tck)
        except Exception as e:
            rospy.logwarn(f"[WARN] Spline error: {e}")
            return

        # 6. nav_msgs/Path 메시지 생성 및 퍼블리시
        path = Path()
        path.header.frame_id = self.frame_id
        path.header.stamp = rospy.Time.now()

        for xi, yi in zip(x_fine, y_fine):
            pose = PoseStamped()
            pose.header.frame_id = self.frame_id
            pose.header.stamp = rospy.Time.now()
            pose.pose.position.x = xi
            pose.pose.position.y = yi
            pose.pose.orientation.w = 1.0
            path.poses.append(pose)

        self.path_pub.publish(path)

        if len(clusters) != 2:
            rospy.logwarn(f"[WARN] Detected {len(clusters)} clusters instead of 2")
            return

        self.publish_clusters_marker(clusters)

    def publish_clusters_marker(self, clusters):
        marker = Marker()
        marker.header.frame_id = self.frame_id
        marker.header.stamp = rospy.Time.now()
        marker.ns = "clusters"
        marker.id = 0
        marker.type = Marker.POINTS
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.08
        marker.scale.y = 0.08

        marker.points = []
        marker.colors = []

        color_list = [
            ColorRGBA(1.0, 0.0, 0.0, 1.0),  # 빨강
            ColorRGBA(0.0, 1.0, 0.0, 1.0),  # 초록
            ColorRGBA(0.0, 0.0, 1.0, 1.0),  # 파랑
            ColorRGBA(1.0, 1.0, 0.0, 1.0),  # 노랑
        ]

        for idx, cluster in enumerate(clusters):
            color = color_list[idx % len(color_list)]
            for pt in cluster:
                from geometry_msgs.msg import Point
                p = Point()
                p.x = pt[0]
                p.y = pt[1]
                p.z = 0.0
                marker.points.append(p)
                marker.colors.append(color)

        self.cluster_pub.publish(marker)

    def run(self):
        rospy.loginfo("CenterPathFromVehicles node started")
        rospy.spin()

if __name__ == '__main__':
    try:
        node = CenterPathFromVehicles()
        node.run()
    except rospy.ROSInterruptException:
        pass
