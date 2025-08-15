#!/usr/bin/env python3
import math
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from visualization_msgs.msg import Marker

from scipy.spatial import KDTree


class ConeOnlyMergedScan(Node):
    """
    /scan -> (안전지대 제외) 세그멘테이션 -> PCA 스팬으로 라바콘만 선별
          -> KDTree 반경 병합(라바콘 후보 + ✨안전지대 포인트도 포함)
          -> /filtered_scan 퍼블리시 (라바콘만, 나머지 Inf)
          -> /filter_exclusion_zone 마커 퍼블리시
    """

    def __init__(self):
        super().__init__('cone_only_merged_scan')

        # ---- 파라미터 ----
        self.declare_parameter("input_topic", "/scan")
        self.declare_parameter("output_topic", "/filtered_scan")

        self.declare_parameter("min_range", 0.05)
        self.declare_parameter("max_range", -1.0)     # <=0 이면 센서 range_max 사용

        self.declare_parameter("max_jump", 0.2)       # 인접점 분할 임계(m)
        self.declare_parameter("min_pts", 1)          # 세그멘트 최소 점 개수
        self.declare_parameter("cone_span_max", 0.1)  # 라바콘 최대 스팬(m)
        self.declare_parameter("log_clusters", False)

        self.declare_parameter("merge_radius", 0.2)   # 병합 반경
        self.declare_parameter("min_cluster_size", 1) # 병합 최소 점 개수

        # ✨ 안전지대(네모박스) — 세그멘테이션에서만 제외, KD 병합에는 포함
        self.declare_parameter("exclusion_enabled", True)
        self.declare_parameter("exclusion_x_min", 0.0)
        self.declare_parameter("exclusion_x_max", 1.0)
        self.declare_parameter("exclusion_y_half", 0.6)  # |y| < y_half
        self.declare_parameter("zone_z", 0.02)            # 시각화 두께

        # ---- 읽기 ----
        self.input_topic      = self.get_parameter("input_topic").value
        self.output_topic     = self.get_parameter("output_topic").value
        self.min_range        = float(self.get_parameter("min_range").value)
        self.max_range        = float(self.get_parameter("max_range").value)
        self.max_jump         = float(self.get_parameter("max_jump").value)
        self.min_pts          = int(self.get_parameter("min_pts").value)
        self.cone_span_max    = float(self.get_parameter("cone_span_max").value)
        self.log_clusters     = bool(self.get_parameter("log_clusters").value)
        self.merge_radius     = float(self.get_parameter("merge_radius").value)
        self.min_cluster_size = int(self.get_parameter("min_cluster_size").value)

        self.exclusion_enabled = bool(self.get_parameter("exclusion_enabled").value)
        self.ex_xmin = float(self.get_parameter("exclusion_x_min").value)
        self.ex_xmax = float(self.get_parameter("exclusion_x_max").value)
        self.ex_yh   = float(self.get_parameter("exclusion_y_half").value)
        self.zone_z  = float(self.get_parameter("zone_z").value)

        # ---- IO ----
        self.sub_scan = self.create_subscription(
            LaserScan, self.input_topic, self.scan_cb, qos_profile_sensor_data
        )
        self.pub_scan = self.create_publisher(LaserScan, self.output_topic, qos_profile_sensor_data)
        self.pub_zone = self.create_publisher(Marker, "/filter_exclusion_zone", 1)

        self.get_logger().info(
            f"[ConeOnlyMergedScan] in={self.input_topic} -> out={self.output_topic} | "
            f"max_jump={self.max_jump:.2f}, min_pts={self.min_pts}, cone_span_max={self.cone_span_max:.2f}, "
            f"merge_radius={self.merge_radius:.2f}, min_cluster_size={self.min_cluster_size} | "
            f"exclusion={'ON' if self.exclusion_enabled else 'OFF'} "
            f"x∈({self.ex_xmin:.2f},{self.ex_xmax:.2f}), |y|<{self.ex_yh:.2f} (seg-only)"
        )

    # ---- 안전지대 체크 (세그멘테이션 제외용) ----
    def _in_exclusion(self, x, y):
        if not self.exclusion_enabled:
            return False
        return (self.ex_xmin < x < self.ex_xmax) and (abs(y) < self.ex_yh)

    # ---- LaserScan -> 유효점 (i, x, y) (세그멘테이션 제외 여부는 여기서 결정 X) ----
    def scan_to_points_all(self, msg: LaserScan):
        """세그멘테이션 제외 여부와 무관하게 유효 (i,x,y) 전부 반환"""
        pts = []
        ang0 = msg.angle_min
        inc  = msg.angle_increment
        rmin = max(self.min_range, msg.range_min)
        rmax_sensor = msg.range_max if msg.range_max > 0 else float("inf")
        rmax = rmax_sensor if self.max_range <= 0 else min(rmax_sensor, self.max_range)

        for i, r in enumerate(msg.ranges):
            if rmin < r < rmax and not math.isinf(r) and not math.isnan(r):
                a = ang0 + i * inc
                x = r * math.cos(a)
                y = r * math.sin(a)
                pts.append((i, x, y))
        return pts

    # ---- 인접거리 세그멘테이션 ----
    def segment(self, pts):
        clusters = []
        if not pts:
            return clusters
        cur = [pts[0]]
        prev = pts[0]
        for p in pts[1:]:
            if math.hypot(p[1]-prev[1], p[2]-prev[2]) > self.max_jump:
                if len(cur) >= self.min_pts:
                    clusters.append(cur)
                cur = [p]
            else:
                cur.append(p)
            prev = p
        if len(cur) >= self.min_pts:
            clusters.append(cur)
        return clusters

    # ---- PCA 주축 스팬 ----
    @staticmethod
    def pca_span(cluster_xyz):
        if len(cluster_xyz) <= 1:
            return 0.0
        XY = np.array([(x, y) for (_, x, y) in cluster_xyz], dtype=float)
        mean = XY.mean(axis=0)
        Xc = XY - mean
        cov = (Xc.T @ Xc) / max(len(XY) - 1, 1)
        evals, evecs = np.linalg.eigh(cov)  # 작은값→큰값
        v1 = evecs[:, 1]
        s = Xc @ v1
        return float(s.max() - s.min())

    def scan_cb(self, msg: LaserScan):
        # 0) 안전지대 마커
        self._publish_zone_marker(msg)

        # 1) 모든 유효 포인트
        pts_all = self.scan_to_points_all(msg)
        if not pts_all:
            self._publish_inf(msg)
            return

        # ✨ 1-1) 세그멘테이션 입력은 '안전지대 제외'
        pts_for_seg = [(i,x,y) for (i,x,y) in pts_all if not self._in_exclusion(x,y)]

        # 2) 세그멘테이션 (안전지대 제외된 집합)
        clusters = self.segment(pts_for_seg)

        # 3) 라바콘 판정 → 후보 점 수집
        cone_points = []  # (x,y)
        if self.log_clusters:
            logs = []
        for C in clusters:
            w = self.pca_span(C)
            if w <= self.cone_span_max:
                cone_points.extend([(x, y) for (_, x, y) in C])
            if self.log_clusters:
                logs.append(f"n={len(C):>3}  w={w:>5.2f}  cone={w<=self.cone_span_max}")
        if self.log_clusters and clusters:
            self.get_logger().info("[cone_merge] clusters=" + str(len(clusters)) + "\n  " + "\n  ".join(logs))

        # ✨ 3-1) 안전지대 포인트를 KD 병합 후보에 '추가' (세그멘테이션을 거치지 않았더라도)
        if self.exclusion_enabled:
            excl_pts_xy = [(x, y) for (_,x,y) in pts_all if self._in_exclusion(x,y)]
            cone_points.extend(excl_pts_xy)

        # 4) KDTree 병합 (후보가 없으면 Inf)
        if not cone_points:
            self._publish_inf(msg)
            return

        tree = KDTree(cone_points)
        visited = set()
        merged_points = []

        for i, pt in enumerate(cone_points):
            if i in visited:
                continue
            idxs = tree.query_ball_point(pt, r=self.merge_radius)
            idxs = [j for j in idxs if j not in visited]
            if len(idxs) < self.min_cluster_size:
                visited.update(idxs)
                continue
            cluster = [cone_points[j] for j in idxs]
            visited.update(idxs)
            avg_x = sum(p[0] for p in cluster) / len(cluster)
            avg_y = sum(p[1] for p in cluster) / len(cluster)
            merged_points.append((avg_x, avg_y))

        # 5) LaserScan으로 되돌리기 (라바콘만 값, 나머지는 Inf)
        N = len(msg.ranges)
        filtered_ranges = [float('inf')] * N
        angle_min = msg.angle_min
        angle_inc = msg.angle_increment

        for x, y in merged_points:
            # ✨ 이전 버전과 달리, 안전지대라고 해서 출력에서 제외하지 않음
            r = math.hypot(x, y)
            angle = math.atan2(y, x)
            idx = int((angle - angle_min) / angle_inc)
            if 0 <= idx < N:
                filtered_ranges[idx] = min(filtered_ranges[idx], r)

        out = LaserScan()
        out.header = msg.header
        out.angle_min = msg.angle_min
        out.angle_max = msg.angle_max
        out.angle_increment = msg.angle_increment
        out.time_increment = msg.time_increment
        out.scan_time = msg.scan_time
        out.range_min = msg.range_min
        out.range_max = msg.range_max
        out.ranges = filtered_ranges
        Nint = len(msg.intensities)
        out.intensities = list(msg.intensities) if Nint == N else [0.0] * N

        self.pub_scan.publish(out)

    # ---- 안전지대 마커 ----
    def _publish_zone_marker(self, msg: LaserScan):
        m = Marker()
        m.header.frame_id = msg.header.frame_id
        m.header.stamp = msg.header.stamp
        m.ns = "filter_exclusion_zone"
        m.id = 0
        m.type = Marker.CUBE
        m.action = Marker.ADD

        cx = (self.ex_xmin + self.ex_xmax) / 2.0
        cy = 0.0
        cz = self.zone_z / 2.0

        m.pose.position.x = cx
        m.pose.position.y = cy
        m.pose.position.z = cz
        m.pose.orientation.w = 1.0

        m.scale.x = max(self.ex_xmax - self.ex_xmin, 0.001)
        m.scale.y = max(self.ex_yh * 2.0, 0.001)
        m.scale.z = max(self.zone_z, 0.001)

        # 반투명 시안
        m.color.r, m.color.g, m.color.b, m.color.a = 0.0, 1.0, 1.0, 0.25
        if not self.exclusion_enabled:
            m.color.a = 0.1

        m.lifetime.sec = 0
        self.pub_zone.publish(m)

    def _publish_inf(self, msg: LaserScan):
        out = LaserScan()
        out.header = msg.header
        out.angle_min = msg.angle_min
        out.angle_max = msg.angle_max
        out.angle_increment = msg.angle_increment
        out.time_increment = msg.time_increment
        out.scan_time = msg.scan_time
        out.range_min = msg.range_min
        out.range_max = msg.range_max
        N = len(msg.ranges)
        out.ranges = [float('inf')] * N
        Nint = len(msg.intensities)
        out.intensities = list(msg.intensities) if Nint == N else [0.0] * N
        self.pub_scan.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = ConeOnlyMergedScan()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
