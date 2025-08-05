import cv2
import rospy
import numpy as np
import torch
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

class LaneVehicleAnalyzer:
    def __init__(self):
        rospy.init_node('lane_vehicle_analyzer', anonymous=True)
        self.bridge = CvBridge()
        self.image = np.empty(shape=[0])
        rospy.Subscriber("/usb_cam/image_raw", Image, self.img_callback)

        self.model = torch.hub.load('ultralytics/yolov5', 'yolov5n', pretrained=True)
        self.model.to('cpu')
        self.model.conf = 0.3
        self.model.classes = [2, 5, 7]  # car, bus, truck

    def img_callback(self, data):
        try:
            self.image = self.bridge.imgmsg_to_cv2(data, "bgr8")
        except Exception as e:
            rospy.logerr(f"CV Bridge Error: {e}")

    def analyze_detected_vehicles(self, detections, frame):
        height, width = frame.shape[:2]

        # 내 차선 ROI 설정 (중앙 영역 기준, 화면 상단까지 좀 더 포함하도록 수정)
        roi_top = int(height * 0.35)
        roi_bottom = int(height * 0.95)
        roi_left = int(width * 0.3)
        roi_right = int(width * 0.7)

        cv2.rectangle(frame, (roi_left, roi_top), (roi_right, roi_bottom), (255, 255, 0), 2)  # ROI 시각화

        for *xyxy, conf, cls in detections:
            x1, y1, x2, y2 = map(int, xyxy)
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            in_my_lane = (roi_left <= cx <= roi_right) and (roi_top <= cy <= roi_bottom)
            label = self.model.names[int(cls)]
            status = "IN" if in_my_lane else "OUT"
            print(f"Detected {label} at ({x1},{y1},{x2},{y2}) center=({cx},{cy}) - {status} my lane")

            color = (0, 255, 0) if in_my_lane else (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 4)
            cv2.putText(frame, f"{label}: {status}", (x1, y1 - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    def run(self):
        rospy.wait_for_message("/usb_cam/image_raw", Image)
        print("[INFO] Camera Ready --------------")
        rate = rospy.Rate(30)
        while not rospy.is_shutdown():
            if self.image is None or self.image.size == 0:
                rate.sleep()
                continue
            frame = self.image.copy()
            results = self.model(frame)
            detections = results.xyxy[0]
            self.analyze_detected_vehicles(detections, frame)
            cv2.imshow("YOLO Vehicle Lane Check", cv2.resize(frame, (frame.shape[1] * 2, frame.shape[0] * 2)))
            cv2.waitKey(1)
            rate.sleep()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    try:
        analyzer = LaneVehicleAnalyzer()
        analyzer.run()
    except rospy.ROSInterruptException:
        pass
