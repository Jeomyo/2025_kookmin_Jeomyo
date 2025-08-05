import cv2, numpy as np, rospy, torch
from sensor_msgs.msg import Image
from std_msgs.msg import Int8, String
from cv_bridge import CvBridge
import time

# ─────────────────── 1) YOLO 모델 로딩 ───────────────────
model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
model.conf = 0.3
vehicle_classes = [2, 5, 7]  # car, bus, truck

# ─────────────────── 2) ROS 초기화 ───────────────────
rospy.init_node('yolo_vehicle_detector', anonymous=True)
bridge = CvBridge()
cv_image = np.empty(shape=[0])

# 상태 변수
current_lane = "left"
lane_state = "CHANGING"
pending_request = None
last_switch_time = 0
request_interval = 3.0  # 3초 간격 제한
min_distance = 100  # cm 기준 거리

# ROS 퍼블리셔
car_pub = rospy.Publisher("/is_car", Int8, queue_size=1)
force_pub = rospy.Publisher("/force_lane_change", String, queue_size=1)

# ─────── 3) 콜백 정의: 카메라 + 차선 상태 ───────
def img_cb(msg):
    global cv_image
    cv_image = bridge.imgmsg_to_cv2(msg, "bgr8")

def lane_cb(msg):
    global current_lane, pending_request
    current_lane = msg.data
    if pending_request and current_lane == pending_request:
        rospy.loginfo(f"[INFO] Lane change to '{current_lane}' completed. Stopping command.")
        pending_request = None  # 완료 후 초기화

def state_cb(msg):
    global lane_state
    lane_state = msg.data

# ─────── 4) ROS 구독자 연결 ───────
rospy.Subscriber("/usb_cam/image_raw", Image, img_cb, queue_size=1)
rospy.Subscriber("/current_lane", String, lane_cb, queue_size=1)
rospy.Subscriber("/lane_state", String, state_cb, queue_size=1)

rospy.wait_for_message("/usb_cam/image_raw", Image)
print("[INFO] Camera Ready --------------")

# ─────────────── 5) 메인 루프 ────────────────
while not rospy.is_shutdown():
    frame = cv_image.copy()
    results = model(frame)
    car_detected = 0

    for *xyxy, conf, cls in results.xyxy[0]:
        if int(cls) in vehicle_classes:
            x1, y1, x2, y2 = map(int, xyxy)
            h = y2 - y1
            est_distance = 10000 / (h + 1)

            # 🚗 차량 가까움 + 조건 만족 시 변경 요청
            if est_distance < min_distance:
                if pending_request is None and lane_state == "STABLE":
                    if current_lane == "left":
                        rospy.loginfo("[YOLO] Close car! Requesting lane change → right")
                        pending_request = "right"
                        last_switch_time = rospy.get_time()
                    elif current_lane == "right":
                        rospy.loginfo("[YOLO] Close car! Requesting lane change → left")
                        pending_request = "left"
                        last_switch_time = rospy.get_time()

            car_detected = 1

            # 시각화 (선택)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{est_distance:.1f}cm", (x1, y2 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    # ✅ 퍼블리시 (계속 반복)
    if pending_request and lane_state == "STABLE":
        force_pub.publish(String(pending_request))

    car_pub.publish(Int8(car_detected))

    # 디버그 시각화
    cv2.imshow("YOLOv5 Vehicle Detection", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break
    rospy.sleep(0.05)

cv2.destroyAllWindows()
