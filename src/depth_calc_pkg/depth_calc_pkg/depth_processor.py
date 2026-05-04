import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import Float32
from cv_bridge import CvBridge

class WheelPathSlopeAnalyzer(Node):
    def __init__(self):
        super().__init__('wheel_path_slope_analyzer')
        self.bridge = CvBridge()

        # 1. 파라미터 설정 (시스템 요구사항 반영)
        self.declare_parameter('depth_topic', '/cubeeye_camera_node/depth')
        self.declare_parameter('camera_info_topic', '/cubeeye_camera_node/camera_info')
        
        # 하드웨어 장착 정보
        self.cam_height = 0.200  # 200mm
        self.cam_tilt_deg = 45.0 # 하단 45도 기울임
        
        # ROI 설정: 중심선 75mm 기준 폭 20mm (65mm ~ 85mm)
        self.roi_y_min = 0.065 
        self.roi_y_max = 0.085
        self.segment_size = 0.05 # 5cm 단위 구간 분석

        # 2. 퍼블리셔 설정 (FR1.5: 제어 입력값 전달)
        self.left_slope_pub = self.create_publisher(Float32, '/robot/left_slope', 10)
        self.right_slope_pub = self.create_publisher(Float32, '/robot/right_slope', 10)

        # 카메라 내적 파라미터 변수
        self.intrinsics_initialized = False
        self.u_grid = None
        self.v_grid = None

        # 3. 구독 설정 (FR1.1: 센서 데이터 획득)
        self.info_sub = self.create_subscription(
            CameraInfo, 
            self.get_parameter('camera_info_topic').value, 
            self.camera_info_callback, 
            10)
        self.depth_sub = self.create_subscription(
            Image, 
            self.get_parameter('depth_topic').value, 
            self.depth_callback, 
            10)

        self.get_logger().info('Wheel Path Analyzer with 45deg Tilt Started')

    def camera_info_callback(self, msg):
        if not self.intrinsics_initialized:
            self.fx, self.fy = msg.k[0], msg.k[4]
            self.cx, self.cy = msg.k[2], msg.k[5]
            self.width, self.height = msg.width, msg.height
            
            # 벡터 연산을 위한 메시그리드 생성
            self.u_grid, self.v_grid = np.meshgrid(
                np.arange(self.width, dtype=np.float32), 
                np.arange(self.height, dtype=np.float32)
            )
            self.intrinsics_initialized = True
            self.get_logger().info('Camera Intrinsics Initialized')

    def depth_callback(self, msg):
        if not self.intrinsics_initialized:
            return

        # [FR1.2] 데이터 전처리: Depth 읽기 및 노이즈 필터링[cite: 1]
        try:
            raw_depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough').astype(np.float32)
            depth_m = raw_depth / 1000.0 # mm -> m 변환
        except Exception as e:
            self.get_logger().error(f'Depth conversion error: {e}')
            return

        # 유효한 거리 데이터만 선별 (0.1m ~ 2.0m)
        valid = (depth_m > 0.1) & (depth_m < 2.0)
        if np.count_nonzero(valid) < 100:
            return

        # [FR1.4] 좌표계 변환: Camera Optical -> Robot Base[cite: 1]
        z_c = depth_m[valid]
        x_c = (self.u_grid[valid] - self.cx) * z_c / self.fx
        y_c = (self.v_grid[valid] - self.cy) * z_c / self.fy

        # 45도 기울기 및 장착 높이 반영 수식
        rad = np.radians(self.cam_tilt_deg)
        cos_a, sin_a = np.cos(rad), np.sin(rad)

        # 로봇 중심 좌표계 기준 (X:전방, Y:좌측, Z:높이)
        x_r = z_c * cos_a + y_c * sin_a
        y_r = -x_c # 카메라 우측이 로봇의 우측이므로 부호 반전하여 좌측(+)으로 맞춤
        z_r = self.cam_height - (z_c * sin_a - y_c * cos_a)

        # 바퀴 궤적 ROI 필터링
        left_mask = (y_r >= self.roi_y_min) & (y_r <= self.roi_y_max)
        right_mask = (y_r >= -self.roi_y_max) & (y_r <= -self.roi_y_min)

        # 각 트랙 분석 및 결과 발행
        self.analyze_and_publish(x_r[left_mask], z_r[left_mask], "Left")
        self.analyze_and_publish(x_r[right_mask], z_r[right_mask], "Right")

    def analyze_and_publish(self, x_pts, z_pts, side):
        if len(x_pts) < 20:
            return

        # 로봇 전방 0.2m ~ 0.8m 사이를 5cm 간격으로 분석
        dist_start, dist_end = 0.2, 0.8
        segments = np.arange(dist_start, dist_end, self.segment_size)
        
        avg_heights = []
        for s_start in segments:
            mask = (x_pts >= s_start) & (x_pts < s_start + self.segment_size)
            if np.any(mask):
                avg_heights.append(np.mean(z_pts[mask]))
            else:
                avg_heights.append(None)

        # 인접 구간 높이차를 이용한 기울기(Slope) 계산
        slopes = []
        for i in range(len(avg_heights) - 1):
            h1, h2 = avg_heights[i], avg_heights[i+1]
            if h1 is not None and h2 is not None:
                # 기울기 = (높이 변화량) / (수평 이동 거리)
                slope = (h2 - h1) / self.segment_size
                slopes.append(slope)

        if len(slopes) > 0:
            # 가장 가까운 구간의 기울기를 대표값으로 발행 (또는 전체 평균)
            avg_slope = float(np.mean(slopes))
            msg = Float32()
            msg.data = avg_slope
            
            if side == "Left":
                self.left_slope_pub.publish(msg)
            else:
                self.right_slope_pub.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = WheelPathSlopeAnalyzer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()