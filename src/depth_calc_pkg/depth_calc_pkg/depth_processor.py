import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

class WheelPathHeightAnalyzer(Node):
    def __init__(self):
        super().__init__('wheel_path_height_analyzer')
        self.bridge = CvBridge()

        # [QoS 매칭] S100D 데이터시트 및 실제 토픽 정보 반영
        custom_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            depth=10
        )

        # [카메라 내적 파라미터 Fallback]
        self.width, self.height = 640, 480
        self.fx, self.fy = 560.0, 560.0
        self.cx, self.cy = 320.0, 240.0
        self.u_grid, self.v_grid = np.meshgrid(np.arange(self.width), np.arange(self.height))

        # [장착 파라미터] (단위: m)
        self.cam_height = 0.200    # 200mm
        self.cam_tilt_deg = 45.0   # 45도 하향
        
        # [분석 ROI 설정]
        # 중심 75mm 기준 좌우 10mm 폭 (65mm~85mm)
        self.roi_y_min = 0.065 
        self.roi_y_max = 0.085
        self.grid_size = 0.020     # 20mm 격자

        self.depth_sub = self.create_subscription(
            Image, '/cubeeye_camera_node/depth', self.depth_callback, custom_qos)

        self.get_logger().info('★★★ 20mm 격자 높이 분석 모드 시작 ★★★')

    def depth_callback(self, msg):
        try:
            raw_depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough').astype(np.float32)
            # 데이터시트상 0.2m~4.0m 측정 범위 반영
            depth_m = raw_depth / 1000.0 
        except Exception: return

        valid = (depth_m > 0.05) & (depth_m < 2.0)
        if np.count_nonzero(valid) < 100: return

        # [3D 변환]
        z_c = depth_m[valid]
        x_c = (self.u_grid[valid] - self.cx) * z_c / self.fx
        y_c = (self.v_grid[valid] - self.cy) * z_c / self.fy

        rad = np.radians(self.cam_tilt_deg)
        cos_a, sin_a = np.cos(rad), np.sin(rad)

        # 로봇 중심 좌표계 (X:전방, Y:좌측, Z:높이)
        x_r = z_c * cos_a + y_c * sin_a
        y_r = -x_c 
        z_r = self.cam_height - (z_c * sin_a - y_c * cos_a)

        # 왼쪽 바퀴 궤적 데이터 필터링
        left_mask = (y_r >= self.roi_y_min) & (y_r <= self.roi_y_max)
        
        if np.any(left_mask):
            self.analyze_grid_heights(x_r[left_mask], z_r[left_mask], "Left")

    def analyze_grid_heights(self, x_pts, z_pts, side):
        # 전방 10mm부터 910mm까지 20mm 간격으로 중앙점 설정
        dist_centers = np.arange(10, 910, 20) # 10, 30, 50, ..., 890
        
        result_log = [f"--- {side} Track Heights (mm) ---"]
        
        for center_mm in dist_centers:
            # 해당 20mm 정사각형 영역의 경계 계산 (m 단위)
            bin_min = (center_mm - 10) / 1000.0
            bin_max = (center_mm + 10) / 1000.0
            
            mask = (x_pts >= bin_min) & (x_pts < bin_max)
            
            if np.any(mask):
                avg_h_mm = np.mean(z_pts[mask]) * 1000.0
                result_log.append(f"{center_mm}mm: {avg_h_mm:.1f}mm")
            else:
                # 데이터가 없는 구간 (카메라 사각지대 등)[cite: 2]
                result_log.append(f"{center_mm}mm: No Data")

        # 터미널에 한 번에 출력 (너무 길면 상위 10개 정도만 출력하도록 조절 가능)
        self.get_logger().info("\n".join(result_log[:15]), throttle_duration_sec=1.0)

def main(args=None):
    rclpy.init(args=args)
    node = WheelPathHeightAnalyzer()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()