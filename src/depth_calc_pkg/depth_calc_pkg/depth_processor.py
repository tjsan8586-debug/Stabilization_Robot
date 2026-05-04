import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32
from cv_bridge import CvBridge
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy #

class WheelPathSlopeAnalyzer(Node):
    def __init__(self):
        super().__init__('wheel_path_slope_analyzer')
        self.bridge = CvBridge()

        # [1] QoS 매칭 (이전과 동일)
        custom_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            depth=10
        )

        # [2] 내적 파라미터 Fallback
        self.width, self.height = 640, 480
        self.fx, self.fy = 560.0, 560.0
        self.cx, self.cy = 320.0, 240.0
        self.u_grid, self.v_grid = np.meshgrid(np.arange(self.width), np.arange(self.height))
        self.intrinsics_initialized = True 

        # [3] 로봇 파라미터 (지면 분석용)
        self.cam_height = 0.200    
        self.cam_tilt_deg = 45.0   
        self.roi_y_min, self.roi_y_max = 0.030, 0.250 # 분석 폭을 최대로 확장
        self.segment_size = 0.05   

        self.left_slope_pub = self.create_publisher(Float32, '/robot/left_slope', 10)

        self.depth_sub = self.create_subscription(
            Image, '/cubeeye_camera_node/depth', self.depth_callback, custom_qos)

        self.get_logger().info('★★★ 진단 모드 가동! 터미널의 숫자를 확인하세요 ★★★')

    def depth_callback(self, msg):
        try:
            # 원본 이미지 가져오기
            raw_depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough').astype(np.float32)
            
            # [진단] 화면 중앙의 원본 값을 로그로 출력
            sample_val = raw_depth[self.height//2, self.width//2]
            
            # 0이 아닌 점이 하나라도 있는지 확인
            raw_valid_count = np.count_nonzero(raw_depth > 0)
            
            # 단위 자동 판별 로직
            if sample_val > 10.0:
                # 값이 크면 mm 단위임 (예: 280.0)
                depth_m = raw_depth / 1000.0
                unit_str = "mm -> m"
            else:
                # 값이 작으면 이미 m 단위임 (예: 0.28)
                depth_m = raw_depth
                unit_str = "m (no scale)"

            # 필터 범위를 극한으로 확장 (1cm ~ 10m)
            valid = (depth_m > 0.01) & (depth_m < 10.0)
            v_count = np.count_nonzero(valid)

            # 0.5초마다 한 번씩만 상태 보고 (터미널 도배 방지)
            self.get_logger().info(f'원본샘플: {sample_val:.2f} | 0이아닌점: {raw_valid_count} | 유효점: {v_count} ({unit_str})', throttle_duration_sec=0.5)

            if v_count < 10: return

            # [FR1.4] 3D 변환[cite: 1]
            z_c = depth_m[valid]
            x_c = (self.u_grid[valid] - self.cx) * z_c / self.fx
            y_c = (self.v_grid[valid] - self.cy) * z_c / self.fy
            
            rad = np.radians(self.cam_tilt_deg)
            x_r = z_c * np.cos(rad) + y_c * np.sin(rad)
            y_r = -x_c 
            z_r = self.cam_height - (z_c * np.sin(rad) - y_c * np.cos(rad))

            # 분석 및 발행 시도
            left_mask = (y_r >= self.roi_y_min) & (y_r <= self.roi_y_max)
            if np.count_nonzero(left_mask) > 5:
                # 테스트용으로 분석 성공 로그 추가
                # self.get_logger().info(f'-> [성공] 좌측 ROI 데이터 감지됨!')
                self.analyze_and_publish(x_r[left_mask], z_r[left_mask], "Left")

        except Exception as e:
            self.get_logger().error(f'콜백 에러: {e}')

    def analyze_and_publish(self, x_pts, z_pts, side):
        # (기존 슬로프 계산 로직과 동일)
        dist_start, dist_end = 0.1, 1.2
        segments = np.arange(dist_start, dist_end, self.segment_size)
        avg_heights = [np.mean(z_pts[(x_pts >= s) & (x_pts < s + self.segment_size)]) 
                       if np.any((x_pts >= s) & (x_pts < s + self.segment_size)) else None 
                       for s in segments]
        slopes = [(avg_heights[i+1] - avg_heights[i]) / self.segment_size 
                  for i in range(len(avg_heights)-1) 
                  if avg_heights[i] is not None and avg_heights[i+1] is not None]
        if slopes:
            msg = Float32()
            msg.data = float(np.mean(slopes))
            self.left_slope_pub.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = WheelPathSlopeAnalyzer()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()