import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, Imu
from std_msgs.msg import Float32MultiArray
from cv_bridge import CvBridge
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation as R

class OptimizedDownsampledEngine(Node):
    def __init__(self):
        super().__init__('optimized_downsampled_engine')
        self.bridge = CvBridge()

        # ── 기본 물리 설정 ──────────────────────────────────────
        self.cam_height     = 0.200             # 카메라 장착 높이: 200mm
        self.tilt_angle     = np.radians(45.0)  # 하향 장착각: 45도 (pi/4)
        self.wheel_y_offset = 0.075             # 바퀴 중심: ±75mm

        self.current_quat = None

        # ── 좌표 변환 행렬 사전 계산 ────────────────────────────
        # 1. 카메라 광학계 -> 로봇 베이스 좌표계 (X: 앞, Y: 왼쪽, Z: 위)
        self.R_opt_to_robot = np.array([
            [ 0,  0,  1],
            [-1,  0,  0],
            [ 0, -1,  0]
        ])

        # [알고리즘 교정] 장착각 보정: +45도 회전 (self.tilt_angle)
        # 로봇 좌표계에서 카메라가 45도 숙여져(Pitch Down) 있으므로, 
        # 이를 평탄화하려면 Y축 기준으로 +45도 회전을 적용해야 합니다.
        self.R_mount_T = R.from_euler('y', self.tilt_angle).as_matrix().T

        # ── 카메라 내적 파라미터 및 픽셀 그리드 ────────────────
        self.fx, self.fy = 560.0, 560.0
        self.cx, self.cy = 320.0, 240.0
        self.u_grid, self.v_grid = np.meshgrid(
            np.arange(0, 640, 2),
            np.arange(0, 480, 2)
        )

        self.centers_mm = np.arange(10, 1010, 50)

        # ── ROS 2 통신 ───────────────────────────────────────────
        self.imu_sub = self.create_subscription(
            Imu, '/imu/data', self.imu_callback, qos_profile_sensor_data)
        self.depth_sub = self.create_subscription(
            Image, '/cubeeye_camera_node/depth', self.depth_callback, qos_profile_sensor_data)
        self.height_pub = self.create_publisher(
            Float32MultiArray, '/robot/wheel_path_heights', 10)

        self.get_logger().info(
            '★★★ OptimizedDownsampledEngine 기동 (0.1m 필터링 & 장착각 알고리즘 교정 완료) ★★★'
        )

    def imu_callback(self, msg):
        q = msg.orientation
        if q.w == 0.0:
            return
        self.current_quat = [q.x, q.y, q.z, q.w]

    def depth_callback(self, msg):
        if self.current_quat is None:
            self.get_logger().warn('IMU 데이터를 기다리는 중...', throttle_duration_sec=2.0)
            return

        try:
            raw = self.bridge.imgmsg_to_cv2(
                msg, desired_encoding='passthrough'
            ).astype(np.float32)[::2, ::2]

            if msg.encoding in ('16UC1', '16SC1'):
                depth_m = raw / 1000.0
            elif msg.encoding == '32FC1':
                depth_m = raw
            else:
                depth_m = raw / 1000.0 if np.nanmean(raw[raw > 0]) > 50.0 else raw

        except Exception as e:
            self.get_logger().error(f'Depth 변환 실패: {e}')
            return

        # [수정됨] 유효 데이터 필터링: 0.1m ~ 2.0m 구간
        valid = (depth_m > 0.1) & (depth_m < 2.0)
        if np.sum(valid) < 100:
            return

        z_c = depth_m[valid]
        x_c = (self.u_grid[valid] - self.cx) * z_c / self.fx
        y_c = (self.v_grid[valid] - self.cy) * z_c / self.fy
        pts_c = np.stack((x_c, y_c, z_c), axis=1)

        # 4-1. 축 재정렬 (Optical -> Robot Base)
        pts_robot = pts_c @ self.R_opt_to_robot.T

        # 4-2. 장착각 보정 (교정된 +45도 회전 행렬 적용)
        pts_leveled = pts_robot @ self.R_mount_T

        pts_world = pts_leveled 

        X_w = pts_world[:, 0]
        Y_w = pts_world[:, 1]
        
        # 지면은 pts_world[:,2]에서 -0.2m에 있으므로, 0.2m를 더하면 0mm가 됨.
        Z_w = pts_world[:, 2] + self.cam_height

        left_h  = self._get_path_heights(X_w, Y_w, Z_w, +self.wheel_y_offset)
        right_h = self._get_path_heights(X_w, Y_w, Z_w, -self.wheel_y_offset)

        full_data = [x if not np.isnan(x) else -999.0 for x in left_h + right_h]
        self.height_pub.publish(Float32MultiArray(data=full_data))

    def _get_path_heights(self, X, Y, Z, y_target):
        roi = (Y >= y_target - 0.04) & (Y <= y_target + 0.04)
        x_p = X[roi]
        z_p = Z[roi]

        heights = []
        for c_mm in self.centers_mm:
            c_m = c_mm / 1000.0
            bin_mask = (x_p >= c_m - 0.025) & (x_p < c_m + 0.025)
            pts_in_bin = z_p[bin_mask]

            if len(pts_in_bin) >= 3:
                heights.append(float(np.nanmean(pts_in_bin) * 1000.0))
            else:
                heights.append(float('nan'))

        return heights

# ==========================================
# 추가된 진입점(Entry Point) 부분입니다.
# 이 부분이 있어야 ROS 2가 노드를 실행할 수 있습니다.
# ==========================================
def main(args=None):
    rclpy.init(args=args)
    node = OptimizedDownsampledEngine()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()