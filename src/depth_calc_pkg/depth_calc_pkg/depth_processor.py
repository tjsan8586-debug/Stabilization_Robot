import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, Imu
from std_msgs.msg import Float32MultiArray
from cv_bridge import CvBridge
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation as R
from scipy.stats import binned_statistic

class OptimizedDownsampledEngine(Node):
    def __init__(self):
        super().__init__('optimized_downsampled_engine')
        self.bridge = CvBridge()

        # ── 1. ROS 2 파라미터 선언 ──
        self.declare_parameter('cam_height', 0.200)
        self.declare_parameter('tilt_angle_deg', 45.0)
        self.declare_parameter('wheel_y_offset', 0.36)
        self.declare_parameter('fx', 560.0)
        self.declare_parameter('fy', 560.0)
        self.declare_parameter('cx', 320.0)
        self.declare_parameter('cy', 240.0)
        self.declare_parameter('depth_scale', 0.001) 

        self.cam_height = self.get_parameter('cam_height').value
        self.tilt_angle = np.radians(self.get_parameter('tilt_angle_deg').value)
        self.wheel_y_offset = self.get_parameter('wheel_y_offset').value
        self.fx = self.get_parameter('fx').value
        self.fy = self.get_parameter('fy').value
        self.cx = self.get_parameter('cx').value
        self.cy = self.get_parameter('cy').value
        self.depth_scale = self.get_parameter('depth_scale').value

        # 비동기 통신을 위한 최신 IMU 데이터 저장용 변수
        self.current_quat = None

        # ── 2. 정적 좌표 변환 행렬 ──
        self.R_opt_to_robot = np.array([
            [ 0,  0,  1],
            [-1,  0,  0],
            [ 0, -1,  0]
        ])
        self.R_mount = R.from_euler('y', self.tilt_angle).as_matrix()

        # ── 3. 메모리 및 연산 최적화 ──
        self.u_grid, self.v_grid = np.meshgrid(
            np.arange(0, 640, 2),
            np.arange(0, 480, 2)
        )
        
        self.centers_m = np.arange(10, 1010, 50) / 1000.0
        self.bin_edges = np.arange(10 - 25, 1010 + 25 + 1, 50) / 1000.0

        # ── 4. 일반 Subscriber 구독 (동기화 제거) ──
        self.imu_sub = self.create_subscription(
            Imu, '/imu/data', self.imu_callback, qos_profile_sensor_data)
        self.depth_sub = self.create_subscription(
            Image, '/cubeeye_camera_node/depth', self.depth_callback, qos_profile_sensor_data)

        self.height_pub = self.create_publisher(
            Float32MultiArray, '/robot/wheel_path_heights', 10)

        self.get_logger().info('✅ 비동기 최적화 엔진 기동 완료 (동기화 필터 해제)')

    def imu_callback(self, msg):
        q = msg.orientation
        if q.w == 0.0 and q.x == 0.0 and q.y == 0.0 and q.z == 0.0:
            return
        # 최신 IMU 쿼터니언 계속 업데이트
        self.current_quat = [q.x, q.y, q.z, q.w]

    def depth_callback(self, msg):
        # IMU 데이터가 아직 안 들어왔으면 대기
        if self.current_quat is None:
            self.get_logger().warn('IMU 데이터를 기다리는 중...', throttle_duration_sec=2.0)
            return

        # ── 1. 저장된 IMU 자세 계산 ──
        r_imu = R.from_quat(self.current_quat)
        roll, pitch, yaw = r_imu.as_euler('xyz', degrees=False)

        # ── 2. Depth 이미지 변환 및 다운샘플링 ──
        try:
            raw = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            raw = raw.astype(np.float32)[::2, ::2] 
            depth_m = raw * self.depth_scale       
        except Exception as e:
            self.get_logger().error(f'Depth 변환 실패: {e}')
            return

        valid = (depth_m > 0.1) & (depth_m < 2.0)
        if np.sum(valid) < 100:
            return

        # ── 3. 3D 역투영 (Vectorized) ──
        z_c = depth_m[valid]
        x_c = (self.u_grid[valid] - self.cx) * z_c / self.fx
        y_c = (self.v_grid[valid] - self.cy) * z_c / self.fy
        
        pts_c = np.column_stack((x_c, y_c, z_c))

        # ── 4. 좌표계 변환 및 동적 IMU 보정 ──
        pts_robot = pts_c @ self.R_opt_to_robot.T
        pts_leveled = pts_robot @ self.R_mount.T

        threshold = np.radians(3.0) 
        if abs(roll) > threshold or abs(pitch) > threshold:
            self.get_logger().info(f'🔄 IMU 보정 개입 | Roll: {np.degrees(roll):.1f}°, Pitch: {np.degrees(pitch):.1f}°', throttle_duration_sec=1.0)
            R_imu_correction = R.from_euler('xyz', [-roll, -pitch, 0.0]).as_matrix()
            pts_world = pts_leveled @ R_imu_correction.T
        else:
            pts_world = pts_leveled

        X_w = pts_world[:, 0]
        Y_w = pts_world[:, 1]
        Z_w = pts_world[:, 2] + self.cam_height

        # ── 5. 양쪽 바퀴 경로 높이 추출 ──
        left_h = self._get_path_heights(X_w, Y_w, Z_w, self.wheel_y_offset)
        right_h = self._get_path_heights(X_w, Y_w, Z_w, -self.wheel_y_offset)

        full_data = [float(x) if not np.isnan(x) else -999.0 for x in left_h + right_h]
        self.height_pub.publish(Float32MultiArray(data=full_data))

    def _get_path_heights(self, X, Y, Z, y_target):
        roi = (Y >= y_target - 0.04) & (Y <= y_target + 0.04)
        x_p = X[roi]
        z_p = Z[roi]

        if len(x_p) < 3:
            return [float('nan')] * len(self.centers_m)

        counts, _, _ = binned_statistic(x_p, z_p, statistic='count', bins=self.bin_edges)
        mean_heights, _, _ = binned_statistic(x_p, z_p, statistic='mean', bins=self.bin_edges)

        mean_heights[counts < 3] = np.nan

        return (mean_heights * 1000.0).tolist()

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
