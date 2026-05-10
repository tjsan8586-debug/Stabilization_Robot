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
        self.cam_height     = 0.200             
        self.tilt_angle     = np.radians(45.0)  
        self.wheel_y_offset = 0.075             

        self.current_quat = None

        self.R_opt_to_robot = np.array([
            [ 0,  0,  1],
            [-1,  0,  0],
            [ 0, -1,  0]
        ])

        self.R_mount_T = R.from_euler('y', self.tilt_angle).as_matrix().T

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

        self.get_logger().info('★★★ OptimizedDownsampledEngine 기동 (디버그 모드) ★★★')

    def imu_callback(self, msg):
        q = msg.orientation
        if q.w == 0.0 and q.x == 0.0 and q.y == 0.0 and q.z == 0.0:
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

        valid = (depth_m > 0.1) & (depth_m < 2.0)
        if np.sum(valid) < 100:
            return

        z_c = depth_m[valid]
        x_c = (self.u_grid[valid] - self.cx) * z_c / self.fx
        y_c = (self.v_grid[valid] - self.cy) * z_c / self.fy
        pts_c = np.stack((x_c, y_c, z_c), axis=1)

        pts_robot = pts_c @ self.R_opt_to_robot.T
        pts_leveled = pts_robot @ self.R_mount_T

        # ── [디버그용] IMU 상태 실시간 출력 ──
        try:
            r_imu = R.from_quat(self.current_quat)
            roll, pitch, yaw = r_imu.as_euler('xyz', degrees=False)
            
            deg_roll = np.degrees(roll)
            deg_pitch = np.degrees(pitch)
            
            threshold = np.radians(3.0) 
            
            if abs(roll) > threshold or abs(pitch) > threshold:
                # 0.5초마다 터미널에 현재 보정 상태 출력
                self.get_logger().info(f'🔄 IMU 보정 작동중 | Roll: {deg_roll:.1f}°, Pitch: {deg_pitch:.1f}°', throttle_duration_sec=0.5)
                R_imu_correction = R.from_euler('xyz', [-roll, -pitch, 0.0]).as_matrix().T
                pts_world = pts_leveled @ R_imu_correction
            else:
                self.get_logger().info(f'⏸️ IMU 데드존 (무시됨) | Roll: {deg_roll:.1f}°, Pitch: {deg_pitch:.1f}°', throttle_duration_sec=0.5)
                pts_world = pts_leveled
                
        except ValueError as e:
            self.get_logger().error(f'IMU 쿼터니언 변환 실패: {e}')
            pts_world = pts_leveled
        # ─────────────────────────────────────

        X_w = pts_world[:, 0]
        Y_w = pts_world[:, 1]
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