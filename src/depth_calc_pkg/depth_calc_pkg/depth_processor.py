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
        
        # [1] 기본 물리 설정
        self.cam_height = 0.200    # 200mm
        self.tilt_angle = np.radians(45.0) 
        self.wheel_y_offset = 0.075 
        
        self.current_quat = None

        # [2] 좌표 변환 사전 계산
        # Optical -> Robot Base
        self.R_opt_to_robot = np.array([
            [0, 0, 1],   # Robot X = Opt Z
            [-1, 0, 0],  # Robot Y = -Opt X
            [0, -1, 0]   # Robot Z = -Opt Y
        ])

        # 보정 회전축 수정 (클로드의 의견과 실제 결과값 -300을 고려하여 부호 반전)
        # 여기서 부호가 틀리면 바닥이 위로 솟거나 아래로 꺼집니다.
        self.R_mount_T = R.from_euler('y', -self.tilt_angle).as_matrix().T

        # [3] 카메라 파라미터 및 그리드
        self.fx, self.fy, self.cx, self.cy = 560.0, 560.0, 320.0, 240.0
        self.u_grid, self.v_grid = np.meshgrid(
            np.arange(0, 640, 2), 
            np.arange(0, 480, 2)
        )

        self.imu_sub = self.create_subscription(Imu, '/imu/data', self.imu_callback, qos_profile_sensor_data)
        self.depth_sub = self.create_subscription(Image, '/cubeeye_camera_node/depth', self.depth_callback, qos_profile_sensor_data)
        self.height_pub = self.create_publisher(Float32MultiArray, '/robot/wheel_path_heights', 10)
        
        self.get_logger().info('★★★ 좌표계 긴급 교정 엔진 기동 (V4) ★★★')

    def imu_callback(self, msg):
        q = msg.orientation
        if q.w == 0.0: return
        self.current_quat = [q.x, q.y, q.z, q.w]

    def depth_callback(self, msg):
        if self.current_quat is None:
            return

        try:
            # 1. 다운샘플링 및 변환
            raw = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough').astype(np.float32)[::2, ::2]

            if msg.encoding in ('16UC1', '16SC1'):
                depth_m = raw / 1000.0
            elif msg.encoding == '32FC1':
                depth_m = raw
            else:
                depth_m = raw / 1000.0 if np.nanmean(raw[raw>0]) > 50.0 else raw
        except:
            return

        # 필터링
        valid = (depth_m > 0.2) & (depth_m < 2.0)
        if np.sum(valid) < 100: return # 유효 포인트 너무 적으면 스킵

        # [3] 3D 투영 및 회전 (순서대로 적용)
        z_c = depth_m[valid]
        x_c = (self.u_grid[valid] - self.cx) * z_c / self.fx
        y_c = (self.v_grid[valid] - self.cy) * z_c / self.fy
        pts_c = np.stack((x_c, y_c, z_c), axis=1)

        # 1) 광학축 -> 로봇축 재배치
        pts_robot_raw = pts_c @ self.R_opt_to_robot.T
        
        # 2) 장착각 보정 (수평화)
        pts_leveled = pts_robot_raw @ self.R_mount_T
        
        # 3) IMU 보정
        R_imu_inv = R.from_quat(self.current_quat).as_matrix().T
        pts_world = pts_leveled @ R_imu_inv

        # [4] 지면 높이 가산
        X_w = pts_world[:, 0]
        Y_w = pts_world[:, 1]
        Z_w = pts_world[:, 2] + self.cam_height

        # [5] 데이터 추출
        left_h = self.get_path_heights(X_w, Y_w, Z_w, self.wheel_y_offset)
        right_h = self.get_path_heights(X_w, Y_w, Z_w, -self.wheel_y_offset)
        
        # ROS 2 메시지 발행 (리스트 합치기)
        full_data = left_h + right_h
        self.height_pub.publish(Float32MultiArray(data=full_data))

    def get_path_heights(self, X, Y, Z, y_target):
        mask = (Y >= y_target - 0.04) & (Y <= y_target + 0.04)
        x_p, z_p = X[mask], Z[mask]
        
        centers = np.arange(10, 1010, 50)
        heights = []
        
        for c in centers:
            g_mask = (x_p >= (c-25)/1000.0) & (x_p < (c+25)/1000.0)
            pts_in_bin = z_p[g_mask]
            
            if len(pts_in_bin) >= 3:
                # 안전하게 파이썬 표준 float으로 변환
                val = float(np.nanmean(pts_in_bin) * 1000.0)
                heights.append(val)
            else:
                heights.append(float('nan'))
                
        return heights

def main():
    rclpy.init()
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