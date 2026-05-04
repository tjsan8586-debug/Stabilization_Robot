import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from scipy.spatial.transform import Rotation as R

class PrecisionHeightAnalyzer(Node):
    def __init__(self):
        super().__init__('precision_height_analyzer')
        self.bridge = CvBridge()

        # [1] QoS 설정 (Reliable + Transient_Local 매칭)
        custom_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            depth=10
        )

        # [2] 하드웨어 파라미터 (단위: m)[cite: 1, 2]
        self.cam_height = 0.200    # 200mm
        self.tilt_angle = np.radians(45.0) # 하향 45도
        
        # 내적 파라미터 Fallback[cite: 2]
        self.fx, self.fy = 560.0, 560.0
        self.cx, self.cy = 320.0, 240.0
        self.u_grid, self.v_grid = np.meshgrid(np.arange(640), np.arange(480))

        self.depth_sub = self.create_subscription(
            Image, '/cubeeye_camera_node/depth', self.depth_callback, custom_qos)
        
        self.get_logger().info('★★★ 정밀 지면 높이 분석기 (부호 보정판) 기동 ★★★')

    def depth_callback(self, msg):
        try:
            raw = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough').astype(np.float32)
            depth = raw / 1000.0 if np.max(raw) > 10.0 else raw
        except: return

        # 유효 범위 필터 (0.1m ~ 1.5m)[cite: 2]
        valid = (depth > 0.1) & (depth < 1.5)
        if np.count_nonzero(valid) < 50: return

        # 3D 투영
        z_c = depth[valid]
        x_c = (self.u_grid[valid] - self.cx) * z_c / self.fx
        y_c = (self.v_grid[valid] - self.cy) * z_c / self.fy
        pts_c = np.stack((x_c, y_c, z_c), axis=1)

        # [핵심 수정] 회전 행렬 방향 보정: 숙여진 카메라를 들기 위해 -tilt_angle 적용[cite: 3]
        rot_matrix = R.from_euler('x', -self.tilt_angle).as_matrix()
        pts_r = pts_c @ rot_matrix.T

        # 좌표계 매핑 (X: 전방, Y: 좌측, Z: 지면높이)[cite: 1, 3]
        X_robot = pts_r[:, 2] 
        Y_robot = -pts_r[:, 0]
        # pts_r[:, 1]은 카메라 아래 방향 거리. 평지라면 cam_height(0.2)와 일치해야 함.
        Z_robot = (self.cam_height - pts_r[:, 1]) * 1000.0 # m -> mm 변환

        # 바퀴 궤적 분석 (좌측 75mm 기준)
        self.analyze_track(X_robot, Y_robot, Z_robot, "Left", 0.075)

    def analyze_track(self, X, Y, Z, side, y_target):
        mask = (Y >= y_target - 0.01) & (Y <= y_target + 0.01)
        if np.count_nonzero(mask) < 5: return

        x_track, z_track = X[mask], Z[mask]
        
        # 10mm, 30mm, ..., 290mm 격자 분석
        centers = np.arange(10, 310, 20)
        logs = []
        for c in centers:
            g_mask = (x_track >= (c-10)/1000.0) & (x_track < (c+10)/1000.0)
            if np.any(g_mask):
                val = np.mean(z_track[g_mask])
                logs.append(f"{c}mm:{val:.1f}mm")
            else:
                logs.append(f"{c}mm:N/D")
        
        self.get_logger().info(f"[{side}] " + " | ".join(logs), throttle_duration_sec=0.5)

def main(args=None):
    rclpy.init(args=args)
    node = PrecisionHeightAnalyzer()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()