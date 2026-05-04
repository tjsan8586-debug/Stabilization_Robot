import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, Imu, PointCloud2
from nav_msgs.msg import OccupancyGrid
from cv_bridge import CvBridge
from sensor_msgs_py import point_cloud2
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as R

class S100DStabilizerNode(Node):
    def __init__(self):
        super().__init__('s100d_stabilizer_node')
        
        # --- [설정] S100D 하드웨어 스펙 (Datasheet 기반) ---
        # Focal Length: 3.92mm, Pixel Size: 7um -> 560 pixels
        self.fx = 560.0 
        self.fy = 560.0
        self.cx = 320.0  # 640 / 2
        self.cy = 240.0  # 480 / 2
        
        # S100D 유효 거리 (0.2m ~ 4.0m) 
        self.min_dist = 0.2
        self.max_dist = 4.0

        # --- [설정] 성능 최적화 파라미터 ---
        self.scale_factor = 0.25  # 해상도를 1/4로 축소 (160x120으로 처리)
        self.grid_res = 0.05      # 그리드 지도 한 칸 크기 (5cm)
        self.map_size = 3.0       # 지도 전체 크기 (3m x 3m)

        # --- [설정] Extrinsic (카메라 설치 위치 - 자로 잰 값 수정 필요) ---
        # 예: 로봇 중심보다 앞 10cm, 높이 5cm
        self.trans_cam_body = np.array([0.1, 0.0, 0.05]) 
        
        # 카메라 좌표계(Z-앞) -> 바디 좌표계(X-앞) 변환 행렬
        self.rot_cam_body = np.array([
            [0, 0, 1], 
            [-1, 0, 0], 
            [0, -1, 0]
        ])

        # --- 초기화 ---
        self.bridge = CvBridge()
        self.current_imu_quat = None

        # --- Subscribers ---
        self.create_subscription(Imu, '/imu/data', self.imu_callback, 10)
        # S100D SDK가 발행하는 Depth 토픽 이름 확인 필요 (보통 아래와 같음)
        self.create_subscription(Image, '/camera/depth/image_raw', self.depth_callback, 10)

        # --- Publishers ---
        self.pub_stab_points = self.create_publisher(PointCloud2, '/stabilized_points', 10)
        self.pub_grid = self.create_publisher(OccupancyGrid, '/local_grid', 10)

        self.get_logger().info("S100D Stabilizer Node Started! (fx:560, range:0.2~4.0m)")

    def imu_callback(self, msg):
        self.current_imu_quat = [msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w]

    def depth_callback(self, msg):
        if self.current_imu_quat is None:
            return

        try:
            # S100D는 16-bit mm 단위 Depth를 출력함 [cite: 869]
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        except Exception as e:
            self.get_logger().error(f"CV Bridge Error: {e}")
            return

        # [최적화] 다운샘플링 (Nearest Neighbor가 가장 빠름)
        small_depth = cv2.resize(cv_image, (0, 0), fx=self.scale_factor, fy=self.scale_factor, interpolation=cv2.INTER_NEAREST)

        # 3D 변환 및 보정 수행
        points_stab = self.process_depth_to_stabilized_points(small_depth)

        # Rviz 확인용 PointCloud 발행
        header = msg.header
        header.frame_id = "stabilized_base_link"
        if points_stab.size > 0:
            pc2_msg = point_cloud2.create_cloud_xyz32(header, points_stab)
            self.pub_stab_points.publish(pc2_msg)
            
            # MPC용 그리드 맵 발행
            self.publish_grid_map(points_stab, header)

    def process_depth_to_stabilized_points(self, depth_img):
        rows, cols = depth_img.shape
        
        # 다운샘플링된 카메라 파라미터 자동 조정
        fx_s = self.fx * self.scale_factor
        fy_s = self.fy * self.scale_factor
        cx_s = self.cx * self.scale_factor
        cy_s = self.cy * self.scale_factor

        u, v = np.meshgrid(np.arange(cols), np.arange(rows))

        # 깊이 값 (mm -> m 변환)
        z_cam = depth_img.astype(np.float32) / 1000.0
        
        # [중요] S100D 유효 거리 필터링 (0.2m ~ 4.0m)
        valid_mask = (z_cam > self.min_dist) & (z_cam < self.max_dist)

        # 2D -> 3D 복원
        x_cam = (u - cx_s) * z_cam / fx_s
        y_cam = (v - cy_s) * z_cam / fy_s

        points = np.stack((x_cam[valid_mask], y_cam[valid_mask], z_cam[valid_mask]), axis=-1)

        if points.size == 0:
            return np.array([])

        # --- 좌표계 변환 ---
        # 1. Extrinsic (Cam -> Body)
        points_body = (self.rot_cam_body @ points.T).T + self.trans_cam_body

        # 2. Stabilization (IMU Roll/Pitch 보정)
        r = R.from_quat(self.current_imu_quat)
        roll, pitch, yaw = r.as_euler('xyz', degrees=False)
        
        # Yaw는 유지, Roll/Pitch는 역보정
        r_stab = R.from_euler('xyz', [-roll, -pitch, 0], degrees=False)
        points_stab = (r_stab.as_matrix() @ points_body.T).T
        
        return points_stab

    def publish_grid_map(self, points, header):
        # ... (이전 코드와 동일: 높이 기반 장애물 지도 생성) ...
        grid_msg = OccupancyGrid()
        grid_msg.header = header
        grid_dim = int(self.map_size / self.grid_res)
        
        grid_msg.info.resolution = self.grid_res
        grid_msg.info.width = grid_dim
        grid_msg.info.height = grid_dim
        grid_msg.info.origin.position.x = 0.0
        grid_msg.info.origin.position.y = -self.map_size / 2.0
        grid_msg.info.origin.position.z = 0.0
        
        grid_data = np.zeros((grid_dim, grid_dim), dtype=np.int8)
        
        # 좌표 -> 인덱스 변환
        idx_x = (points[:, 0] / self.grid_res).astype(np.int32)
        idx_y = ((points[:, 1] + self.map_size/2) / self.grid_res).astype(np.int32)
        
        mask = (idx_x >= 0) & (idx_x < grid_dim) & (idx_y >= 0) & (idx_y < grid_dim)
        
        valid_x = idx_x[mask]
        valid_y = idx_y[mask]
        valid_z = points[mask, 2]
        
        # 높이 5cm 이상이면 장애물(100)
        obstacle_mask = valid_z > 0.05
        grid_data[valid_y[obstacle_mask], valid_x[obstacle_mask]] = 100
        
        grid_msg.data = grid_data.flatten().tolist()
        self.pub_grid.publish(grid_msg)

def main(args=None):
    rclpy.init(args=args)
    node = S100DStabilizerNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()