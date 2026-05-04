import numpy as np
import cv2
from scipy.spatial.transform import Rotation as R

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
import tf2_ros


class DepthMapLeveler(Node):
    def __init__(self):
        super().__init__('depth_map_leveler')

        self.bridge = CvBridge()

        # Topics
        self.declare_parameter('depth_topic', '/cubeeye_camera_node/depth')
        self.declare_parameter('camera_info_topic', '/cubeeye_camera_node/camera_info')
        self.declare_parameter('output_topic', '/robot/leveled_depth')

        # TF (문제의 원인이었던 변수들 다시 부활시켰습니다)
        self.declare_parameter('pose_target_frame', 'odom')
        self.declare_parameter('pose_source_frame', 'base_link')

        # Behavior
        self.declare_parameter('debug_log', True)
        self.declare_parameter('depth_unit_is_mm', True)
        self.declare_parameter('invert_leveling_sign', False)

        self.depth_topic = self.get_parameter('depth_topic').value
        self.camera_info_topic = self.get_parameter('camera_info_topic').value
        self.output_topic = self.get_parameter('output_topic').value
        
        self.pose_target_frame = self.get_parameter('pose_target_frame').value
        self.pose_source_frame = self.get_parameter('pose_source_frame').value
        
        self.debug_log = bool(self.get_parameter('debug_log').value)
        self.depth_unit_is_mm = bool(self.get_parameter('depth_unit_is_mm').value)
        self.invert_leveling_sign = bool(self.get_parameter('invert_leveling_sign').value)

        # Fallback Intrinsics
        self.fx, self.fy = 560.0, 560.0
        self.cx, self.cy = 320.0, 240.0
        self.width, self.height = 640, 480
        self.intrinsics_initialized = False

        # TF Initialization
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self._update_meshgrid()

        # Subscribers (QoS 정책을 Sensor Data 타입으로 명시적 변경 -> Sleep 모드 방지)
        self.info_sub = self.create_subscription(
            CameraInfo,
            self.camera_info_topic,
            self.camera_info_callback,
            qos_profile_sensor_data
        )
        self.depth_sub = self.create_subscription(
            Image,
            self.depth_topic,
            self.depth_callback,
            qos_profile_sensor_data
        )
        self.publisher = self.create_publisher(Image, self.output_topic, 10)

        self.get_logger().info('DepthMapLeveler Fixed & Started')

    def _update_meshgrid(self):
        self.u_grid, self.v_grid = np.meshgrid(
            np.arange(self.width, dtype=np.float32),
            np.arange(self.height, dtype=np.float32)
        )

    def camera_info_callback(self, msg: CameraInfo):
        if not self.intrinsics_initialized or self.width != msg.width or self.height != msg.height:
            self.width = msg.width
            self.height = msg.height
            self.fx = msg.k[0]
            self.cx = msg.k[2]
            self.fy = msg.k[4]
            self.cy = msg.k[5]
            self._update_meshgrid()
            self.intrinsics_initialized = True

    def depth_callback(self, msg: Image):
        try:
            raw = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough').astype(np.float32)
            if msg.encoding == '16UC1' or self.depth_unit_is_mm:
                depth_m = raw / 1000.0
            else:
                depth_m = raw
        except Exception as e:
            self.get_logger().error(f'Depth decode error: {e}')
            return

        valid = np.isfinite(depth_m) & (depth_m > 0.0)
        
        if np.count_nonzero(valid) == 0:
            if self.debug_log:
                self.get_logger().warn('Received empty frame (Camera might be in Sleep mode).')
            return

        # 1. TF Lookup (안전하게 base_link 와 최신 시간 사용)
        try:
            tf_msg = self.tf_buffer.lookup_transform(
                self.pose_target_frame,   # odom
                self.pose_source_frame,   # base_link (로봇 본체)
                rclpy.time.Time()         # 무조건 가장 최신 TF 가져옴
            )
        except Exception as e:
            self.get_logger().error(f'TF FAIL! Reason: {e}')
            self._publish_raw(depth_m, msg)
            return

        # 2. 로봇 본체의 오일러 각도(Roll, Pitch) 추출
        q = tf_msg.transform.rotation
        rot = R.from_quat([q.x, q.y, q.z, q.w])
        roll, pitch, _ = rot.as_euler('xyz', degrees=False)

        # 3. 카메라 광학 좌표계(Optical Frame)에 맞춘 완벽한 회전 보정
        # [수정됨] 화면이 같이 도는 현상을 막기 위해 올바른 축 방향으로 역회전 적용
        optical_roll = roll     # 로봇이 우측(+)으로 기울면 화면은 시계방향(+)으로 보정
        optical_pitch = -pitch  # 로봇이 앞으로(+) 숙이면 화면은 아래로(-) 보정

        # 파라미터로 반전이 필요할 경우를 대비
        if self.invert_leveling_sign:
            optical_roll = -optical_roll
            optical_pitch = -optical_pitch

        R_level = R.from_euler('zx', [optical_roll, optical_pitch], degrees=False).as_matrix().astype(np.float32)

        # 4. 벡터화된 3D 투영 및 회전 적용
        z = depth_m
        x = (self.u_grid - self.cx) * z / self.fx
        y = (self.v_grid - self.cy) * z / self.fy

        pts = np.stack((x[valid], y[valid], z[valid]), axis=1).astype(np.float32)
        leveled_pts = pts @ R_level.T

        keep = leveled_pts[:, 2] > 0.0
        leveled_pts = leveled_pts[keep]

        if leveled_pts.shape[0] == 0:
            self._publish_raw(depth_m, msg)
            return

        # 5. 이미지 재구성 및 퍼블리시
        leveled_depth = self.reproject_to_depth(leveled_pts)
        leveled_depth = self.simple_hole_fill(leveled_depth)

        out_msg = self.bridge.cv2_to_imgmsg(leveled_depth.astype(np.float32), encoding='32FC1')
        out_msg.header = msg.header
        out_msg.header.frame_id = self.pose_target_frame 
        self.publisher.publish(out_msg)

        if self.debug_log:
            self.get_logger().info(f'Leveled OK! Base Roll: {np.degrees(roll):.2f}, Base Pitch: {np.degrees(pitch):.2f}')

    def _publish_raw(self, depth_m, msg):
        out_msg = self.bridge.cv2_to_imgmsg(depth_m.astype(np.float32), encoding='32FC1')
        out_msg.header = msg.header
        self.publisher.publish(out_msg)

    def reproject_to_depth(self, pts):
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]

        u = np.round((self.fx * x / z) + self.cx).astype(np.int32)
        v = np.round((self.fy * y / z) + self.cy).astype(np.int32)

        inside = (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height) & (z > 0.0)

        u, v, z = u[inside], v[inside], z[inside]

        sort_idx = np.argsort(z)[::-1]
        u, v, z = u[sort_idx], v[sort_idx], z[sort_idx]

        depth_img = np.zeros((self.height, self.width), dtype=np.float32)
        depth_img[v, u] = z 
        return depth_img

    def simple_hole_fill(self, depth_img):
        zeros = (depth_img == 0.0)
        if not np.any(zeros):
            return depth_img

        kernel = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float32)
        valid_mask = (depth_img > 0.0).astype(np.float32)
        
        sum_depth = cv2.filter2D(depth_img, -1, kernel, borderType=cv2.BORDER_ISOLATED)
        count_valid = cv2.filter2D(valid_mask, -1, kernel, borderType=cv2.BORDER_ISOLATED)

        with np.errstate(divide='ignore', invalid='ignore'):
            fill = np.where(count_valid > 0, sum_depth / count_valid, 0.0)

        out = depth_img.copy()
        mask_to_fill = zeros & (count_valid > 0)
        out[mask_to_fill] = fill[mask_to_fill]
        
        return out


def main(args=None):
    rclpy.init(args=args)
    node = DepthMapLeveler()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
