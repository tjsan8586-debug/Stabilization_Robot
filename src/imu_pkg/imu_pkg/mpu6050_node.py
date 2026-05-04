import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
from geometry_msgs.msg import TransformStamped  # 추가
from tf2_ros import TransformBroadcaster       # 추가
import smbus
import math
import numpy as np

class Mpu6050Node(Node):
    def __init__(self):
        super().__init__('mpu6050_node')
        
        # 1. 퍼블리셔 및 TF 브로드캐스터 설정
        self.publisher_ = self.create_publisher(Imu, 'imu/data', 10)
        self.tf_broadcaster = TransformBroadcaster(self)  # TF 전송용 객체
        
        # 50Hz 주기로 실행 (0.02초)
        self.timer = self.create_timer(0.02, self.timer_callback)

        # I2C 설정 (MPU6050 기본 주소 0x68)
        try:
            self.bus = smbus.SMBus(1)
            self.address = 0x68
            self.bus.write_byte_data(self.address, 0x6B, 0) # Wake up 센서
            self.get_logger().info('MPU6050 센서 및 TF 브로드캐스터 준비 완료!')
        except Exception as e:
            self.get_logger().error(f'센서 연결 실패: {e}')

        # 상보 필터 관련 변수
        self.alpha = 0.98
        self.roll = 0.0
        self.pitch = 0.0

    def read_raw_data(self, addr):
        try:
            high = self.bus.read_byte_data(self.address, addr)
            low = self.bus.read_byte_data(self.address, addr + 1)
            value = (high << 8) | low
            if value > 32768: value -= 65536
            return value
        except Exception as e:
            self.get_logger().error(f'I2C 읽기 에러: {e}')
            return 0

    def timer_callback(self):
        # 1. 센서로부터 Raw 데이터 읽기
        # 가속도 분해능(±2g) = 16384.0, 자이로 분해능(±250°/s) = 131.0
        acc_x = self.read_raw_data(0x3B) / 16384.0
        acc_y = self.read_raw_data(0x3D) / 16384.0
        acc_z = self.read_raw_data(0x3F) / 16384.0
        gyro_x = self.read_raw_data(0x43) / 131.0
        gyro_y = self.read_raw_data(0x45) / 131.0
        gyro_z = self.read_raw_data(0x47) / 131.0 

        # 2. 가속도계로 현재 각도 계산 (단위: Degree)
        acc_roll = math.atan2(acc_y, acc_z) * 180 / math.pi
        acc_pitch = math.atan2(-acc_x, math.sqrt(acc_y**2 + acc_z**2)) * 180 / math.pi

        # 3. 상보 필터 (Complementary Filter) 적용
        dt = 0.02 
        self.roll = self.alpha * (self.roll + gyro_x * dt) + (1 - self.alpha) * acc_roll
        self.pitch = self.alpha * (self.pitch + gyro_y * dt) + (1 - self.alpha) * acc_pitch

        # 오일러 각(Roll, Pitch)을 쿼터니언으로 변환
        q = self.euler_to_quaternion(self.roll, self.pitch, 0)

        # 4. ROS 2 Imu 메시지 발행
        imu_msg = Imu()
        imu_msg.header.stamp = self.get_clock().now().to_msg()
        imu_msg.header.frame_id = 'imu_link'
        
        imu_msg.orientation.x, imu_msg.orientation.y, imu_msg.orientation.z, imu_msg.orientation.w = q
        
        imu_msg.angular_velocity.x = np.radians(gyro_x)
        imu_msg.angular_velocity.y = np.radians(gyro_y)
        imu_msg.angular_velocity.z = np.radians(gyro_z)

        imu_msg.linear_acceleration.x = acc_x * 9.80665
        imu_msg.linear_acceleration.y = acc_y * 9.80665
        imu_msg.linear_acceleration.z = acc_z * 9.80665

        self.publisher_.publish(imu_msg)

        # 5. TF 브로드캐스팅 (odom -> base_link 관계 정의)
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = 'odom'           # 기준 수평면
        t.child_frame_id = 'base_link'       # 로봇 본체
        
        # 로봇의 위치 이동은 0으로 설정 (회전만 반영)
        t.transform.translation.x = 0.0
        t.transform.translation.y = 0.0
        t.transform.translation.z = 0.0
        
        # 필터링된 쿼터니언 값 적용
        t.transform.rotation.x = q[0]
        t.transform.rotation.y = q[1]
        t.transform.rotation.z = q[2]
        t.transform.rotation.w = q[3]

        self.tf_broadcaster.sendTransform(t)

    def euler_to_quaternion(self, r, p, y):
        r, p, y = np.radians([r, p, y])
        qx = np.sin(r/2) * np.cos(p/2) * np.cos(y/2) - np.cos(r/2) * np.sin(p/2) * np.sin(y/2)
        qy = np.cos(r/2) * np.sin(p/2) * np.cos(y/2) + np.sin(r/2) * np.cos(p/2) * np.sin(y/2)
        qz = np.cos(r/2) * np.cos(p/2) * np.sin(y/2) - np.sin(r/2) * np.sin(p/2) * np.cos(y/2)
        qw = np.cos(r/2) * np.cos(p/2) * np.cos(y/2) + np.sin(r/2) * np.sin(p/2) * np.sin(y/2)
        return [qx, qy, qz, qw]

def main(args=None):
    rclpy.init(args=args)
    node = Mpu6050Node()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()