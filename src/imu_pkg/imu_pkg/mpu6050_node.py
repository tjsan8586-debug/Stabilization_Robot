import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu, MagneticField
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster
import numpy as np

# 앞서 설치한 외부 라이브러리 임포트
try:
    from icm20948 import ICM20948
except ImportError:
    raise RuntimeError("icm20948 라이브러리가 설치되지 않았습니다. 'pip install icm20948'을 실행하세요.")

try:
    from ahrs.filters import Madgwick
except ImportError:
    raise RuntimeError("ahrs 라이브러리가 설치되지 않았습니다. 'pip install ahrs'를 실행하세요.")

class Icm20948MadgwickNode(Node):
    def __init__(self):
        super().__init__('icm20948_madgwick_node')
        
        # 1. 퍼블리셔 및 TF 브로드캐스터 설정
        self.imu_pub = self.create_publisher(Imu, 'imu/data', 10)
        self.mag_pub = self.create_publisher(MagneticField, 'imu/mag', 10) # 지자기 데이터 토픽 추가
        self.tf_broadcaster = TransformBroadcaster(self)
        
        # 50Hz 주기 (dt = 0.02초)
        self.dt = 0.02
        self.timer = self.create_timer(self.dt, self.timer_callback)

        # 2. ICM-20948 센서 초기화
        try:
            # I2C 버스 1번, 기본 주소 0x69 (모듈에 따라 0x68일 수 있으니 안 되면 바꿔보세요)
            self.icm = ICM20948(i2c_addr=0x68) 
            self.get_logger().info('✅ ICM-20948 센서 연결 성공!')
        except Exception as e:
            self.get_logger().error(f'❌ 센서 연결 실패 (주소를 0x68로 바꿔보세요): {e}')
            raise e

        # 3. Madgwick 필터 초기화
        # beta: 필터가 가속도/지자기 데이터를 얼마나 신뢰할지 결정 (기본값 0.1, 높을수록 빠르지만 노이즈 증가)
        self.madgwick = Madgwick(sampleperiod=self.dt, beta=0.1)
        
        # 쿼터니언 초기값: [w, x, y, z] (주의: ahrs 라이브러리는 w가 맨 앞입니다)
        self.q = np.array([1.0, 0.0, 0.0, 0.0])

    def timer_callback(self):
        try:
            # 1. 센서로부터 9축 Raw 데이터 읽기
            # ax, ay, az (단위: g), gx, gy, gz (단위: degrees/s)
            ax, ay, az, gx, gy, gz = self.icm.read_accelerometer_gyro_data()
            # mx, my, mz (단위: uT - 마이크로테슬라)
            mx, my, mz = self.icm.read_magnetometer_data()
            
        except Exception as e:
            self.get_logger().warn(f'데이터 읽기 실패: {e}')
            return

        # 2. 단위 변환 (ROS 표준 및 Madgwick 필터 요구사항 맞춤)
        # 가속도: g -> m/s^2 변환
        accel_mss = np.array([ax, ay, az]) * 9.80665
        # 자이로: deg/s -> rad/s 변환
        gyro_rads = np.radians(np.array([gx, gy, gz]))
        # 지자기: uT (Madgwick 필터는 내부적으로 정규화하므로 그대로 사용)
        mag_ut = np.array([mx, my, mz])

        # 3. 9축 Madgwick 필터 업데이트 (MARG: Magnetic, Angular Rate, and Gravity)
        # 이전 쿼터니언(self.q)에 현재 센서 값을 넣어 새로운 자세를 도출합니다.
        self.q = self.madgwick.updateMARG(self.q, gyr=gyro_rads, acc=accel_mss, mag=mag_ut)

        # ahrs 라이브러리의 쿼터니언은 [w, x, y, z] 순서이므로, ROS용 [x, y, z, w]로 분리
        qw, qx, qy, qz = self.q

        # 4. ROS 2 Imu 메시지 발행
        now = self.get_clock().now().to_msg()
        
        imu_msg = Imu()
        imu_msg.header.stamp = now
        imu_msg.header.frame_id = 'imu_link'
        
        # 방향 (필터링된 쿼터니언)
        imu_msg.orientation.x = qx
        imu_msg.orientation.y = qy
        imu_msg.orientation.z = qz
        imu_msg.orientation.w = qw
        
        # 각속도 및 선형 가속도
        imu_msg.angular_velocity.x = gyro_rads[0]
        imu_msg.angular_velocity.y = gyro_rads[1]
        imu_msg.angular_velocity.z = gyro_rads[2]

        imu_msg.linear_acceleration.x = accel_mss[0]
        imu_msg.linear_acceleration.y = accel_mss[1]
        imu_msg.linear_acceleration.z = accel_mss[2]

        self.imu_pub.publish(imu_msg)

        # (선택) 지자기 데이터도 별도로 퍼블리시 (디버깅/기타 노드용)
        mag_msg = MagneticField()
        mag_msg.header.stamp = now
        mag_msg.header.frame_id = 'imu_link'
        mag_msg.magnetic_field.x = mag_ut[0] / 1000000.0  # uT를 Tesla로 변환
        mag_msg.magnetic_field.y = mag_ut[1] / 1000000.0
        mag_msg.magnetic_field.z = mag_ut[2] / 1000000.0
        self.mag_pub.publish(mag_msg)

        # 5. TF 브로드캐스팅 (odom -> base_link)
        t = TransformStamped()
        t.header.stamp = now
        t.header.frame_id = 'odom'
        t.child_frame_id = 'base_link'
        
        # 위치는 고정
        t.transform.translation.x = 0.0
        t.transform.translation.y = 0.0
        t.transform.translation.z = 0.0
        
        # 회전 적용
        t.transform.rotation.x = qx
        t.transform.rotation.y = qy
        t.transform.rotation.z = qz
        t.transform.rotation.w = qw

        self.tf_broadcaster.sendTransform(t)

def main(args=None):
    rclpy.init(args=args)
    node = Icm20948MadgwickNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()