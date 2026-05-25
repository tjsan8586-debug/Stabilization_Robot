import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
import math
import time

# PCA9685 하드웨어 구동을 위한 라이브러리
try:
    from adafruit_servokit import ServoKit
except ImportError:
    # 하드웨어 라이브러리가 없을 때 테스트를 위한 가상 클래스 (에러 방지용)
    class MockServoKit:
        def __init__(self, channels): self.servo = [MockServo() for _ in range(channels)]
    class MockServo:
        def __init__(self): self.angle = 90.0
    ServoKit = MockServoKit

class ActuationEngine(Node):
    def __init__(self):
        super().__init__('actuation_engine')

        # ── 1. 하드웨어 스펙 파라미터 선언 ──
        self.declare_parameter('eccentricity_mm', 15.0)  # 편심량 (e)
        self.declare_parameter('neutral_angle_deg', 90.0) # 평지 기준 중립 각도
        
        self.e = self.get_parameter('eccentricity_mm').value
        self.neutral_angle = self.get_parameter('neutral_angle_deg').value

        # ── 2. 서보 드라이버 하드웨어 초기화 (PCA9685 16채널) ──
        try:
            self.kit = ServoKit(channels=16)
            self.get_logger().info('✅ PCA9685 서보 드라이버 연결 성공!')
        except Exception as e:
            self.get_logger().error(f'❌ 서보 드라이버 초기화 실패: {e}')

        # ── 3. 채널 매핑 설정 (FL:0, FR:1, RL:2, RR:3 번 핀에 꽂았다고 가정) ──
        self.servo_channels = [0, 1, 2, 3] 

        # ── 4. Control 노드로부터 목표 높이(mm) 수신 ──
        self.subscription = self.create_subscription(
            Float32MultiArray,
            '/robot/target_heights',
            self.target_height_callback,
            10
        )
        self.get_logger().info('🚀 Actuation 노드가 구동 준비를 마쳤습니다 (100ms 주기 대응)')

    def target_height_callback(self, msg):
        """
        msg.data 구조: [FL_mm, FR_mm, RL_mm, RR_mm]
        """
        if len(msg.data) < 4:
            return

        target_angles = []

        for i, delta_h in enumerate(msg.data):
            # ── 1. 기구학 한계 제한 (Saturation 로직) ──
            # 편심량 e를 넘어가는 높이 명령이 들어오면 잘라내서 버그 방지
            ratio = delta_h / self.e
            if ratio > 1.0:
                ratio = 1.0
                self.get_logger().warn(f'⚠️ 바퀴 [{i}] 최대 상승 한계 도달!', throttle_duration_sec=2.0)
            elif ratio < -1.0:
                ratio = -1.0
                self.get_logger().warn(f'⚠️ 바퀴 [{i}] 최대 하강 한계 도달!', throttle_duration_sec=2.0)

            # ── 2. 편심휠 역기구학 공식 적용 (Inverse Kinematics) ──
            # 각도 변화량 구하기 (라디안 -> 디그리 변환)
            delta_theta_deg = math.degrees(math.asin(ratio))

            # ── 3. 중립 각도(90도)에 더해서 최종 제어각 산출 ──
            # 기구부 조립 방향에 따라 바퀴별로 + / - 반전이 필요할 수 있음
            if i % 2 == 1: # 예: 오른쪽 바퀴들(FR, RR)은 대칭 조립이므로 반전 처리 필요할 때
                final_angle = self.neutral_angle - delta_theta_deg
            else:
                final_angle = self.neutral_angle + delta_theta_deg

            # 서보모터 하드웨어 물리 한계 보호 (0도 ~ 180도)
            final_angle = max(0.0, min(180.0, final_angle))
            target_angles.append(final_angle)

            # ── 4. 실제 서보모터 구동 신호 쏘기 (PWM 전송) ──
            channel = self.servo_channels[i]
            self.kit.servo[channel].angle = final_angle

        # 디버깅 로그 출력 (1초에 한 번만)
        self.get_logger().info(
            f'🎯 모터 각도 전송 -> FL:{target_angles[0]:.1f}°, FR:{target_angles[1]:.1f}°, RL:{target_angles[2]:.1f}°, RR:{target_angles[3]:.1f}°', 
            throttle_duration_sec=1.0
        )

def main(args=None):
    rclpy.init(args=args)
    node = ActuationEngine()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
    