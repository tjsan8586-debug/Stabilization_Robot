import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
from sensor_msgs.msg import Imu
from collections import deque
import math

# ── 하드웨어 라이브러리 예외 처리 (PC 디버깅 호환용) ──
try:
    import RPi.GPIO as GPIO
    from adafruit_servokit import ServoKit
except ImportError:
    # 라이브러리 없을 때 에러 방지용 Mock 클래스들
    class MockGPIO:
        BCM = OUT = HIGH = LOW = 0
        def setmode(self, m): pass
        def setup(self, p, m): pass
        def output(self, p, v): pass
        class PWM:
            def __init__(self, p, h): pass
            def start(self, d): pass
            def stop(self): pass
    GPIO = MockGPIO()
    class MockServoKit:
        def __init__(self, channels): self.servo = [MockServo() for _ in range(channels)]
    class MockServo:
        def __init__(self): self.angle = 90.0
    ServoKit = MockServoKit

class IntegratedTofuController(Node):
    def __init__(self):
        super().__init__('integrated_tofu_controller')

        # ── 1. 확정 물리 파라미터 설정 ──
        self.v = 0.5              # 주행 속도 (0.5 m/s 고정)
        self.wheelbase = 240.0    # 축간거리 (240 mm)
        self.track_width = 150.0  # 윤거 (150 mm)
        self.r = 0.0425           # 바퀴 반지름 (42.5 mm -> 0.0425 m)
        self.e = 8.0              # 편심량 (8.0 mm)
        self.neutral_angle = 90.0 # 서보모터 중립 각도 (물리 조립 기준점)
        self.hz = 10              # 제어 주기 (10Hz, 0.1초)

        # ── 2. 지연 샘플 수 계산 (0.1초 주기 기준) ──
        self.front_delay = int((0.31 / self.v) * self.hz)  # 6 샘플 지연 (0.6초 전)
        self.rear_delay = int((0.55 / self.v) * self.hz)   # 11 샘플 지연 (1.1초 전)
        
        # 지형 데이터 보관용 큐
        self.left_buffer = deque(maxlen=self.rear_delay + 1)
        self.right_buffer = deque(maxlen=self.rear_delay + 1)

        # IMU 및 피드백 게인
        self.current_pitch = 0.0
        self.current_roll = 0.0
        self.kp = 0.5             # 피드백 P 게인

        # ── 3. 주행 DC 모터 하드웨어 핀 및 PWM 설정 ──
        self.PIN_FL_PWM, self.PIN_FL_DIR = 12, 22
        self.PIN_FR_PWM, self.PIN_FR_DIR = 13, 23
        self.PIN_RL_PWM, self.PIN_RL_DIR = 18, 24
        self.PIN_RR_PWM, self.PIN_RR_DIR = 19, 25

        GPIO.setmode(GPIO.BCM)
        pins = [self.PIN_FL_PWM, self.PIN_FL_DIR, self.PIN_FR_PWM, self.PIN_FR_DIR,
                self.PIN_RL_PWM, self.PIN_RL_DIR, self.PIN_RR_PWM, self.PIN_RR_DIR]
        for pin in pins:
            GPIO.setup(pin, GPIO.OUT)

        self.pwm_fl = GPIO.PWM(self.PIN_FL_PWM, 1000)
        self.pwm_fr = GPIO.PWM(self.PIN_FR_PWM, 1000)
        self.pwm_rl = GPIO.PWM(self.PIN_RL_PWM, 1000)
        self.pwm_rr = GPIO.PWM(self.PIN_RR_PWM, 1000)

        # 42.5mm 바퀴 기준 0.5m/s 속도를 내기 위한 고정 Duty Cycle 계산 (112.3 RPM)
        # 모터 최대 RPM을 300으로 가정 시 약 37.4% 출력
        max_motor_rpm = 300.0
        target_rpm = (self.v * 60) / (2 * math.pi * self.r)
        self.driving_duty = (target_rpm / max_motor_rpm) * 100.0
        self.driving_duty = max(0.0, min(100.0, self.driving_duty))

        # ── 4. 서스펜션 서보모터 드라이버 설정 (PCA9685) ──
        try:
            self.kit = ServoKit(channels=16)
            self.servo_channels = [0, 1, 2, 3] # FL:0, FR:1, RL:2, RR:3 번 핀
            self.get_logger().info('✅ PCA9685 서보 드라이버 연결 성공!')
        except Exception as e:
            self.get_logger().error(f'❌ 서보 드라이버 초기화 실패: {e}')

        # ── 5. ROS 2 통신 설정 (Sensing 노드 토픽 및 IMU 토픽 구독) ──
        self.height_sub = self.create_subscription(
            Float32MultiArray, '/robot/wheel_heights', self.height_cb, 10
        )
        self.imu_sub = self.create_subscription(
            Imu, '/imu/data', self.imu_cb, 10
        )

        # ── 6. 노드 구동과 동시에 0.5m/s 등속 주행 모터 스타트 (출발!) ──
        self.start_driving()

    def start_driving(self):
        self.get_logger().info(f'🚀 [등속 주행 시작] 0.5 m/s 전진 시작 (Duty: {self.driving_duty:.1f}%)')
        GPIO.output(self.PIN_FL_DIR, GPIO.HIGH)
        GPIO.output(self.PIN_FR_DIR, GPIO.HIGH)
        GPIO.output(self.PIN_RL_DIR, GPIO.HIGH)
        GPIO.output(self.PIN_RR_DIR, GPIO.HIGH)
        
        self.pwm_fl.start(self.driving_duty)
        self.pwm_fr.start(self.driving_duty)
        self.pwm_rl.start(self.driving_duty)
        self.pwm_rr.start(self.driving_duty)

    def imu_cb(self, msg):
        # 50Hz 속도로 들어오는 쿼터니언을 오일러 각도(Pitch, Roll)로 변환
        q = msg.orientation
        sinr_cosp = 2 * (q.w * q.x + q.y * q.z)
        cosr_cosp = 1 - 2 * (q.x * q.x + q.y * q.y)
        self.current_roll = math.degrees(math.atan2(sinr_cosp, cosr_cosp))

        sinp = 2 * (q.w * q.y - q.z * q.x)
        if abs(sinp) >= 1:
            self.current_pitch = math.degrees(math.copysign(math.pi / 2, sinp))
        else:
            self.current_pitch = math.degrees(math.asin(sinp))

    def height_cb(self, msg):
        if len(msg.data) < 26: # Sensing 노드 데이터 인덱스 검사
            return
            
        # Sensing 노드의 요철 예측 데이터 추출 (Index 5와 25)
        h_l, h_r = msg.data[5], msg.data[25]
        self.left_buffer.append(h_l)
        self.right_buffer.append(h_r)

        # 지연 버퍼가 채워지기 전에는 제어 보류 (중립 90도 유지)
        if len(self.left_buffer) < self.rear_delay:
            return

        # ① Feedforward 연산 (과거 지형 데이터 시간차로 꺼내기)
        ff_fl = self.left_buffer[-self.front_delay]  # 0.6초 전 데이터
        ff_fr = self.right_buffer[-self.front_delay]
        ff_rl = self.left_buffer[0]                  # 1.1초 전 데이터
        ff_rr = self.right_buffer[0]

        # ② Feedback 연산 (50Hz IMU 오차 실시간 보정 mm 환산)
        fb_pitch = self.kp * math.sin(math.radians(self.current_pitch)) * (self.wheelbase / 2)
        fb_roll  = self.kp * math.sin(math.radians(self.current_roll)) * (self.track_width / 2)

        # ③ 통합 서스펜션 목표 높이 명령 (mm 단위)
        cmd_heights = [
            -ff_fl + fb_pitch + fb_roll,  # FL
            -ff_fr + fb_pitch - fb_roll,  # FR
            -ff_rl - fb_pitch + fb_roll,  # RL
            -ff_rr - fb_pitch - fb_roll   # RR
        ]

        # ④ 편심량 8mm 기반 역기구학 연산 수행 및 서보모터 구동
        for i, delta_h in enumerate(cmd_heights):
            ratio = delta_h / self.e
            ratio = max(-1.0, min(1.0, ratio)) # 8mm 한계 Saturation 보호

            # 역기구학 각도 계산
            delta_theta = math.degrees(math.asin(ratio))

            # 우측 바퀴 조립 반전 대칭 처리
            if i % 2 == 1:
                final_angle = self.neutral_angle - delta_theta
            else:
                final_angle = self.neutral_angle + delta_theta

            # 서보모터 동작 범위 보호 (0도 ~ 180도)
            final_angle = max(0.0, min(180.0, final_angle))
            
            # 실제 서보모터 신호 전송
            self.kit.servo[self.servo_channels[i]].angle = final_angle

    def stop_driving(self):
        # 노드가 꺼질 때 주행 모터를 안전하게 정지시키는 방어 코드 (멈춤!)
        self.get_logger().warn('🛑 [주행 종료] 모터 전원 차단 및 정지합니다.')
        self.pwm_fl.stop()
        self.pwm_fr.stop()
        self.pwm_rl.stop()
        self.pwm_rr.stop()
        GPIO.cleanup()

def main(args=None):
    rclpy.init(args=args)
    node = IntegratedTofuController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_driving() # 꺼질 때 무조건 모터 정지 수행
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()