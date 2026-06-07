import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
from sensor_msgs.msg import Imu
from collections import deque
from scipy.spatial.transform import Rotation as R
import math
import sys

try:
    import RPi.GPIO as GPIO
    from adafruit_servokit import ServoKit
except ImportError:
    class MockGPIO:
        BCM = OUT = HIGH = LOW = 0
        def setmode(self, m): pass
        def setup(self, p, m): pass
        class PWM:
            def __init__(self, p, h): pass
            def start(self, d): pass
            def stop(self): pass
    GPIO = MockGPIO()
    class MockServoKit:
        def __init__(self, channels): self.servo = [MockServo() for _ in range(channels)]
    class MockServo:
        def __init__(self): self.angle = 90.0
        def set_pulse_width_range(self, min_p, max_p): pass # 모킹 추가
    ServoKit = MockServoKit

class IntegratedTofuController(Node):
    def __init__(self):
        super().__init__('integrated_tofu_controller')

        # ── 1. 확정 물리 파라미터 (와이드 차체 규격) ──
        self.v = 0.5              
        self.wheelbase = 200.0    # 축간거리 (200mm)
        self.track_width = 360.0  # 윤거 (360mm)
        self.r = 0.0425           
        self.e = 8.0              
        self.neutral_angle = 90.0 
        self.hz = 10              

        # ── 2. 등속 운동 기반 타겟 싱크 딜레이 (1.0초 딜레이) ──
        self.front_delay = int((0.31 / self.v) * self.hz)  
        self.rear_delay = int(((0.31 + (self.wheelbase / 1000.0)) / self.v) * self.hz) 
        
        self.left_buffer = deque(maxlen=self.rear_delay + 1)
        self.right_buffer = deque(maxlen=self.rear_delay + 1)

        # ── 3. 실시간 2축(Pitch, Roll) PID 제어 변수 선언 ──
        self.kp_pitch, self.ki_pitch, self.kd_pitch = 0.5, 0.05, 0.1
        self.kp_roll,  self.ki_roll,  self.kd_roll  = 0.6, 0.05, 0.12

        self.err_sum_pitch, self.prev_err_pitch = 0.0, 0.0
        self.err_sum_roll,  self.prev_err_roll  = 0.0, 0.0
        
        self.last_imu_time = self.get_clock().now()
        self.current_pitch = 0.0
        self.current_roll = 0.0

        # ── 4. 🔥 [S100 최적화] 주행 모터 핀맵 및 15kHz 독립 주파수 설정 ──
        # 팀장님이 다시 정립해주신 최종 주행 모터 핀맵 매핑 완벽 고정
        self.PIN_FL = 18  # 앞왼쪽
        self.PIN_RL = 19  # 뒤왼쪽
        self.PIN_FR = 13  # 앞오른쪽
        self.PIN_RR = 12  # 뒤오른쪽

        GPIO.setmode(GPIO.BCM)
        pins = [self.PIN_FL, self.PIN_RL, self.PIN_FR, self.PIN_RR]
        for pin in pins: 
            GPIO.setup(pin, GPIO.OUT)

        # 🛠️ 라즈베리 파이 5 하드웨어 타이머 충돌 차단을 위한 15kHz 초정밀 채널 미세 분리
        self.pwm_fl = GPIO.PWM(self.PIN_FL, 15000)
        self.pwm_rl = GPIO.PWM(self.PIN_RL, 15005)
        self.pwm_fr = GPIO.PWM(self.PIN_FR, 15010)
        self.pwm_rr = GPIO.PWM(self.PIN_RR, 15015)

        max_motor_rpm = 300.0
        target_rpm = (self.v * 60) / (2 * math.pi * self.r)
        self.driving_duty = max(0.0, min(100.0, (target_rpm / max_motor_rpm) * 100.0))

        # ── 5. 🔥 [S100 최적화] PCA9685 서보 채널 정의 및 하드웨어 펄스 보정 ──
        # 팀장님이 지정하신 최종 서보 채널 인덱스
        self.SERVO_FL = 0  # 앞왼쪽
        self.SERVO_RL = 1  # 뒤왼쪽
        self.SERVO_FR = 2  # 앞오른쪽
        self.SERVO_RR = 3  # 뒤오른쪽
        self.servo_channels = [self.SERVO_FL, self.SERVO_RL, self.SERVO_FR, self.SERVO_RR]

        try:
            self.kit = ServoKit(channels=16)
            # 🛠️ 20~30도 각도 부족 현상을 완벽 차단하는 고토크 모터 전용 600~2400µs 매핑 강제 주입
            for ch in self.servo_channels:
                self.kit.servo[ch].set_pulse_width_range(600, 2400)
            self.get_logger().info('✅ [S100 사양] PCA9685 펄스 폭 폭 보정 완료 및 정상 가동!')
        except Exception as e:
            self.get_logger().error(f'❌ 서보 드라이버 초기화 실패: {e}')

        # ── 6. 수신 토픽 링크 설정 ──
        self.height_sub = self.create_subscription(Float32MultiArray, '/robot/wheel_path_heights', self.height_cb, 10)
        self.imu_sub = self.create_subscription(Imu, '/imu/data', self.imu_cb, 10)

        # 출발
        self.start_driving()

    def start_driving(self):
        # 우측 라인(FR, RR)은 물리 대칭 구조이므로 방향 반전을 위한 100 - Duty 연산 처리
        duty_left = self.driving_duty
        duty_right = 100.0 - self.driving_duty

        self.get_logger().info(f'🚀 [S100 하드웨어 동기화 가동] 좌측: {duty_left:.1f}% / 우측: {duty_right:.1f}% 출력 시작')
        self.pwm_fl.start(duty_left)
        self.pwm_rl.start(duty_left)
        self.pwm_fr.start(duty_right)
        self.pwm_rr.start(duty_right)

    def imu_cb(self, msg):
        q = msg.orientation
        if q.w == 0.0 and q.x == 0.0 and q.y == 0.0 and q.z == 0.0: return
            
        r_imu = R.from_quat([q.x, q.y, q.z, q.w])
        roll_rad, pitch_rad, _ = r_imu.as_euler('xyz', degrees=False)
        self.current_roll = math.degrees(roll_rad)
        self.current_pitch = math.degrees(pitch_rad)

    def height_cb(self, msg):
        if len(msg.data) < 26: return
            
        h_l, h_r = msg.data[5], msg.data[25]
        self.left_buffer.append(h_l)
        self.right_buffer.append(h_r)

        if len(self.left_buffer) < self.rear_delay: return

        # ① Feedforward 지형 예측 값
        ff_fl = self.left_buffer[-self.front_delay]  
        ff_fr = self.right_buffer[-self.front_delay]
        ff_rl = self.left_buffer[0]                  
        ff_rr = self.right_buffer[0]

        # ── ② 실시간 시간(dt) 기반 2축 디지털 PID 피드백 루프 ──
        current_time = self.get_clock().now()
        dt = (current_time - self.last_imu_time).nanoseconds / 1e9
        if dt <= 0.0: dt = 0.1 
        self.last_imu_time = current_time

        err_pitch = self.current_pitch
        err_roll  = self.current_roll

        self.err_sum_pitch = max(-10.0, min(10.0, self.err_sum_pitch + (err_pitch * dt)))
        self.err_sum_roll  = max(-10.0, min(10.0, self.err_sum_roll + (err_roll * dt)))

        err_deriv_pitch = (err_pitch - self.prev_err_pitch) / dt
        err_deriv_roll  = (err_roll - self.prev_err_roll) / dt

        self.prev_err_pitch = err_pitch
        self.prev_err_roll  = err_roll

        # PID 공식 결합 최종 오차각 도출
        pid_angle_pitch = (self.kp_pitch * err_pitch) + (self.ki_pitch * self.err_sum_pitch) + (self.kd_pitch * err_deriv_pitch)
        pid_angle_roll  = (self.kp_roll * err_roll) + (self.ki_roll * self.err_sum_roll) + (self.kd_roll * err_deriv_roll)

        # 각도를 하드웨어 mm 복원량으로 투영 변환
        fb_pitch = math.sin(math.radians(pid_angle_pitch)) * (self.wheelbase / 2)
        fb_roll  = math.sin(math.radians(pid_angle_roll)) * (self.track_width / 2)

        # ③ 통합 서스펜션 목표 높이 명령 (Feedforward + PID Feedback)
        cmd_heights = [
            -ff_fl + fb_pitch + fb_roll,  # FL (0번 채널)
            -ff_rl - fb_pitch + fb_roll,  # RL (1번 채널)
            -ff_fr + fb_pitch - fb_roll,  # FR (2번 채널)
            -ff_rr - fb_pitch - fb_roll   # RR (3번 채널)
        ]

        # ④ 🔥 [S100 최적화 수정] 인덱스 하드코딩 방식에서 팀장님 지정 좌우 대칭 기구학 매핑으로 리팩토링
        for i, delta_h in enumerate(cmd_heights):
            ch_idx = self.servo_channels[i]
            ratio = max(-1.0, min(1.0, delta_h / self.e)) 
            delta_theta = math.degrees(math.asin(ratio))

            # 🛠️ 물리 매핑 보정: 좌측 라인(0, 1번)은 정방향(+), 우측 라인(2, 3번)은 대칭 구조 역방향(-)
            if ch_idx == self.SERVO_FL or ch_idx == self.SERVO_RL:
                final_angle = self.neutral_angle + delta_theta
            else:
                final_angle = self.neutral_angle - delta_theta

            self.kit.servo[ch_idx].angle = max(0.0, min(180.0, final_angle))

    def stop_driving(self):
        self.get_logger().warn('🛑 [시스템 셧다운] 주행 모터 안전 정지 및 탈출')
        self.pwm_fl.stop()
        self.pwm_rl.stop()
        self.pwm_fr.stop()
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
        node.stop_driving()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
