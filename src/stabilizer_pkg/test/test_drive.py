import time
import math
import sys

try:
    import RPi.GPIO as GPIO
except ImportError:
    print("❌ 라즈베리 파이 환경이 아닙니다. 실차에서 실행해주세요.")
    sys.exit(1)

# ── 1. 물리 파라미터 기반 등속 Duty Cycle 계산 ──
v = 0.5               # 목표 등속도 (0.5 m/s)
r = 0.0425            # 바퀴 반지름 (42.5 mm -> 0.0425 m)
max_motor_rpm = 300.0 # 모터 최대 RPM

target_rpm = (v * 60) / (2 * math.pi * r)
driving_duty = (target_rpm / max_motor_rpm) * 100.0
driving_duty = max(0.0, min(100.0, driving_duty)) # 약 37.4% 고정

# ── 2. 라즈베리 파이 5 추천 안전 하드웨어 PWM BCM 핀맵 ──
PIN_FL = 12  # 앞왼쪽 (물리 32번 기둥)
PIN_FR = 13  # 앞오른쪽 (물리 33번 기둥)
PIN_RL = 18  # 뒤왼쪽 (물리 12번 기둥)
PIN_RR = 19  # 뒤오른쪽 (물리 35번 기둥)

print("⚙️ [하드웨어] GPIO 핀 모드 설정 중...")
GPIO.setmode(GPIO.BCM)
pins = [PIN_FL, PIN_FR, PIN_RL, PIN_RR]

for pin in pins:
    GPIO.setup(pin, GPIO.OUT)

# 1kHz 주파수로 각 바퀴의 하드웨어 PWM 인스턴스 전역 생성
global pwm_fl, pwm_fr, pwm_rl, pwm_rr
pwm_fl = GPIO.PWM(PIN_FL, 1000)
pwm_fr = GPIO.PWM(PIN_FR, 1000)
pwm_rl = GPIO.PWM(PIN_RL, 1000)
pwm_rr = GPIO.PWM(PIN_RR, 1000)

print(f"🚀 [구동 시작] 4륜 동시 0.5 m/s 등속 주행 테스트 (출력: {driving_duty:.1f}%)")
print("⚠️  주의: 바퀴를 반드시 공중에 띄우고 테스트하십시오! (3초 후 구동)")
time.sleep(3.0)

try:
    # 4개 바퀴 전압 공급 시작!
    pwm_fl.start(driving_duty)
    pwm_fr.start(driving_duty)
    pwm_rl.start(driving_duty)
    pwm_rr.start(driving_duty)
    
    print("🏃 로봇이 전진하고 있습니다... (5초간 구동)")
    time.sleep(5.0)

except KeyboardInterrupt:
    print("\n🛑 사용자에 의해 테스트가 강제 중단되었습니다.")

finally:
    print("🛑 [테스트 종료] 모터 급제동 및 라즈베리 파이 5 소멸자 버그 방어 알고리즘 가동")
    
    # 파이 5 가비지 컬렉터 충돌 방지를 위해 수동 파괴
    for motor_name in ['pwm_fl', 'pwm_fr', 'pwm_rl', 'pwm_rr']:
        if motor_name in globals():
            try:
                globals()[motor_name].stop()
            except Exception:
                pass
            del globals()[motor_name]
            
    try:
        GPIO.cleanup()
    except Exception:
        pass

    print("✅ 하드웨어 정리 완료. 안전하게 종료되었습니다.")
    sys.exit(0)
    