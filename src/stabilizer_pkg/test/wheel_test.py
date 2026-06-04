import time
from adafruit_servokit import ServoKit

print("--- 바퀴 모터 3초 제어 테스트 시작 ---")

try:
    # 1. 16채널 서보키트 보드 연결 (사진의 SDA/SCL 핀을 통해 통신)
    kit = ServoKit(channels=16)
    
    # 2. 바퀴가 연결된 1번 채널 모터의 신호 범위 세팅
    kit.servo[1].set_pulse_width_range(500, 2500)
    
    # 3. 바퀴 앞으로 돌리기 (180도 방향으로 최대 구동)
    print("🚀 바퀴를 앞으로 회전합니다! (3초 동안)")
    kit.servo[1].angle = 180
    
    # 4. 3초 동안 달리기 상태 유지
    time.sleep(3.0)
    
    # 5. 바퀴 정지 (일반적인 서보 제어에서 중간값인 90도는 정지 또는 중립 위치를 뜻합니다)
    print("🛑 3초 경과! 바퀴를 정지합니다.")
    kit.servo[1].angle = 90

    print("테스트가 성공적으로 완료되었습니다.")

except ValueError:
    print("\n[에러] 모터 드라이버 보드(0x40)를 찾을 수 없습니다.")
    print("팁: 사진 속 센서가 꽂힌 빵판의 SDA/SCL 라인에 모터 보드의 SDA/SCL도 함께 잘 연결되었는지 확인하세요.")
except Exception as e:
    print(f"\n[기타 에러]: {e}")
