# Stabilization_Robot
캡스톤
ㅎㅇㅎㅇ
김선무말랭이

## Usage Instructions
Connect the camera power and execute the following commands:

```bash
$ sb
```

Run the camera node:
```bash
$ tof_node
```

## Scan CUBE EYE Camera
```bash
$ tof_scan
```

## Connect Camera Source (Camera Index)
```bash
$ tof_connect
or
$ ros2 service call /cubeeye_camera_node/connect cubeeye_camera/srv/Connect "{index: 0}"
```

## Run Camera (Frame Type)
Run Amplitude and Depth (type: 6):
```bash
$ tof_
or
$ ros2 service call /cubeeye_camera_node/run cubeeye_camera/srv/Run "{type: 6}"
```

----------------------------------------------------------------------------------------------------

#### Stop Camera
```bash---
$ tof_stop
or
$ ros2 service call /cubeeye_camera_node/stop cubeeye_camera/srv/Stop
```

#### Disconnect Camera
```bash
$ tof_disconnect
or
$ ros2 service call /cubeeye_camera_node/disconnect cubeeye_camera/srv/Disconnect
```

----------------------------------------------------------------------------------------------------

### IMU Sensor(MPU6050) node
open the new terminal

## build
imu_build

or

cd ~/ros2_ws
colcon build --packages-select imu_pkg

## run
imu_node

or

ros2 run imu_pkg mpu6050_node

## check data - (open the another terminal)
ros2 topic echo /imu/data

----------------------------------------------------------------------------------------------------

### depth processor node

## build
process_build

or

colcon build --symlink-install --packages-select depth_calc_pkg

## run
process_node

or

ros2 run depth_calc_pkg depth_processor

## data check
ros2 topic echo /robot/wheel_path_heights