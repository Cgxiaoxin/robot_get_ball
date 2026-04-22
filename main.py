import cv2
import time
import numpy as np
import pyrealsense2 as rs
from Robotic_Arm import RoboticArm
from linkerbot import O6
from ball_detector.ball_detector import detect_balls, pipeline, align, intr

# ================== 配置参数 ==================
ROBOT_IP = "10.42.0.101"
# DETECTION_INTERVAL = 0.5  # 检测间隔（秒）
PICK_HEIGHT_OFFSET = 50  # 抓取高度偏移（米）
PICK_HEIGHT_OFFSET1 = 100  # 抓取高度偏移（米）

# ================= 手臂初始化 ==================
get_hand = [0, 0, 0, 0, 0, 0]
put_hand = [100, 100, 100, 100, 100, 100]
hand = O6(
    side="left",
    interface_name="PCAN_USBBUS1",
    interface_type="pcan"
)

def grip_control(data:list):
    if len(data) != 6:
        print("Error: 数据长度应为6")
        return
    hand.angle.set_angles(data)

# ================== 主程序 ==================
def main():
    print("初始化机械臂...")
    robot = RoboticArm(ROBOT_IP)
    robot.connect()
    print("机械臂连接成功！")

    # 移动到初始位置
    print("移动到初始位置...")
    robot.move_cart(0.346, 0.115, 0.284)
    time.sleep(1)

    # 抓手打开
    grip_control(put_hand)
    print("开始球体检测与抓取循环...")
    print("按 'q' 键退出程序")

    try:
        while True:
            # 检测球体
            balls, detect_img = detect_balls()

            cv2.imshow("Ball Detection", detect_img)
            if balls:
                print(f"\n检测到 {len(balls)} 个球体:")
                for i, ball in enumerate(balls):
                    print(f"  球体 {i+1}: {ball['color']}, "
                          f"位置={ball['center_3d']}, "
                          f"半径={ball['radius']}m, "
                          f"置信度={ball['confidence']}")

                # 转换格式并获取世界坐标
                detected_balls_for_arm = []
                for ball in balls:
                    # 将 3D 坐标投影回像素坐标
                    cx, cy, cz = ball['center_3d']
                    pixel = rs.rs2_project_point_to_pixel(intr, [cx, cy, cz])
                    u, v = int(pixel[0]), int(pixel[1])

                    detected_balls_for_arm.append({
                        'color': ball['color'],
                        'coordinates': [u, v, cz]  # [像素u, 像素v, 深度z(米)]
                    })

                # 获取世界坐标
                print("\n计算球体世界坐标...")
                world_positions = robot.get_ball(detected_balls_for_arm)

                # 依次抓取每个球
                for i, world_pos in enumerate(world_positions):
                    ball_color = balls[i]['color']
                    x, y, z = world_pos[0], world_pos[1], world_pos[2]

                    print(f"\n准备抓取 {ball_color} 球体...")
                    print(f"  世界坐标: x={x:.4f}, y={y:.4f}, z={z:.4f}")

                    # 移动到球体上方
                    print(f"  移动到球体上方...")
                    ret = robot.move_cart(x /1000, y /1000, (z + PICK_HEIGHT_OFFSET1)/1000)

                    if ret == 1:
                        print(f"  ✓ 成功移动到球体上方")
                        time.sleep(0.5)

                        # 下降到球体位置
                        print(f"  下降到球体位置...")
                        ret = robot.move_cart(x /1000, y /1000, z /1000 - 0.065)

                        if ret == 1:
                            print(f"  ✓ 成功到达 {ball_color} 球体位置")
                            time.sleep(0.5)

                            # 抓取动作
                            print(f"  执行抓取...")
                            grip_control(get_hand)
                            time.sleep(1)

                            # 抬起
                            print(f"  抬起球体...")
                            ret = robot.move_cart(x /1000, y /1000, (z + PICK_HEIGHT_OFFSET1)/1000)
                            if ret == 1:
                                print(f"  ✓ 成功抬起球体")
                            time.sleep(0.5)
                        else:
                            print(f"  ✗ 下降失败，错误码: {ret}")
                    else:
                        print(f"  ✗ 移动到上方失败，错误码: {ret}")

                    time.sleep(0.5)
                    robot.move_cart(0.346, 0.115, 0.284)
                    grip_control(put_hand)


                # 清空已处理的球体列表
                robot.orange.clear()
                robot.blue.clear()
                robot.red.clear()

            else:
                print("未检测到球体")

            # 检查是否按下 'q' 键退出（短暂等待以更新窗口）
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n用户请求退出")
                break

            # 检测间隔
            # time.sleep(DETECTION_INTERVAL)

    except KeyboardInterrupt:
        print("\n\n程序被用户中断")

    finally:
        print("清理资源...")
        pipeline.stop()
        cv2.destroyAllWindows()
        print("程序结束")


if __name__ == "__main__":
    main()
