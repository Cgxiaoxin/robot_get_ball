import cv2
import numpy as np
import pyrealsense2 as rs
from collections import deque
import os
from Robotic_Arm import RoboticArm
from linkerbot import O6
import time

WIDTH, HEIGHT, FPS = 640, 480, 30
MAX_TRACKING_DISTANCE = 30
MIN_DETECTION_FRAMES = 3
TRACKING_HISTORY_SIZE = 5
MIN_CONFIDENCE = 0.65

# 机械臂IP地址
ROBOT_IP = "10.42.0.101"

get_hand = []
put_hand = []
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

class BallTracker:
    def __init__(self):
        self.tracked_balls = []
        self.next_id = 0

    def update(self, detections):
        if not self.tracked_balls:
            for det in detections:
                self._add_new_ball(det)
            return self.get_stable_balls()

        used_detections = set()
        for ball in self.tracked_balls:
            best_match = None
            best_dist = MAX_TRACKING_DISTANCE

            for i, det in enumerate(detections):
                if i in used_detections or det["color"] != ball["color"]:
                    continue
                dist = np.sqrt((det["u"] - ball["history"][-1][0])**2 +
                             (det["v"] - ball["history"][-1][1])**2)
                if dist < best_dist:
                    best_dist = dist
                    best_match = i

            if best_match is not None:
                det = detections[best_match]
                ball["history"].append((det["u"], det["v"], det["z"]))
                ball["confidences"].append(det["confidence"])
                ball["frames_detected"] += 1
                ball["frames_missing"] = 0
                used_detections.add(best_match)
            else:
                ball["frames_missing"] += 1

        for i, det in enumerate(detections):
            if i not in used_detections:
                self._add_new_ball(det)

        self.tracked_balls = [b for b in self.tracked_balls if b["frames_missing"] < 5]
        return self.get_stable_balls()

    def _add_new_ball(self, det):
        self.tracked_balls.append({
            "id": self.next_id,
            "color": det["color"],
            "history": deque([(det["u"], det["v"], det["z"])], maxlen=TRACKING_HISTORY_SIZE),
            "confidences": deque([det["confidence"]], maxlen=TRACKING_HISTORY_SIZE),
            "frames_detected": 1,
            "frames_missing": 0
        })
        self.next_id += 1

    def get_stable_balls(self):
        stable = []
        for ball in self.tracked_balls:
            avg_conf = np.mean(list(ball["confidences"]))
            if ball["frames_detected"] >= MIN_DETECTION_FRAMES and avg_conf >= MIN_CONFIDENCE:
                recent = list(ball["history"])[-3:]
                avg_u = int(np.mean([p[0] for p in recent]))
                avg_v = int(np.mean([p[1] for p in recent]))
                avg_z = np.mean([p[2] for p in recent])
                stable.append({
                    "color": ball["color"],
                    "coordinates": (avg_u, avg_v, avg_z),
                    "confidence": avg_conf
                })
        return stable


def load_templates(template_dir="templates"):
    templates = {}
    if not os.path.exists(template_dir):
        print(f"警告: 模板目录 '{template_dir}' 不存在")
        return templates

    for color_name in os.listdir(template_dir):
        color_path = os.path.join(template_dir, color_name)
        if os.path.isdir(color_path):
            templates[color_name] = []
            for template_file in os.listdir(color_path):
                if template_file.endswith(('.png', '.jpg', '.jpeg')):
                    template_path = os.path.join(color_path, template_file)
                    template = cv2.imread(template_path)
                    if template is not None:
                        templates[color_name].append(template)
            if templates[color_name]:
                print(f"加载 {len(templates[color_name])} 个 '{color_name}' 模板")

    return templates


def match_template_multiscale(image, template, scales=[0.8, 1.0, 1.2]):
    best_match = None
    best_val = -1

    for scale in scales:
        resized = cv2.resize(template, None, fx=scale, fy=scale)
        if resized.shape[0] > image.shape[0] or resized.shape[1] > image.shape[1]:
            continue

        result = cv2.matchTemplate(image, resized, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)

        if max_val > best_val:
            best_val = max_val
            h, w = resized.shape[:2]
            best_match = {
                "confidence": max_val,
                "location": max_loc,
                "size": (w, h),
                "scale": scale
            }

    return best_match


def detect_balls_template(depth_frame, frame, templates):
    detections = []
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    for color_name, color_templates in templates.items():
        for template in color_templates:
            template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
            match = match_template_multiscale(gray, template_gray)

            if match and match["confidence"] >= MIN_CONFIDENCE:
                x, y = match["location"]
                w, h = match["size"]
                u = x + w // 2
                v = y + h // 2
                z = depth_frame.get_distance(u, v)

                if 0.1 < z < 10:
                    detections.append({
                        "color": color_name,
                        "u": u,
                        "v": v,
                        "z": z,
                        "confidence": match["confidence"],
                        "bbox": (x, y, w, h)
                    })

    detections = non_max_suppression(detections)
    return detections


def non_max_suppression(detections, overlap_thresh=0.3):
    if not detections:
        return []

    boxes = np.array([[d["bbox"][0], d["bbox"][1],
                       d["bbox"][0] + d["bbox"][2],
                       d["bbox"][1] + d["bbox"][3]] for d in detections])
    scores = np.array([d["confidence"] for d in detections])

    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        overlap = (w * h) / areas[order[1:]]

        order = order[np.where(overlap <= overlap_thresh)[0] + 1]

    return [detections[i] for i in keep]


def init_realsense():
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
    config.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, FPS)
    pipeline.start(config)
    align = rs.align(rs.stream.color)
    return pipeline, align


def main():
    # 加载模板
    templates = load_templates("C:\\Users\\TangYuYuan\\Documents\\workFiles\\Project\\arm_get_ball\\PythonProject\\templates")
    if not templates:
        print("\n使用说明:")
        print("1. 创建 'templates' 文件夹")
        print("2. 在其中为每种颜色创建子文件夹 (如: templates/orange/, templates/blue/)")
        print("3. 在每个子文件夹中放入该颜色小球的模板图片")
        return

    # 初始化相机和机械臂
    pipeline, align = init_realsense()
    tracker = BallTracker()
    robot = RoboticArm(ROBOT_IP)
    robot.connect()

    color_map = {"yellow": (0, 255, 255), "orange": (0, 165, 255), "blue": (255, 0, 0)}

    print("系统已启动，按 'g' 键抓取检测到的球，按 ESC 退出")

    try:
        while True:
            frames = pipeline.wait_for_frames()
            aligned_frames = align.process(frames)

            color_frame = aligned_frames.get_color_frame()
            depth_frame = aligned_frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            color_image = np.asanyarray(color_frame.get_data())

            # 检测球体
            detections = detect_balls_template(depth_frame, color_image, templates)
            stable_balls = tracker.update(detections)

            # 可视化
            for ball in stable_balls:
                color = ball["color"]
                u, v, z = ball["coordinates"]
                conf = ball["confidence"]

                ball_color = color_map.get(color, (255, 255, 255))
                cv2.circle(color_image, (u, v), 6, (0, 255, 0), -1)
                cv2.circle(color_image, (u, v), 20, ball_color, 2)
                cv2.putText(color_image, f"{color}:{conf:.2f} ({u},{v},{z:.2f}m)",
                           (u - 80, v - 25), cv2.FONT_HERSHEY_SIMPLEX,
                           0.45, ball_color, 2)

            if stable_balls:
                cv2.putText(color_image, f"检测到 {len(stable_balls)} 个球 - 按 'g' 抓取",
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            cv2.imshow("Ball Detection & Arm Control", color_image)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            elif key == ord('g') and stable_balls:  # 按 'g' 键抓取
                print(f"\n开始抓取 {len(stable_balls)} 个球...")
                print("检测到的球坐标：", stable_balls)
                # 获取世界坐标
                world_positions = robot.get_ball(stable_balls)
                print("计算得到的世界坐标：",world_positions)
                # 依次移动到每个球的位置
                for i, pos in enumerate(world_positions):
                    print(f"移动到第 {i+1} 个球: {stable_balls[i]['color']}")
                    print(f"世界坐标: x={pos[0]:.3f}, y={pos[1]:.3f}, z={pos[2]:.3f}")

                    # 移动到目标点上方
                    result = robot.move_cart(pos[0], pos[1], pos[2] + 0.1)
                    # 移动机械臂目标点
                    result = robot.move_cart(pos[0], pos[1], pos[2])
                    
                    #抓取动作可以在这里添加
                    time.sleep(2)  # 假设抓取需要1秒钟

                    # 移动回上方
                    result = robot.move_cart(pos[0], pos[1], pos[2] + 0.1)

                    #移动回初始位置
                    x_init, y_init, z_init = 0.43, 0.014, 0.270  # 根据实际初始位置调整
                    result = robot.move_cart(x_init, y_init, z_init)

                    if result == 0:
                        print(f"成功移动到 {stable_balls[i]['color']} 球位置")
                    else:
                        print(f"移动失败，错误码: {result}")

                print("抓取完成\n")

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
