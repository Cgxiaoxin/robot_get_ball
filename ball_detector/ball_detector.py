import cv2
import pickle
import numpy as np
import pyrealsense2 as rs
import time

# ================== 参数 ==================
BALL_DIAMETER_MIN = 0.05  # 最小球直径（米）
BALL_DIAMETER_MAX = 0.08  # 最大球直径（米）
MAX_BALLS = 6

DEPTH_MIN = 0.2  # 最小深度（米）
DEPTH_MAX = 1.5  # 最大深度（米）

# 2D 圆形检测参数
MIN_CIRCLE_RADIUS = 10  # 像素
MAX_CIRCLE_RADIUS = 100  # 像素
MIN_CIRCULARITY = 0.7  # 圆形度阈值

# ROI 区域参数 (x, y, width, height) - 像素坐标
ROI_X = 180
ROI_Y = 120
ROI_WIDTH = 220
ROI_HEIGHT = 190

# ================== 加载颜色分类模型 ==================
with open("C:\\Users\\TangYuYuan\\Documents\\workFiles\\Project\\arm_get_ball\\PythonProject\\ball_detector\\color_svm.pkl", "rb") as f:
    data = pickle.load(f)
    # 兼容新旧格式
    if isinstance(data, dict) and 'model' in data:
        color_clf = data['model']
    else:
        color_clf = data

print("DEBUG: SVM classes =", color_clf.classes_)

# ================== RealSense 初始化 ==================
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
pipeline.start(config)

align = rs.align(rs.stream.color)

profile = pipeline.get_active_profile()
intr = profile.get_stream(rs.stream.color)\
              .as_video_stream_profile()\
              .get_intrinsics()


# ================== 颜色分割 ==================
def get_color_mask(hsv_img):
    """获取彩色球体的掩码（排除黑白灰）"""
    s_channel = hsv_img[:, :, 1]
    v_channel = hsv_img[:, :, 2]

    # 饱和度和亮度阈值
    color_mask = (s_channel > 50) & (v_channel > 50) & (v_channel < 250)
    return color_mask.astype(np.uint8) * 255


# ================== 圆形检测 ==================
def detect_circles_in_mask(mask):
    """在掩码区域内检测圆形"""
    inv = cv2.bitwise_not(mask) # 取反
    contours, _ = cv2.findContours(
        inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)


    circles = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 100:
            continue

        # 计算圆形度
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            continue
        circularity = 4 * np.pi * area / (perimeter * perimeter)

        if circularity < MIN_CIRCULARITY:
            continue

        # 拟合最小外接圆
        (x, y), radius = cv2.minEnclosingCircle(contour)

        if MIN_CIRCLE_RADIUS < radius < MAX_CIRCLE_RADIUS:
            circles.append({
                'center': (int(x), int(y)),
                'radius': int(radius),
                'circularity': circularity,
                'contour': contour
            })

    return circles

def detect_circles_in_mask_new(mask):
    inv = cv2.bitwise_not(mask)

    # 1. 轻量形态学，去毛刺
    kernel = np.ones((3, 3), np.uint8)
    inv = cv2.morphologyEx(inv, cv2.MORPH_OPEN, kernel)

    # 2. 找轮廓（带层级）
    contours, hierarchy = cv2.findContours(
        inv, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )

    if hierarchy is None:
        return []

    circles = []

    for i, contour in enumerate(contours):
        # 只处理“孔洞”（有父轮廓）
        if hierarchy[0][i][3] == -1:
            continue

        area = cv2.contourArea(contour)
        if area < 100:
            continue

        perimeter = cv2.arcLength(contour, True)
        if perimeter < 1:
            continue

        circularity = 4 * np.pi * area / (perimeter ** 2)
        if circularity < MIN_CIRCULARITY:
            continue

        # 3. 最小外接圆
        (x, y), radius = cv2.minEnclosingCircle(contour)
        if not (MIN_CIRCLE_RADIUS < radius < MAX_CIRCLE_RADIUS):
            continue

        # 4. 填充率（核心）
        circle_area = np.pi * radius * radius
        fill_ratio = area / circle_area
        if not (0.8 < fill_ratio < 1.1):
            continue

        # 5. 综合评分（用于排序）
        score = circularity * fill_ratio

        circles.append({
            'center': (int(x), int(y)),
            'radius': int(radius),
            'circularity': circularity,
            'fill_ratio': fill_ratio,
            'score': score,
            'contour': contour
        })

    # 6. 按评分排序（最圆的在前）
    circles.sort(key=lambda c: c['score'], reverse=True)

    return circles

# ================== 主检测函数 ==================
def detect_balls():
    while True:
        frames = pipeline.wait_for_frames()
        frames = align.process(frames)

        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()
        if not depth_frame or not color_frame:
            return []

        color_img = np.asanyarray(color_frame.get_data())

        # 颜色分割
        hsv = cv2.cvtColor(color_img, cv2.COLOR_BGR2HSV)
        # cv2.imshow("hsv", hsv)
        color_mask = get_color_mask(hsv)

        # 形态学操作
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel)
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, kernel)
        # cv2.imshow("color_mask", color_mask)

        # 应用 ROI 限制
        roi_mask = np.zeros_like(color_mask)
        roi_mask[ROI_Y:ROI_Y+ROI_HEIGHT, ROI_X:ROI_X+ROI_WIDTH] = 255
        color_mask = cv2.bitwise_and(color_mask, roi_mask)
        # cv2.imshow("roi_color_mask", color_mask)

        # 检测圆形
        circles = detect_circles_in_mask_new(color_mask)
        print(f"DEBUG: Found {len(circles)} circular regions")

        results = []

        for circle in circles[:MAX_BALLS]:
            u, v = circle['center']
            pixel_radius = circle['radius']

            # 获取圆心的深度
            depth = depth_frame.get_distance(u, v)

            if not (DEPTH_MIN < depth < DEPTH_MAX):
                print(f"DEBUG: Circle at ({u},{v}) depth {depth:.3f}m out of range")
                continue

            # 反投影到 3D 空间
            point_3d = rs.rs2_deproject_pixel_to_point(intr, [u, v], depth)
            cx, cy, cz = point_3d

            # 根据像素半径和深度估算实际半径
            # 使用相机内参计算
            focal_length = intr.fx
            radius_3d = (pixel_radius * depth) / focal_length

            # 检查半径是否合理
            if not (BALL_DIAMETER_MIN/2 < radius_3d < BALL_DIAMETER_MAX/2):
                print(f"DEBUG: Circle radius {radius_3d:.4f}m out of range")
                continue

            # 颜色识别
            roi = color_img[max(0, v-20):min(480, v+20), max(0, u-20):min(640, u+20)]
            if roi.size == 0:
                continue

            lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
            feat = np.mean(lab.reshape(-1, 3), axis=0)

            pred = color_clf.predict([feat])[0]
            proba = color_clf.predict_proba([feat])[0]
            confidence = float(np.max(proba))

            results.append({
                "color": pred,
                "center_3d": [round(cx, 4), round(cy, 4), round(cz, 4)],
                "radius": round(radius_3d, 4),
                "confidence": round(confidence, 3),
                "circularity": round(circle['circularity'], 3)
            })

            # 可视化
            cv2.circle(color_img, (u, v), pixel_radius, (0, 255, 0), 2)
            # cv2.circle(color_img, (u, v), 3, (0, 0, 255), -1)
            cv2.putText(color_img, f"{pred} {confidence:.2f}", (u + 10, v),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # 绘制 ROI 区域
        cv2.rectangle(color_img, (ROI_X, ROI_Y),
                     (ROI_X + ROI_WIDTH, ROI_Y + ROI_HEIGHT),
                     (255, 0, 0), 2)
        cv2.putText(color_img, "ROI", (ROI_X + 5, ROI_Y + 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)


        cv2.imshow("Ball Detection", color_img)
        key = cv2.waitKey(1)
        if key == ord('q'):
            cv2.destroyAllWindows()
            break

    return results, color_img


if __name__ == "__main__":
# ================== 主循环 ==================
    try:
        while True:
            balls, _ = detect_balls()
            if balls:
                print("Detected balls:")
                for ball in balls:
                    print(f"  {ball['color']}: pos={ball['center_3d']}, r={ball['radius']}m, conf={ball['confidence']}")
            else:
                print("No balls detected")
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
