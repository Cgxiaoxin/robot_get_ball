import cv2
import pickle
import numpy as np
import pyrealsense2 as rs
from sklearn.svm import SVC
from collections import defaultdict
import os

LABEL_KEYS = {
    ord('o'): "orange",
    ord('b'): "blue",
    ord('y'): "yellow"
}

MIN_SAMPLES_PER_COLOR = 20   # 少于这个，直接拒绝训练
MODEL_FILE = "color_svm.pkl"

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
pipeline.start(config)

# ================== 加载已有数据（如果存在）==================
X, y = [], []
count = defaultdict(int)

if os.path.exists(MODEL_FILE):
    print(f"发现已有模型文件: {MODEL_FILE}")
    try:
        with open(MODEL_FILE, "rb") as f:
            data = pickle.load(f)

        # 检查是否包含训练数据
        if isinstance(data, dict) and 'X' in data and 'y' in data:
            X = data['X']
            y = data['y']
            for label in y:
                count[label] += 1
            print(f"✓ 已加载 {len(X)} 个历史样本")
            print(f"  历史统计: {dict(count)}")
        else:
            print("⚠ 旧模型格式不包含训练数据，从零开始")
    except Exception as e:
        print(f"⚠ 加载模型失败: {e}，从零开始")

print("===================================")
print("颜色采集说明：")
print(" O 键 → 橙色球")
print(" B 键 → 蓝色球")
print(" Y 键 → 黄色球")
print(" ESC → 结束并训练")
print("===================================")

try:
    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            continue

        img = np.asanyarray(color_frame.get_data())
        h, w, _ = img.shape

        roi = img[h//2-20:h//2+20, w//2-20:w//2+20]
        if roi.size == 0:
            continue

        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        feat = np.mean(lab.reshape(-1, 3), axis=0)

        if not np.isfinite(feat).all():
            continue

        cv2.rectangle(
            img,
            (w//2-20, h//2-20),
            (w//2+20, h//2+20),
            (0, 255, 0),
            2
        )

        status = " | ".join(
            [f"{k}:{count[k]}" for k in ["orange", "blue", "yellow"]]
        )
        cv2.putText(
            img,
            status,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.imshow("Collect Color Samples", img)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        elif key in LABEL_KEYS:
            label = LABEL_KEYS[key]
            X.append(feat)
            y.append(label)
            count[label] += 1
            print(f"采样 {label}: {count[label]}")

finally:
    pipeline.stop()
    cv2.destroyAllWindows()

print("\n采样统计：", dict(count))

# ================== 强校验 ==================
for color in ["orange", "blue", "yellow"]:
    if count[color] < MIN_SAMPLES_PER_COLOR:
        raise RuntimeError(
            f"❌ {color} 样本不足（{count[color]} < {MIN_SAMPLES_PER_COLOR}），拒绝训练"
        )

# ================== 训练并保存 ==================
clf = SVC(kernel="rbf", probability=True)
clf.fit(X, y)

# 保存模型和训练数据
with open(MODEL_FILE, "wb") as f:
    pickle.dump({
        'model': clf,
        'X': X,
        'y': y
    }, f)

print("\n✅ 颜色模型训练完成")
print(f"✅ 模型已保存为：{MODEL_FILE}")
print(f"📊 总样本数：{len(X)}")
print(f"📊 各颜色样本数：{dict(count)}")
print("📂 保存路径：当前脚本所在目录")
