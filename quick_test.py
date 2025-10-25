"""
超簡化測試版 - 診斷用
"""
import cv2
from ultralytics import YOLO
import mediapipe as mp
from pathlib import Path

print("=" * 60)
print("🎾 超簡化測試")
print("=" * 60)

# 1. 載入 YOLO
print("\n1️⃣ 載入 YOLO...")
import os
model_path = os.path.join(os.getcwd(), 'yolov8n.pt')
print(f"   模型路徑: {model_path}")
print(f"   模型存在: {os.path.exists(model_path)}")

if os.path.exists(model_path):
    yolo = YOLO(model_path, verbose=True)
else:
    print("   ❌ 模型檔案不存在，請先下載")
    exit()
print("✅ YOLO 完成")

# 2. 載入 MediaPipe
print("\n2️⃣ 載入 MediaPipe...")
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
print("✅ MediaPipe 完成")

# 3. 打開影片
print("\n3️⃣ 打開影片...")
video_path = 'data/raw/tennis_highlights1.mp4'
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ 無法開啟影片")
    exit()

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"✅ 影片打開成功，共 {total_frames} 幀")

# 4. 只處理前 10 幀測試
print("\n4️⃣ 測試處理前 10 幀...")
for i in range(min(10, total_frames)):
    ret, frame = cap.read()
    if not ret:
        break
    print(f"   處理第 {i+1} 幀...", end=" ")
    
    # YOLO 偵測
    results = yolo(frame, verbose=False)
    
    # MediaPipe 偵測
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pose_results = pose.process(image_rgb)
    
    if pose_results.pose_landmarks:
        print("✅ 偵測到姿態")
    else:
        print("⚪ 未偵測到")

cap.release()
pose.close()

print("\n" + "=" * 60)
print("✅ 測試完成！")
print("=" * 60)