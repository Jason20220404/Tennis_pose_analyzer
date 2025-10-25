"""
測試 2 - 跳過 YOLO，只測試 MediaPipe
"""
import cv2
import mediapipe as mp

print("=" * 60)
print("🧪 測試 MediaPipe (跳過 YOLO)")
print("=" * 60)

# 1. 載入 MediaPipe
print("\n1️⃣ 載入 MediaPipe...")
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
print("✅ MediaPipe 完成")

# 2. 打開影片
print("\n2️⃣ 打開影片...")
video_path = 'data/raw/tennis_highlights1.mp4'
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ 無法開啟影片")
    exit()

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"✅ 影片打開，共 {total_frames} 幀")

# 3. 處理前 5 幀
print("\n3️⃣ 處理前 5 幀...")
for i in range(5):
    ret, frame = cap.read()
    if not ret:
        break
    
    print(f"   幀 {i+1}...", end=" ")
    
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)
    
    if results.pose_landmarks:
        print("✅ 偵測到")
    else:
        print("⚪ 未偵測到")

cap.release()
pose.close()

print("\n✅ 完成！")