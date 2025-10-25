"""
網球姿態分析 - 穩定版
"""
import cv2
import mediapipe as mp
from ultralytics import YOLO
from pathlib import Path
import time

print("=" * 60)
print("🎾 Tennis Pose Analyzer")
print("=" * 60)

# 1. 檢查影片
video_path = Path('data/raw/tennis_matc.mp4')
if not video_path.exists():
    print(f"❌ 找不到影片: {video_path}")
    exit()

print(f"\n📹 影片: {video_path.name}\n")

# 2. 初始化
print("⚙️  初始化 YOLO...")
yolo = YOLO('yolov8n.pt')
print("✅ YOLO 完成")

print("⚙️  初始化 MediaPipe...")
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,  # 降低複雜度加速
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
print("✅ MediaPipe 完成\n")

# 3. 打開影片
cap = cv2.VideoCapture(str(video_path))
if not cap.isOpened():
    print("❌ 無法開啟影片")
    exit()

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"影片資訊: {frame_width}x{frame_height} @ {fps}fps, 共 {total_frames} 幀\n")

# 4. 輸出
output_path = Path('data/output')
output_path.mkdir(exist_ok=True)
output_video = output_path / f'analyzed_{video_path.name}'

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(str(output_video), fourcc, fps, (frame_width, frame_height))

# 5. 處理
frame_count = 0
person_detected = 0
pose_detected = 0

print("🎬 開始處理...")
print("提示: 處理大約需要 3-5 分鐘\n")

start_time = time.time()
last_print_time = start_time

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_count += 1
    
    # 每 30 幀顯示一次進度
    current_time = time.time()
    if frame_count % 30 == 0 or current_time - last_print_time > 2:
        elapsed = current_time - start_time
        progress = frame_count / total_frames * 100
        fps_actual = frame_count / elapsed if elapsed > 0 else 0
        eta = (total_frames - frame_count) / fps_actual if fps_actual > 0 else 0
        
        print(f"進度: {frame_count}/{total_frames} ({progress:.1f}%) | "
              f"速度: {fps_actual:.1f} fps | "
              f"剩餘: {eta:.0f}秒 | "
              f"偵測率: {pose_detected/frame_count*100:.0f}%")
        
        last_print_time = current_time
    
    # YOLO 偵測
    results = yolo(frame, verbose=False)
    
    person_box = None
    max_area = 0
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            if int(box.cls[0]) == 0 and float(box.conf[0]) > 0.5:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                area = (x2-x1) * (y2-y1)
                if area > max_area:
                    max_area = area
                    person_box = (x1, y1, x2, y2)
    
    if person_box:
        person_detected += 1
        x1, y1, x2, y2 = person_box
        
        # 擴大邊界 15%
        w, h = x2 - x1, y2 - y1
        x1 = max(0, int(x1 - w * 0.15))
        y1 = max(0, int(y1 - h * 0.15))
        x2 = min(frame_width, int(x2 + w * 0.15))
        y2 = min(frame_height, int(y2 + h * 0.15))
        
        # 裁切
        roi = frame[y1:y2, x1:x2]
        
        if roi.size > 0:
            # MediaPipe
            image_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            pose_results = pose.process(image_rgb)
            
            if pose_results.pose_landmarks:
                pose_detected += 1
                
                # 繪製
                for landmark in pose_results.pose_landmarks.landmark:
                    px = int(landmark.x * (x2 - x1) + x1)
                    py = int(landmark.y * (y2 - y1) + y1)
                    cv2.circle(frame, (px, py), 3, (0, 255, 0), -1)
                
                cv2.putText(frame, 'DETECTED', (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
    
    out.write(frame)

cap.release()
out.release()
pose.close()

# 結果
elapsed_total = time.time() - start_time
print("\n" + "=" * 60)
print("📊 處理完成")
print("=" * 60)
print(f"總幀數: {frame_count}")
print(f"處理時間: {elapsed_total:.1f} 秒")
print(f"平均速度: {frame_count/elapsed_total:.1f} fps")
print(f"人物偵測: {person_detected} ({person_detected/frame_count*100:.1f}%)")
print(f"姿態偵測: {pose_detected} ({pose_detected/frame_count*100:.1f}%)")
print(f"\n✅ 輸出: {output_video}")
print("=" * 60)