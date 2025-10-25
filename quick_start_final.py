"""
網球姿態分析 - 完整版（YOLO + MediaPipe）
"""
import cv2
import mediapipe as mp
from ultralytics import YOLO
from pathlib import Path
from tqdm import tqdm
import numpy as np

print("=" * 60)
print("🎾 Tennis Pose Analyzer - YOLO + MediaPipe")
print("=" * 60)

# 1. 檢查影片
raw_data_path = Path('data/raw')
video_files = list(raw_data_path.glob('*.mp4')) + list(raw_data_path.glob('*.avi'))

if not video_files:
    print("\n❌ 在 data/raw/ 中沒有找到影片")
    exit()

print(f"\n找到 {len(video_files)} 個影片:")
for i, video in enumerate(video_files, 1):
    print(f"  {i}. {video.name}")

selected_video = video_files[0]
print(f"\n📹 處理影片: {selected_video.name}\n")

# 2. 初始化 YOLO
print("⚙️  初始化 YOLO...")
yolo = YOLO('yolov8n.pt')  # 不使用 verbose 參數
print("✅ YOLO 完成")

# 3. 初始化 MediaPipe
print("⚙️  初始化 MediaPipe...")
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
print("✅ MediaPipe 完成\n")

# 4. 打開影片
cap = cv2.VideoCapture(str(selected_video))
if not cap.isOpened():
    print(f"❌ 無法開啟影片")
    exit()

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"影片: {frame_width}x{frame_height} @ {fps}fps")
print(f"總幀數: {total_frames} ({total_frames/fps:.1f} 秒)\n")

# 5. 輸出設定
output_path = Path('data/output')
output_path.mkdir(exist_ok=True)
output_video = output_path / f'analyzed_{selected_video.name}'

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(str(output_video), fourcc, fps, (frame_width, frame_height))

# 6. 處理影片
landmarks_data = []
frame_count = 0
person_detected = 0
pose_detected = 0

print("🎬 開始處理...")
pbar = tqdm(total=total_frames, desc="處理中")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_count += 1
    
    frame_data = {
        'frame_number': frame_count,
        'person_detected': False,
        'pose_detected': False,
        'landmarks': None,
        'person_box': None
    }
    
    # YOLO 偵測人物
    results = yolo(frame, verbose=False)
    
    person_boxes = []
    for result in results:
        boxes = result.boxes
        for box in boxes:
            if int(box.cls[0]) == 0 and float(box.conf[0]) > 0.5:  # class 0 = person
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                person_boxes.append({
                    'box': (x1, y1, x2, y2),
                    'area': (x2-x1) * (y2-y1),
                    'conf': float(box.conf[0])
                })
    
    if person_boxes:
        person_detected += 1
        frame_data['person_detected'] = True
        
        # 選最大的人物
        person_boxes.sort(key=lambda x: x['area'], reverse=True)
        person = person_boxes[0]
        x1, y1, x2, y2 = person['box']
        frame_data['person_box'] = person['box']
        
        # 擴大邊界框 20%
        w, h = x2 - x1, y2 - y1
        x1 = max(0, int(x1 - w * 0.2))
        y1 = max(0, int(y1 - h * 0.2))
        x2 = min(frame_width, int(x2 + w * 0.2))
        y2 = min(frame_height, int(y2 + h * 0.2))
        
        # 裁切 ROI
        person_roi = frame[y1:y2, x1:x2]
        
        if person_roi.size > 0:
            # MediaPipe 姿態偵測
            image_rgb = cv2.cvtColor(person_roi, cv2.COLOR_BGR2RGB)
            image_rgb.flags.writeable = False
            pose_results = pose.process(image_rgb)
            image_rgb.flags.writeable = True
            
            if pose_results.pose_landmarks:
                pose_detected += 1
                frame_data['pose_detected'] = True
                frame_data['landmarks'] = pose_results.pose_landmarks
                
                # 將座標映射回原畫面並繪製
                for landmark in pose_results.pose_landmarks.landmark:
                    px = int(landmark.x * (x2 - x1) + x1)
                    py = int(landmark.y * (y2 - y1) + y1)
                    cv2.circle(frame, (px, py), 3, (0, 255, 0), -1)
                
                # 繪製連接
                for connection in mp_pose.POSE_CONNECTIONS:
                    start_idx, end_idx = connection
                    start_lm = pose_results.pose_landmarks.landmark[start_idx]
                    end_lm = pose_results.pose_landmarks.landmark[end_idx]
                    
                    start_x = int(start_lm.x * (x2 - x1) + x1)
                    start_y = int(start_lm.y * (y2 - y1) + y1)
                    end_x = int(end_lm.x * (x2 - x1) + x1)
                    end_y = int(end_lm.y * (y2 - y1) + y1)
                    
                    cv2.line(frame, (start_x, start_y), (end_x, end_y), (255, 0, 0), 2)
                
                cv2.putText(frame, 'POSE DETECTED', (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            else:
                cv2.putText(frame, 'Person Found', (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        
        # 繪製人物框
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
    else:
        cv2.putText(frame, 'NO PERSON', (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
    # 統計
    cv2.putText(frame, f'Person: {person_detected/frame_count*100:.0f}% | Pose: {pose_detected/frame_count*100:.0f}%', 
               (10, frame_height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    landmarks_data.append(frame_data)
    out.write(frame)
    pbar.update(1)

pbar.close()
cap.release()
out.release()
pose.close()

# 7. 結果
print("\n" + "=" * 60)
print("📊 處理結果")
print("=" * 60)
print(f"總幀數: {frame_count}")
print(f"人物偵測: {person_detected} ({person_detected/frame_count*100:.1f}%)")
print(f"姿態偵測: {pose_detected} ({pose_detected/frame_count*100:.1f}%)")
print(f"輸出: {output_video}")
print("=" * 60)
print("\n✅ 完成！")