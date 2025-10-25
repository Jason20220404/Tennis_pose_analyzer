# Cell 1: 安裝所需套件
!pip install ultralytics mediapipe opencv-python -q
print("✓ 套件安裝完成")

# Cell 2: 主程式 - YOLO人物偵測 + MediaPipe姿態追蹤
import cv2
import mediapipe as mp
from ultralytics import YOLO
from google.colab import files
from IPython.display import HTML, display
from base64 import b64encode
import numpy as np

print("=== 網球動作追蹤系統 (YOLO + MediaPipe) ===\n")

# ===================================================================
# 步驟 1: 上傳影片
# ===================================================================
print("📤 請上傳你的網球影片...")
uploaded = files.upload()
input_video_path = list(uploaded.keys())[0]
print(f"✓ 影片已上傳: {input_video_path}\n")

# ===================================================================
# 步驟 2: 初始化 YOLO 和 MediaPipe
# ===================================================================
print("⚙️  初始化 YOLO 人物偵測模型...")
yolo_model = YOLO('yolov8n.pt')  # 輕量級模型，速度快
print("✓ YOLO 模型載入完成")

print("⚙️  初始化 MediaPipe Pose...")
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
print("✓ MediaPipe 初始化完成\n")

# ===================================================================
# 步驟 3: 處理影片
# ===================================================================
output_video_path = 'tennis_yolo_pose_output.mp4'
print(f"🎬 開始處理影片...\n")

cap = cv2.VideoCapture(input_video_path)

if not cap.isOpened():
    print(f"❌ 錯誤: 無法開啟影片")
else:
    # 取得影片參數
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"影片資訊: {frame_width}x{frame_height} @ {fps}fps")
    print(f"總幀數: {total_frames} ({total_frames/fps:.1f} 秒)\n")
    
    # 設定輸出
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))
    
    frame_count = 0
    person_detected_count = 0
    pose_detected_count = 0
    
    # 用於追蹤最可能的球員
    last_person_box = None
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # 顯示進度
        if frame_count % 30 == 0:
            print(f"處理中: {frame_count}/{total_frames} ({frame_count*100//total_frames}%) | "
                  f"人物偵測: {person_detected_count} | 姿態偵測: {pose_detected_count}")
        
        # ===================================================================
        # 步驟 3.1: 使用 YOLO 偵測人物
        # ===================================================================
        results = yolo_model(frame, verbose=False)
        
        person_boxes = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # class 0 是 person
                if int(box.cls[0]) == 0 and float(box.conf[0]) > 0.5:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    person_boxes.append({
                        'box': (x1, y1, x2, y2),
                        'conf': float(box.conf[0]),
                        'area': (x2-x1) * (y2-y1)
                    })
        
        # 如果偵測到多個人，選擇最大的（最可能是球員）
        if person_boxes:
            person_detected_count += 1
            
            # 優先選擇面積最大的人物
            person_boxes.sort(key=lambda x: x['area'], reverse=True)
            selected_person = person_boxes[0]
            x1, y1, x2, y2 = selected_person['box']
            
            # 保存位置用於下一幀追蹤
            last_person_box = (x1, y1, x2, y2)
            
            # 擴大邊界框 20% 以確保完整捕捉
            margin = 0.2
            w, h = x2 - x1, y2 - y1
            x1 = max(0, int(x1 - w * margin))
            y1 = max(0, int(y1 - h * margin))
            x2 = min(frame_width, int(x2 + w * margin))
            y2 = min(frame_height, int(y2 + h * margin))
            
            # ===================================================================
            # 步驟 3.2: 裁切人物區域並放大
            # ===================================================================
            person_roi = frame[y1:y2, x1:x2]
            
            if person_roi.size > 0:
                # 將人物區域放大到適合 MediaPipe 的尺寸
                target_height = 480  # MediaPipe 建議的最小高度
                scale = target_height / person_roi.shape[0] if person_roi.shape[0] > 0 else 1
                
                if scale > 1:  # 只在需要放大時才放大
                    new_width = int(person_roi.shape[1] * scale)
                    new_height = int(person_roi.shape[0] * scale)
                    person_roi_resized = cv2.resize(person_roi, (new_width, new_height))
                else:
                    person_roi_resized = person_roi
                
                # ===================================================================
                # 步驟 3.3: 對放大的人物使用 MediaPipe
                # ===================================================================
                image_rgb = cv2.cvtColor(person_roi_resized, cv2.COLOR_BGR2RGB)
                image_rgb.flags.writeable = False
                pose_results = pose.process(image_rgb)
                image_rgb.flags.writeable = True
                
                # ===================================================================
                # 步驟 3.4: 將結果映射回原始畫面
                # ===================================================================
                if pose_results.pose_landmarks:
                    pose_detected_count += 1
                    
                    # 計算縮放比例
                    scale_x = (x2 - x1) / person_roi_resized.shape[1]
                    scale_y = (y2 - y1) / person_roi_resized.shape[0]
                    
                    # 繪製姿態關鍵點到原始畫面
                    for landmark in pose_results.pose_landmarks.landmark:
                        # 將座標從裁切區域轉換回原始畫面
                        px = int(landmark.x * person_roi_resized.shape[1] * scale_x + x1)
                        py = int(landmark.y * person_roi_resized.shape[0] * scale_y + y1)
                        
                        # 繪製關鍵點
                        cv2.circle(frame, (px, py), 4, (0, 255, 0), -1)
                    
                    # 繪製骨架連接
                    for connection in mp_pose.POSE_CONNECTIONS:
                        start_idx = connection[0]
                        end_idx = connection[1]
                        
                        start_landmark = pose_results.pose_landmarks.landmark[start_idx]
                        end_landmark = pose_results.pose_landmarks.landmark[end_idx]
                        
                        start_x = int(start_landmark.x * person_roi_resized.shape[1] * scale_x + x1)
                        start_y = int(start_landmark.y * person_roi_resized.shape[0] * scale_y + y1)
                        end_x = int(end_landmark.x * person_roi_resized.shape[1] * scale_x + x1)
                        end_y = int(end_landmark.y * person_roi_resized.shape[0] * scale_y + y1)
                        
                        cv2.line(frame, (start_x, start_y), (end_x, end_y), (255, 0, 0), 2)
                    
                    # 顯示狀態
                    cv2.putText(frame, 'POSE DETECTED', (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                else:
                    cv2.putText(frame, 'Person Found - No Pose', (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                
                # 繪製人物偵測框
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
                cv2.putText(frame, f'Person {selected_person["conf"]:.2f}', 
                           (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        else:
            cv2.putText(frame, 'NO PERSON DETECTED', (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        # 顯示統計資訊
        cv2.putText(frame, f'Frame: {frame_count}/{total_frames}', 
                   (10, frame_height - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f'Person Detection: {person_detected_count/frame_count*100:.1f}%', 
                   (10, frame_height - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f'Pose Detection: {pose_detected_count/frame_count*100:.1f}%', 
                   (10, frame_height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        out.write(frame)
    
    cap.release()
    out.release()
    pose.close()
    
    print(f"\n{'='*60}")
    print("✓ 處理完成！")
    print(f"{'='*60}")
    print(f"總幀數: {frame_count}")
    print(f"人物偵測成功: {person_detected_count} 幀 ({person_detected_count/frame_count*100:.1f}%)")
    print(f"姿態偵測成功: {pose_detected_count} 幀 ({pose_detected_count/frame_count*100:.1f}%)")
    print(f"{'='*60}\n")

# ===================================================================
# 步驟 4: 壓縮影片
# ===================================================================
print("🎞️  壓縮影片以便播放...")
compressed_path = 'final_yolo_mediapipe.mp4'
!ffmpeg -i {output_video_path} -vcodec libx264 -crf 23 {compressed_path} -y -loglevel error
print("✓ 壓縮完成\n")

# ===================================================================
# 步驟 5: 顯示結果
# ===================================================================
print("📺 顯示結果影片:")

with open(compressed_path, 'rb') as f:
    video_data = f.read()
    video_base64 = b64encode(video_data).decode()

display(HTML(f"""
<video width="900" controls>
    <source src="data:video/mp4;base64,{video_base64}" type="video/mp4">
</video>
"""))

# ===================================================================
# 步驟 6: 下載結果
# ===================================================================
print("\n💾 下載處理後的影片:")
files.download(compressed_path)

print("\n✅ 全部完成！")
