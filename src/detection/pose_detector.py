"""
Tennis Pose Detector - YOLO + MediaPipe 整合
"""
import cv2
import mediapipe as mp
import numpy as np
from ultralytics import YOLO
from tqdm import tqdm
from pathlib import Path

from ..utils.logger import setup_logger

logger = setup_logger(__name__)


class TennisPoseDetector:
    """網球姿態偵測器"""
    
    def __init__(self, config=None):
        """
        初始化偵測器
        
        Args:
            config: 配置字典
        """
        self.config = config or {}
        self.model_config = self.config.get('model', {})
        
        # 初始化 YOLO
        yolo_model_name = self.model_config.get('yolo_model', 'yolov8n.pt')
        logger.info(f"載入 YOLO 模型: {yolo_model_name}")
        self.yolo = YOLO(yolo_model_name)
        
        # 初始化 MediaPipe
        logger.info("初始化 MediaPipe Pose")
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=self.model_config.get('mediapipe_complexity', 2),
            min_detection_confidence=self.model_config.get('min_detection_confidence', 0.5),
            min_tracking_confidence=self.model_config.get('min_tracking_confidence', 0.5)
        )
        
        # 儲存偵測結果
        self.landmarks_data = []
        self.person_boxes_data = []
        
    def detect_person(self, frame):
        """
        使用 YOLO 偵測人物
        
        Args:
            frame: 影像幀
            
        Returns:
            人物邊界框 (x1, y1, x2, y2) 或 None
        """
        results = self.yolo(frame, verbose=False)
        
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
        
        if not person_boxes:
            return None
        
        # 選擇面積最大的人物
        person_boxes.sort(key=lambda x: x['area'], reverse=True)
        return person_boxes[0]
    
    def expand_box(self, box, frame_shape, margin=0.2):
        """
        擴大邊界框
        
        Args:
            box: (x1, y1, x2, y2)
            frame_shape: (height, width, channels)
            margin: 擴大比例
            
        Returns:
            擴大後的邊界框
        """
        x1, y1, x2, y2 = box
        h, w = frame_shape[:2]
        
        box_w = x2 - x1
        box_h = y2 - y1
        
        x1 = max(0, int(x1 - box_w * margin))
        y1 = max(0, int(y1 - box_h * margin))
        x2 = min(w, int(x2 + box_w * margin))
        y2 = min(h, int(y2 + box_h * margin))
        
        return (x1, y1, x2, y2)
    
    def detect_pose(self, roi, target_height=480):
        """
        對裁切區域進行姿態偵測
        
        Args:
            roi: 裁切的影像區域
            target_height: 目標高度（用於縮放）
            
        Returns:
            MediaPipe 偵測結果
        """
        if roi.size == 0:
            return None
        
        # 放大影像以提高偵測精度
        scale = target_height / roi.shape[0] if roi.shape[0] > 0 else 1
        
        if scale > 1:
            new_width = int(roi.shape[1] * scale)
            new_height = int(roi.shape[0] * scale)
            roi_resized = cv2.resize(roi, (new_width, new_height))
        else:
            roi_resized = roi
        
        # MediaPipe 處理
        image_rgb = cv2.cvtColor(roi_resized, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        results = self.pose.process(image_rgb)
        image_rgb.flags.writeable = True
        
        return results, roi_resized
    
    def draw_landmarks_on_frame(self, frame, landmarks, box, roi_shape):
        """
        在原始幀上繪製關鍵點
        
        Args:
            frame: 原始影像
            landmarks: MediaPipe 關鍵點
            box: 人物邊界框 (x1, y1, x2, y2)
            roi_shape: ROI 的形狀 (height, width)
        """
        x1, y1, x2, y2 = box
        
        # 計算縮放比例
        scale_x = (x2 - x1) / roi_shape[1]
        scale_y = (y2 - y1) / roi_shape[0]
        
        vis_config = self.config.get('visualization', {})
        landmark_color = tuple(vis_config.get('landmark_color', [0, 255, 0]))
        connection_color = tuple(vis_config.get('connection_color', [255, 0, 0]))
        
        # 繪製關鍵點
        for landmark in landmarks.landmark:
            px = int(landmark.x * roi_shape[1] * scale_x + x1)
            py = int(landmark.y * roi_shape[0] * scale_y + y1)
            cv2.circle(frame, (px, py), 4, landmark_color, -1)
        
        # 繪製連接線
        for connection in self.mp_pose.POSE_CONNECTIONS:
            start_idx, end_idx = connection
            
            start_lm = landmarks.landmark[start_idx]
            end_lm = landmarks.landmark[end_idx]
            
            start_x = int(start_lm.x * roi_shape[1] * scale_x + x1)
            start_y = int(start_lm.y * roi_shape[0] * scale_y + y1)
            end_x = int(end_lm.x * roi_shape[1] * scale_x + x1)
            end_y = int(end_lm.y * roi_shape[0] * scale_y + y1)
            
            cv2.line(frame, (start_x, start_y), (end_x, end_y), connection_color, 2)
    
    def process_video(self, input_path, output_path=None):
        """
        處理影片
        
        Args:
            input_path: 輸入影片路徑
            output_path: 輸出影片路徑（None 則不輸出）
            
        Returns:
            landmarks_data: 每幀的關鍵點資料列表
        """
        cap = cv2.VideoCapture(input_path)
        
        if not cap.isOpened():
            raise ValueError(f"無法開啟影片: {input_path}")
        
        # 影片資訊
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        logger.info(f"影片資訊: {frame_width}x{frame_height} @ {fps}fps, 共 {total_frames} 幀")
        
        # 輸出設定
        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(str(output_path), fourcc, fps, (frame_width, frame_height))
        
        # 統計資料
        self.landmarks_data = []
        self.person_boxes_data = []
        frame_count = 0
        person_detected_count = 0
        pose_detected_count = 0
        
        # 處理每一幀
        pbar = tqdm(total=total_frames, desc="處理影片")
        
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
            
            # 偵測人物
            person_result = self.detect_person(frame)
            
            if person_result:
                person_detected_count += 1
                frame_data['person_detected'] = True
                
                box = person_result['box']
                frame_data['person_box'] = box
                
                # 擴大邊界框
                expanded_box = self.expand_box(box, frame.shape)
                x1, y1, x2, y2 = expanded_box
                
                # 裁切 ROI
                person_roi = frame[y1:y2, x1:x2]
                
                # 姿態偵測
                pose_result = self.detect_pose(person_roi)
                
                if pose_result:
                    results, roi_resized = pose_result
                    
                    if results.pose_landmarks:
                        pose_detected_count += 1
                        frame_data['pose_detected'] = True
                        frame_data['landmarks'] = results.pose_landmarks
                        
                        # 繪製到原始幀
                        self.draw_landmarks_on_frame(
                            frame, 
                            results.pose_landmarks, 
                            expanded_box, 
                            roi_resized.shape
                        )
                        
                        # 狀態文字
                        cv2.putText(frame, 'POSE DETECTED', (10, 30), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    else:
                        cv2.putText(frame, 'Person Found - No Pose', (10, 30), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                
                # 繪製人物框
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
                cv2.putText(frame, f'Person {person_result["conf"]:.2f}', 
                           (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
            else:
                cv2.putText(frame, 'NO PERSON DETECTED', (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # 統計資訊
            cv2.putText(frame, f'Frame: {frame_count}/{total_frames}', 
                       (10, frame_height - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f'Person: {person_detected_count/frame_count*100:.1f}%', 
                       (10, frame_height - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f'Pose: {pose_detected_count/frame_count*100:.1f}%', 
                       (10, frame_height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # 儲存資料
            self.landmarks_data.append(frame_data)
            
            # 寫入輸出
            if out:
                out.write(frame)
            
            pbar.update(1)
        
        pbar.close()
        cap.release()
        if out:
            out.release()
        
        # 統計摘要
        logger.info("=" * 60)
        logger.info("處理完成")
        logger.info("=" * 60)
        logger.info(f"總幀數: {frame_count}")
        logger.info(f"人物偵測: {person_detected_count} ({person_detected_count/frame_count*100:.1f}%)")
        logger.info(f"姿態偵測: {pose_detected_count} ({pose_detected_count/frame_count*100:.1f}%)")
        logger.info("=" * 60)
        
        return self.landmarks_data
    
    def __del__(self):
        """清理資源"""
        if hasattr(self, 'pose'):
            self.pose.close()