"""
Core Stability Analyzer - 中軸穩定性分析
"""
import numpy as np
from ..utils.logger import setup_logger

logger = setup_logger(__name__)


class CoreStabilityAnalyzer:
    """核心穩定性分析器"""
    
    # MediaPipe Pose 關鍵點索引
    NOSE = 0
    LEFT_EYE_INNER = 1
    LEFT_EYE = 2
    LEFT_EYE_OUTER = 3
    RIGHT_EYE_INNER = 4
    RIGHT_EYE = 5
    RIGHT_EYE_OUTER = 6
    LEFT_EAR = 7
    RIGHT_EAR = 8
    MOUTH_LEFT = 9
    MOUTH_RIGHT = 10
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_PINKY = 17
    RIGHT_PINKY = 18
    LEFT_INDEX = 19
    RIGHT_INDEX = 20
    LEFT_THUMB = 21
    RIGHT_THUMB = 22
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28
    LEFT_HEEL = 29
    RIGHT_HEEL = 30
    LEFT_FOOT_INDEX = 31
    RIGHT_FOOT_INDEX = 32
    
    def __init__(self, config=None):
        """初始化分析器"""
        self.config = config or {}
        self.analysis_config = self.config.get('analysis', {})
        
    def extract_landmarks_array(self, landmarks_data):
        """
        從 landmarks_data 提取座標陣列
        
        Args:
            landmarks_data: 每幀的偵測結果列表
            
        Returns:
            numpy array of shape (frames, 33, 3) - 33個關鍵點的 x, y, visibility
        """
        valid_frames = [f for f in landmarks_data if f['pose_detected'] and f['landmarks']]
        
        if not valid_frames:
            logger.warning("沒有偵測到任何姿態資料")
            return None
        
        landmarks_array = []
        
        for frame_data in valid_frames:
            landmarks = frame_data['landmarks'].landmark
            frame_landmarks = []
            
            for lm in landmarks:
                frame_landmarks.append([lm.x, lm.y, lm.visibility])
            
            landmarks_array.append(frame_landmarks)
        
        return np.array(landmarks_array)
    
    def calculate_angle(self, p1, p2, p3):
        """
        計算三個點形成的角度
        
        Args:
            p1, p2, p3: 點座標 [x, y]
            
        Returns:
            角度（度）
        """
        v1 = p1 - p2
        v2 = p3 - p2
        
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = np.arccos(cos_angle)
        
        return np.degrees(angle)
    
    def calculate_trunk_stability(self, landmarks_array):
        """
        計算軀幹穩定性
        
        Args:
            landmarks_array: 關鍵點陣列 (frames, 33, 3)
            
        Returns:
            dict: 穩定性指標
        """
        left_shoulder = landmarks_array[:, self.LEFT_SHOULDER, :2]
        right_shoulder = landmarks_array[:, self.RIGHT_SHOULDER, :2]
        left_hip = landmarks_array[:, self.LEFT_HIP, :2]
        right_hip = landmarks_array[:, self.RIGHT_HIP, :2]
        
        # 計算肩膀中點和臀部中點
        shoulder_center = (left_shoulder + right_shoulder) / 2
        hip_center = (left_hip + right_hip) / 2
        
        # 軀幹向量（肩膀到臀部）
        trunk_vector = shoulder_center - hip_center
        
        # 計算軀幹傾斜角度（相對於垂直線）
        vertical = np.array([0, 1])
        trunk_angles = []
        
        for vec in trunk_vector:
            angle = np.arccos(np.dot(vec / (np.linalg.norm(vec) + 1e-8), vertical))
            trunk_angles.append(np.degrees(angle))
        
        trunk_angles = np.array(trunk_angles)
        
        # 肩膀水平線穩定度（左右肩膀高度差）
        shoulder_height_diff = np.abs(left_shoulder[:, 1] - right_shoulder[:, 1])
        
        # 臀部水平穩定度
        hip_height_diff = np.abs(left_hip[:, 1] - right_hip[:, 1])
        
        # 軀幹中心移動距離（幀與幀之間）
        hip_center_movement = np.linalg.norm(np.diff(hip_center, axis=0), axis=1)
        
        return {
            'trunk_angle_mean': np.mean(trunk_angles),
            'trunk_angle_std': np.std(trunk_angles),
            'trunk_angle_max': np.max(trunk_angles),
            'shoulder_tilt_mean': np.mean(shoulder_height_diff),
            'shoulder_tilt_std': np.std(shoulder_height_diff),
            'hip_tilt_mean': np.mean(hip_height_diff),
            'hip_tilt_std': np.std(hip_height_diff),
            'hip_movement_mean': np.mean(hip_center_movement) if len(hip_center_movement) > 0 else 0,
            'hip_movement_std': np.std(hip_center_movement) if len(hip_center_movement) > 0 else 0,
        }
    
    def calculate_knee_angles(self, landmarks_array):
        """
        計算膝蓋角度
        
        Args:
            landmarks_array: 關鍵點陣列
            
        Returns:
            dict: 膝蓋角度統計
        """
        left_hip = landmarks_array[:, self.LEFT_HIP, :2]
        left_knee = landmarks_array[:, self.LEFT_KNEE, :2]
        left_ankle = landmarks_array[:, self.LEFT_ANKLE, :2]
        
        right_hip = landmarks_array[:, self.RIGHT_HIP, :2]
        right_knee = landmarks_array[:, self.RIGHT_KNEE, :2]
        right_ankle = landmarks_array[:, self.RIGHT_ANKLE, :2]
        
        left_knee_angles = []
        right_knee_angles = []
        
        for i in range(len(landmarks_array)):
            left_angle = self.calculate_angle(left_hip[i], left_knee[i], left_ankle[i])
            right_angle = self.calculate_angle(right_hip[i], right_knee[i], right_ankle[i])
            
            left_knee_angles.append(left_angle)
            right_knee_angles.append(right_angle)
        
        left_knee_angles = np.array(left_knee_angles)
        right_knee_angles = np.array(right_knee_angles)
        avg_knee_angles = (left_knee_angles + right_knee_angles) / 2
        
        return {
            'left_knee_mean': np.mean(left_knee_angles),
            'left_knee_std': np.std(left_knee_angles),
            'left_knee_min': np.min(left_knee_angles),
            'right_knee_mean': np.mean(right_knee_angles),
            'right_knee_std': np.std(right_knee_angles),
            'right_knee_min': np.min(right_knee_angles),
            'avg_knee_mean': np.mean(avg_knee_angles),
            'avg_knee_std': np.std(avg_knee_angles),
            'avg_knee_min': np.min(avg_knee_angles),
        }
    
    def calculate_stability_score(self, trunk_stats, knee_stats):
        """
        計算綜合穩定性分數 (0-100)
        
        分數越高表示姿態越穩定、越接近職業水準
        
        Args:
            trunk_stats: 軀幹穩定性統計
            knee_stats: 膝蓋角度統計
            
        Returns:
            float: 穩定性分數
        """
        score = 100.0
        
        # 軀幹傾斜扣分（理想 < 15度）
        trunk_angle_penalty = max(0, (trunk_stats['trunk_angle_mean'] - 15) * 2)
        score -= trunk_angle_penalty
        
        # 軀幹晃動扣分（標準差越小越好）
        trunk_stability_penalty = trunk_stats['trunk_angle_std'] * 3
        score -= trunk_stability_penalty
        
        # 肩膀傾斜扣分
        shoulder_tilt_penalty = trunk_stats['shoulder_tilt_std'] * 50
        score -= shoulder_tilt_penalty
        
        # 臀部移動扣分（移動太大表示重心不穩）
        hip_movement_penalty = trunk_stats['hip_movement_std'] * 100
        score -= hip_movement_penalty
        
        # 膝蓋角度變化扣分（變化太大表示動作不穩定）
        knee_stability_penalty = (knee_stats['avg_knee_std']) / 5
        score -= knee_stability_penalty
        
        # 確保分數在 0-100 之間
        score = np.clip(score, 0, 100)
        
        return score
    
    def analyze(self, landmarks_data):
        """
        執行完整分析
        
        Args:
            landmarks_data: 偵測器返回的關鍵點資料
            
        Returns:
            dict: 分析結果
        """
        logger.info("開始姿態分析...")
        
        # 提取座標陣列
        landmarks_array = self.extract_landmarks_array(landmarks_data)
        
        if landmarks_array is None or len(landmarks_array) == 0:
            logger.error("無法進行分析：沒有有效的姿態資料")
            return None
        
        logger.info(f"有效幀數: {len(landmarks_array)}")
        
        # 計算各項指標
        trunk_stats = self.calculate_trunk_stability(landmarks_array)
        knee_stats = self.calculate_knee_angles(landmarks_array)
        
        # 計算綜合分數
        stability_score = self.calculate_stability_score(trunk_stats, knee_stats)
        
        # 整合結果
        results = {
            'valid_frames': len(landmarks_array),
            'stability_score': stability_score,
            'trunk_stability': trunk_stats,
            'knee_analysis': knee_stats,
        }
        
        # 生成評估等級
        if stability_score >= 80:
            grade = "優秀（接近職業水準）"
        elif stability_score >= 60:
            grade = "良好"
        elif stability_score >= 40:
            grade = "中等"
        else:
            grade = "需要改進"
        
        results['grade'] = grade
        
        logger.info(f"穩定性分數: {stability_score:.2f} - {grade}")
        
        return results
