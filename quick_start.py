"""
快速啟動腳本 - 用於測試系統
放在專案根目錄，直接運行：python quick_start.py
"""
import cv2
import yaml
from pathlib import Path

# 簡單的配置
CONFIG = {
    'model': {
        'yolo_model': 'yolov8n.pt',
        'mediapipe_complexity': 2,
        'min_detection_confidence': 0.5,
        'min_tracking_confidence': 0.5
    },
    'visualization': {
        'landmark_color': [0, 255, 0],
        'connection_color': [255, 0, 0]
    }
}


def main():
    """主函數"""
    print("=" * 60)
    print("🎾 Tennis Pose Analyzer - Quick Start")
    print("=" * 60)
    
    # 檢查是否有測試影片
    raw_data_path = Path('data/raw')
    video_files = list(raw_data_path.glob('*.mp4')) + list(raw_data_path.glob('*.avi'))
    
    if not video_files:
        print("\n❌ 錯誤: 在 data/raw/ 中沒有找到影片檔案")
        print("\n請將你的網球影片放到 data/raw/ 資料夾中")
        print("支援格式: .mp4, .avi")
        return
    
    print(f"\n找到 {len(video_files)} 個影片檔案:")
    for i, video in enumerate(video_files, 1):
        print(f"  {i}. {video.name}")
    
    # 選擇影片
    if len(video_files) == 1:
        selected_video = video_files[0]
        print(f"\n自動選擇: {selected_video.name}")
    else:
        try:
            choice = int(input(f"\n請選擇要分析的影片 (1-{len(video_files)}): "))
            selected_video = video_files[choice - 1]
        except (ValueError, IndexError):
            print("❌ 無效的選擇")
            return
    
    print(f"\n📹 處理影片: {selected_video.name}")
    print("-" * 60)
    
    # 導入模組
    try:
        from src.detection.pose_detector import TennisPoseDetector
        from src.analysis.stability import CoreStabilityAnalyzer
    except ImportError as e:
        print(f"❌ 導入錯誤: {e}")
        print("\n請確保你在專案根目錄執行此腳本")
        return
    
    # 初始化偵測器
    print("\n⚙️  初始化偵測器...")
    detector = TennisPoseDetector(CONFIG)
    
    # 處理影片
    output_path = Path('data/output') / f'analyzed_{selected_video.name}'
    landmarks_data = detector.process_video(
        str(selected_video),
        str(output_path)
    )
    
    # 分析姿態
    print("\n📊 分析姿態...")
    analyzer = CoreStabilityAnalyzer(CONFIG)
    results = analyzer.analyze(landmarks_data)
    
    if results:
        # 顯示結果
        print("\n" + "=" * 60)
        print("📈 分析結果")
        print("=" * 60)
        print(f"\n🎯 穩定性分數: {results['stability_score']:.2f} / 100")
        print(f"📊 評級: {results['grade']}")
        print(f"\n✅ 有效分析幀數: {results['valid_frames']}")
        
        print("\n--- 軀幹穩定性 ---")
        trunk = results['trunk_stability']
        print(f"  平均傾斜角度: {trunk['trunk_angle_mean']:.2f}° (理想 < 15°)")
        print(f"  角度標準差: {trunk['trunk_angle_std']:.2f}° (越小越穩定)")
        print(f"  肩膀傾斜變化: {trunk['shoulder_tilt_std']:.4f}")
        print(f"  重心移動程度: {trunk['hip_movement_mean']:.4f}")
        
        print("\n--- 膝蓋角度分析 ---")
        knee = results['knee_analysis']
        print(f"  平均角度: {knee['avg_knee_mean']:.2f}°")
        print(f"  最小角度: {knee['avg_knee_min']:.2f}° (彎曲最深)")
        print(f"  角度變化: {knee['avg_knee_std']:.2f}° (越小越穩定)")
        
        print("\n" + "=" * 60)
        print(f"✅ 處理完成！輸出影片: {output_path}")
        print("=" * 60)
        
        # 儲存結果到文字檔
        report_path = output_path.with_suffix('.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("Tennis Pose Analysis Report\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"影片: {selected_video.name}\n")
            f.write(f"穩定性分數: {results['stability_score']:.2f} / 100\n")
            f.write(f"評級: {results['grade']}\n\n")
            f.write("軀幹穩定性:\n")
            for key, value in trunk.items():
                f.write(f"  {key}: {value:.4f}\n")
            f.write("\n膝蓋角度:\n")
            for key, value in knee.items():
                f.write(f"  {key}: {value:.4f}\n")
        
        print(f"📄 分析報告已儲存: {report_path}")
    else:
        print("\n❌ 分析失敗：沒有足夠的姿態資料")
    
    print("\n✨ 完成！")


if __name__ == "__main__":
    main()
