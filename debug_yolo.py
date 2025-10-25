"""
詳細診斷 YOLO 載入過程
"""
import os
import sys

print("=" * 60)
print("🔍 YOLO 載入診斷")
print("=" * 60)

# 1. 環境資訊
print("\n【環境資訊】")
print(f"Python: {sys.version}")
print(f"工作目錄: {os.getcwd()}")

# 2. 檢查套件版本
print("\n【套件版本】")
try:
    import torch
    print(f"✅ PyTorch: {torch.__version__}")
    print(f"   CUDA 可用: {torch.cuda.is_available()}")
    print(f"   CPU 線程數: {torch.get_num_threads()}")
except Exception as e:
    print(f"❌ PyTorch 錯誤: {e}")

try:
    import ultralytics
    print(f"✅ Ultralytics: {ultralytics.__version__}")
except Exception as e:
    print(f"❌ Ultralytics 錯誤: {e}")

try:
    import cv2
    print(f"✅ OpenCV: {cv2.__version__}")
except Exception as e:
    print(f"❌ OpenCV 錯誤: {e}")

# 3. 檢查模型檔案
print("\n【模型檔案】")
model_path = 'yolov8n.pt'
if os.path.exists(model_path):
    size = os.path.getsize(model_path)
    print(f"✅ 檔案存在: {model_path}")
    print(f"   大小: {size:,} bytes ({size/1024/1024:.2f} MB)")
else:
    print(f"❌ 檔案不存在: {model_path}")
    sys.exit(1)

# 4. 設定環境變數（減少輸出）
print("\n【設定環境】")
os.environ['YOLO_VERBOSE'] = 'False'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
print("✅ 環境變數已設定")

# 5. 逐步載入 YOLO
print("\n【載入 YOLO - 逐步追蹤】")

print("步驟 1: 導入 ultralytics...")
try:
    from ultralytics import YOLO
    print("  ✅ 導入成功")
except Exception as e:
    print(f"  ❌ 失敗: {e}")
    sys.exit(1)

print("步驟 2: 限制 PyTorch 線程...")
try:
    import torch
    torch.set_num_threads(1)
    print("  ✅ 線程限制設定完成")
except Exception as e:
    print(f" ⚠️  警告: {e}")

print("步驟 3: 創建 YOLO 物件...")
print("  ⏳ 正在載入模型（這可能需要 10-30 秒）...")
print("  💡 提示: 如果超過 1 分鐘沒反應，按 Ctrl+C 停止")

try:
    # 開始計時
    import time
    start_time = time.time()
    
    # 嘗試載入
    model = YOLO(model_path)
    
    elapsed = time.time() - start_time
    print(f"  ✅ 載入成功！耗時: {elapsed:.1f} 秒")
    
except KeyboardInterrupt:
    print("\n  ⚠️  使用者中斷")
    sys.exit(1)
except Exception as e:
    print(f"  ❌ 載入失敗: {e}")
    print("\n【錯誤詳情】")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n步驟 4: 測試推理...")
try:
    import numpy as np
    test_img = np.zeros((640, 640, 3), dtype=np.uint8)
    results = model(test_img, verbose=False)
    print("  ✅ 推理成功")
except Exception as e:
    print(f"  ❌ 推理失敗: {e}")

print("\n" + "=" * 60)
print("✅ 診斷完成")
print("=" * 60)