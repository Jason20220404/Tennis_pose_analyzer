"""日誌工具 - 用於顯示程式運行訊息"""
import logging
import sys


def setup_logger(name, level=logging.INFO):
    """
    設置日誌記錄器
    
    Args:
        name: 記錄器名稱（通常是模組名稱）
        level: 日誌級別（INFO, DEBUG, WARNING, ERROR）
    
    Returns:
        logger: 配置好的日誌記錄器
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # 避免重複添加處理器
    if logger.handlers:
        return logger
    
    # 控制台處理器（輸出到螢幕）
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    
    # 設定輸出格式
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    handler.setFormatter(formatter)
    
    logger.addHandler(handler)
    return logger