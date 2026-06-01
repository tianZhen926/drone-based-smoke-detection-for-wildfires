#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速训练YOLO火焰检测模型（适合CPU或快速测试）
减少训练轮数和数据量，加快训练速度
"""

import os
from pathlib import Path

def quick_train():
    """快速训练模型"""
    try:
        from ultralytics import YOLO
        import torch
        
        print("="*50)
        print("快速训练YOLOv8火焰检测模型")
        print("="*50)
        
        # 检测GPU
        if torch.cuda.is_available():
            device = '0'
            print(f"\n检测到GPU: {torch.cuda.get_device_name(0)}")
        else:
            device = 'cpu'
            print("\n使用CPU进行快速训练")
        
        print("\n快速训练参数:")
        print("- 训练轮数: 20（快速测试）")
        print("- 图像大小: 416x416（更小更快）")
        print("- 批次大小: 8")
        
        # 加载预训练模型
        model = YOLO('yolov8n.pt')
        
        results = model.train(
            data='fire_dataset/data.yaml',
            epochs=20,                    # 减少到20轮
            imgsz=416,                    # 减小图像
            batch=8,                       # 减小批次
            device=device,
            workers=2,
            name='fire_detector_quick',
            project='runs/train',
            exist_ok=True,
            patience=10,                    # 更短的耐心值
            save=True,
            plots=True,
            verbose=True
        )
        
        print("\n" + "="*50)
        print("快速训练完成!")
        print("="*50)
        print(f"\n模型保存在: runs/train/fire_detector_quick/weights/best.pt")
        
        return results
        
    except Exception as e:
        print(f"\n训练出错: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    print("提示: 这是一个快速训练脚本，仅用于测试")
    print("如果需要更好的模型性能，请使用 train_fire_yolo.py 进行完整训练")
    quick_train()
