#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLO火焰检测模型训练脚本
使用fire_dataset文件夹中的火焰图片和无火图片训练YOLOv8模型
"""

import os
import shutil
from pathlib import Path
import random

def prepare_yolo_dataset():
    """准备YOLO格式的数据集"""
    
    dataset_dir = Path("fire_dataset")
    fire_images_dir = dataset_dir / "fire_images"
    non_fire_images_dir = dataset_dir / "non_fire_images"
    
    # 创建YOLO格式的目录结构
    yolo_train_dir = dataset_dir / "yolo_data" / "train"
    yolo_val_dir = dataset_dir / "yolo_data" / "val"
    
    for dir_path in [yolo_train_dir, yolo_val_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)
        (dir_path / "images").mkdir(exist_ok=True)
        (dir_path / "labels").mkdir(exist_ok=True)
    
    # 获取所有图片文件
    fire_images = sorted(list(fire_images_dir.glob("*.png")))
    non_fire_images = sorted(list(non_fire_images_dir.glob("*.png")))
    
    print(f"找到 {len(fire_images)} 张火焰图片")
    print(f"找到 {len(non_fire_images)} 张无火图片")
    
    # 80%用于训练，20%用于验证
    train_ratio = 0.8
    
    # 分割火焰图片
    fire_train_count = int(len(fire_images) * train_ratio)
    fire_train_images = fire_images[:fire_train_count]
    fire_val_images = fire_images[fire_train_count:]
    
    # 分割无火图片
    non_fire_train_count = int(len(non_fire_images) * train_ratio)
    non_fire_train_images = non_fire_images[:non_fire_train_count]
    non_fire_val_images = non_fire_images[non_fire_train_count:]
    
    print(f"\n数据集划分:")
    print(f"火焰图片 - 训练集: {len(fire_train_images)}, 验证集: {len(fire_val_images)}")
    print(f"无火图片 - 训练集: {len(non_fire_train_images)}, 验证集: {len(non_fire_val_images)}")
    
    # 处理训练集图片
    print("\n处理训练集...")
    process_images(fire_train_images, yolo_train_dir, 0)  # class 0 = fire
    process_images(non_fire_train_images, yolo_train_dir, 1)  # class 1 = non_fire
    
    # 处理验证集图片
    print("处理验证集...")
    process_images(fire_val_images, yolo_val_dir, 0)  # class 0 = fire
    process_images(non_fire_val_images, yolo_val_dir, 1)  # class 1 = non_fire
    
    print(f"\n数据集准备完成!")
    print(f"训练集: {len(fire_train_images) + len(non_fire_train_images)} 张图片")
    print(f"验证集: {len(fire_val_images) + len(non_fire_val_images)} 张图片")
    print(f"YOLO数据保存在: {dataset_dir / 'yolo_data'}")

def process_images(images, output_dir, class_id):
    """处理图片并生成标注文件"""
    images_dir = output_dir / "images"
    labels_dir = output_dir / "labels"
    
    for img_path in images:
        # 复制图片
        shutil.copy(img_path, images_dir / img_path.name)
        
        # 创建YOLO格式的标注文件
        label_path = labels_dir / img_path.with_suffix('.txt').name
        
        with open(label_path, 'w') as f:
            # YOLO格式: class_id x_center y_center width height (所有值归一化到0-1)
            # 假设整个图片都是这个类别
            f.write(f"{class_id} 0.5 0.5 1.0 1.0\n")

def train_yolo_model():
    """训练YOLOv8模型"""
    try:
        from ultralytics import YOLO
        import torch
        
        print("\n" + "="*50)
        print("开始训练YOLOv8火焰检测模型")
        print("="*50)
        
        # 检测GPU可用性
        if torch.cuda.is_available():
            device = '0'  # 使用第一个GPU
            print(f"\n检测到GPU: {torch.cuda.get_device_name(0)}")
        else:
            device = 'cpu'  # 使用CPU
            print("\n未检测到GPU，使用CPU进行训练")
            print("注意：CPU训练速度较慢，建议使用GPU以加快训练")
        
        # 加载预训练模型（使用YOLOv8n - 轻量级）
        model = YOLO('yolov8n.pt')
        
        # 开始训练
        print("\n训练参数:")
        print("- 模型: YOLOv8n")
        print("- 类别: fire (0), non_fire (1)")
        print("- 数据: fire_dataset/data.yaml")
        print("- 训练轮数: 100")
        print("- 图像大小: 640x640")
        print(f"- 设备: {device}")
        
        # 根据设备调整批次大小（CPU时减小批次）
        batch_size = 16 if device != 'cpu' else 8
        
        if device == 'cpu':
            print("- 注意: CPU训练，批次大小调整为8")
        
        results = model.train(
            data='fire_dataset/data.yaml',  # 数据集配置文件
            epochs=100,                   # 训练轮数
            imgsz=640,                    # 图像大小
            batch=batch_size,                # 批次大小
            device=device,                  # 使用GPU或CPU
            workers=4,                     # 数据加载线程数
            name='fire_detector',            # 实验名称
            project='runs/train',            # 保存目录
            exist_ok=True,                  # 允许覆盖
            patience=20,                    # 早停耐心值
            save=True,                      # 保存检查点
            plots=True,                     # 保存训练图表
        )
        
        print("\n" + "="*50)
        print("训练完成!")
        print("="*50)
        print(f"\n最佳模型保存在: runs/train/fire_detector/weights/best.pt")
        print(f"最后模型保存在: runs/train/fire_detector/weights/last.pt")
        
        return results
        
    except ImportError:
        print("\n错误: 未安装ultralytics库")
        print("请运行: pip install ultralytics")
        return None
    except Exception as e:
        print(f"\n训练出错: {e}")
        return None

def validate_model():
    """验证训练好的模型"""
    try:
        from ultralytics import YOLO
        
        print("\n" + "="*50)
        print("验证模型")
        print("="*50)
        
        # 加载最佳模型
        model = YOLO('runs/train/fire_detector/weights/best.pt')
        
        # 在验证集上测试
        results = model.val(
            data='fire_dataset/data.yaml',
            split='val',
            device='0'
        )
        
        print(f"\n验证结果:")
        print(f"- mAP50: {results.box.map50:.4f}")
        print(f"- mAP50-95: {results.box.map:.4f}")
        print(f"- 精确率: {results.box.mp:.4f}")
        print(f"- 召回率: {results.box.mr:.4f}")
        
        return results
        
    except Exception as e:
        print(f"\n验证出错: {e}")
        return None

def test_model():
    """测试训练好的模型"""
    try:
        from ultralytics import YOLO
        
        print("\n" + "="*50)
        print("测试模型")
        print("="*50)
        
        # 加载最佳模型
        model = YOLO('runs/train/fire_detector/weights/best.pt')
        
        # 在测试集上预测
        results = model(
            'fire_dataset/yolo_data/val/images',
            conf=0.5,
            save=True,
            save_txt=True,
            project='runs/detect',
            name='fire_test'
        )
        
        print(f"\n测试完成!")
        print(f"结果保存在: runs/detect/fire_test")
        
        return results
        
    except Exception as e:
        print(f"\n测试出错: {e}")
        return None

def main():
    """主函数"""
    print("="*50)
    print("YOLO火焰检测模型训练系统")
    print("="*50)
    
    # 步骤1: 准备数据集
    print("\n步骤1: 准备YOLO格式的数据集")
    prepare_yolo_dataset()
    
    # 步骤2: 训练模型
    print("\n步骤2: 训练YOLOv8模型")
    train_yolo_model()
    
    # 步骤3: 验证模型
    print("\n步骤3: 验证模型性能")
    validate_model()
    
    print("\n" + "="*50)
    print("全部完成!")
    print("="*50)

if __name__ == "__main__":
    main()
