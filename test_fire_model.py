#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用训练好的YOLO火焰检测模型进行火情检测
"""

import cv2
import numpy as np
from pathlib import Path

def test_trained_model():
    """测试训练好的模型"""
    try:
        from ultralytics import YOLO
        
        print("="*50)
        print("使用训练好的模型进行火焰检测")
        print("="*50)
        
        # 加载训练好的模型
        model_path = 'runs/train/fire_detector/weights/best.pt'
        
        if not Path(model_path).exists():
            print(f"\n错误: 未找到训练好的模型: {model_path}")
            print("请先运行 train_fire_yolo.py 训练模型")
            return
        
        model = YOLO(model_path)
        print(f"已加载模型: {model_path}")
        
        # 获取类名
        class_names = model.names
        print(f"类别: {class_names}")
        
        # 查找测试视频
        video_files = [f for f in Path('.').glob('*.avi')] + list(Path('.').glob('*.mp4'))
        
        if not video_files:
            print("\n未找到视频文件，请将avi或mp4视频文件放在当前目录")
            return
        
        # 使用第一个视频文件
        video_path = video_files[0]
        print(f"\n使用测试视频: {video_path}")
        
        # 打开视频
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            print(f"\n错误: 无法打开视频文件: {video_path}")
            return
        
        # 获取视频信息
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"视频信息: {fps:.1f}fps, {total_frames}帧")
        
        # 创建输出目录
        output_dir = Path('runs/detect/fire_test_output')
        output_dir.mkdir(parents=True, exist_ok=True)
        
        frame_count = 0
        fire_count = 0
        non_fire_count = 0
        
        print("\n开始检测...按 'q' 退出")
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("\n视频播放完毕")
                break
            
            frame_count += 1
            
            # 使用模型进行检测
            results = model(frame, conf=0.5, verbose=False)
            
            # 绘制检测结果
            for result in results:
                if result.boxes is not None:
                    for box in result.boxes:
                        # 获取检测框信息
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        class_id = int(box.cls)
                        confidence = float(box.conf)
                        
                        # 获取类别名称
                        class_name = class_names[class_id] if class_id < len(class_names) else f'class_{class_id}'
                        
                        # 统计
                        if class_id == 0:  # fire
                            fire_count += 1
                            color = (0, 0, 255)  # 红色
                        else:  # non_fire
                            non_fire_count += 1
                            color = (0, 255, 0)  # 绿色
                        
                        # 绘制检测框
                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                        
                        # 绘制标签
                        label = f"{class_name}: {confidence:.2f}"
                        cv2.putText(frame, label, (int(x1), int(y1)-10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # 显示帧信息
            cv2.putText(frame, f"Frame: {frame_count}/{total_frames}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # 显示统计信息
            stats = f"Fire: {fire_count}, Non-Fire: {non_fire_count}"
            cv2.putText(frame, stats, (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # 显示结果
            cv2.imshow('Fire Detection', frame)
            
            # 保存结果帧
            if frame_count % 10 == 0:  # 每10帧保存一次
                cv2.imwrite(str(output_dir / f'frame_{frame_count:06d}.jpg'), frame)
            
            # 按 'q' 退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # 释放资源
        cap.release()
        cv2.destroyAllWindows()
        
        # 打印统计信息
        print("\n" + "="*50)
        print("检测统计")
        print("="*50)
        print(f"总帧数: {frame_count}")
        print(f"火焰检测次数: {fire_count}")
        print(f"非火焰检测次数: {non_fire_count}")
        print(f"检测结果保存在: {output_dir}")
        
    except ImportError:
        print("\n错误: 未安装ultralytics库")
        print("请运行: pip install ultralytics")
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_trained_model()
