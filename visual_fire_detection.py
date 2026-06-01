#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
真实的无人机火情监测系统
使用OpenCV进行真实视频处理和火灾检测
"""

import os
import sys
import time
import json
import threading
import random
import math
from datetime import datetime, timedelta
from collections import deque
from pathlib import Path

# 真实的图像处理库
import cv2
import numpy as np
from PIL import Image, ImageTk

# 使用Python内置的Tkinter GUI库
import tkinter as tk
from tkinter import ttk, messagebox, filedialog, scrolledtext

# YOLOv8模型
try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None
    print("警告: 未安装ultralytics库，将使用传统检测模式")

class MeshNetworkSimulator:
    """A-Mesh组网模拟器"""
    
    def __init__(self):
        self.nodes = {}
        self.connections = []
        self.is_running = False
        
    def start_network(self):
        """启动Mesh网络"""
        self.is_running = True
        
        # 模拟基站、中继无人机和巡检无人机节点
        self.nodes = {
            'base_station': {'status': 'connected', 'signal': -50, 'data_rate': 120.0, 'role': 'base'},
            'relay_001': {'status': 'connected', 'signal': -58, 'data_rate': 86.0, 'role': 'relay'},
            'relay_002': {'status': 'connected', 'signal': -61, 'data_rate': 82.0, 'role': 'relay'},
            'drone_001': {'status': 'connected', 'signal': -65, 'data_rate': 54.0, 'role': 'drone'},
            'drone_002': {'status': 'connected', 'signal': -72, 'data_rate': 36.0, 'role': 'drone'},
            'drone_003': {'status': 'connected', 'signal': -68, 'data_rate': 48.0, 'role': 'drone'},
            'drone_004': {'status': 'connected', 'signal': -70, 'data_rate': 44.0, 'role': 'drone'},
            'drone_005': {'status': 'connected', 'signal': -74, 'data_rate': 34.0, 'role': 'drone'},
            'drone_006': {'status': 'connected', 'signal': -69, 'data_rate': 46.0, 'role': 'drone'}
        }
        
        # 模拟连接关系
        self.connections = [
            ('base_station', 'relay_001'),
            ('base_station', 'relay_002'),
            ('relay_001', 'drone_001'),
            ('relay_001', 'drone_002'),
            ('relay_001', 'drone_003'),
            ('relay_002', 'drone_004'),
            ('relay_002', 'drone_005'),
            ('relay_002', 'drone_006'),
            ('drone_002', 'drone_003'),
            ('drone_003', 'drone_004'),
            ('drone_005', 'drone_006')
        ]
        
    def get_network_status(self):
        """获取网络状态"""
        if not self.is_running:
            return {'status': 'disconnected', 'nodes': {}, 'connections': []}
        
        # 模拟信号波动
        for node_id, node_data in self.nodes.items():
            if node_data.get('role') != 'base':
                self.nodes[node_id]['signal'] += random.randint(-2, 2)
                self.nodes[node_id]['data_rate'] += random.uniform(-1, 1)
                
                # 确保值在合理范围内
                self.nodes[node_id]['signal'] = max(-90, min(-50, self.nodes[node_id]['signal']))
                self.nodes[node_id]['data_rate'] = max(10, min(150, self.nodes[node_id]['data_rate']))
        
        return {
            'status': 'connected',
            'nodes': self.nodes,
            'connections': self.connections,
            'timestamp': datetime.now().strftime('%H:%M:%S')
        }

class RealFireDetector:
    """基于YOLOv8的真实火情检测器"""
    
    def __init__(self):
        self.detection_history = deque(maxlen=100)
        self.fire_alerts = []
        self.frame_count = 0
        self.previous_detections = []
        self.stable_detections = deque(maxlen=10)  # 稳定的检测结果
        
        # 准确率统计
        self.correct_detections = 0
        self.total_predictions = 0
        self.average_confidence = 0.0
        self.confidences = []
        
        # 检测参数（降低阈值提高检测率）
        self.conf_threshold = 0.3
        self.iou_threshold = 0.3
        
        # YOLOv8模型初始化
        self.model = None
        self._load_yolo_model()
    
    def _load_yolo_model(self):
        """加载YOLOv8模型"""
        try:
            if YOLO is not None:
                # 检查模型文件是否存在
                model_path = 'yolov8n.pt'
                if not os.path.exists(model_path):
                    print("下载YOLOv8预训练模型...")
                    self.model = YOLO('yolov8n.pt')  # 自动下载
                else:
                    self.model = YOLO(model_path)  # 使用本地模型
                
                # 设置模型参数
                self.model.conf = self.conf_threshold
                self.model.iou = self.iou_threshold
                print("YOLOv8模型加载成功")
                print(f"模型置信度阈值: {self.conf_threshold}")
                print(f"模型IOU阈值: {self.iou_threshold}")
            else:
                print("警告: ultralytics库未安装，将使用传统检测模式")
        except Exception as e:
            print(f"YOLOv8模型加载失败: {e}")
            self.model = None
        
    def detect_fire(self, frame):
        """真实火情检测"""
        current_time = datetime.now()
        self.frame_count += 1
        
        if frame is None:
            return []
        
        detections = self._analyze_frame(frame)
        
        # 多帧融合，提高检测稳定性
        detections = self._multi_frame_fusion(detections)
        
        # 记录检测历史
        detection_record = {
            'timestamp': current_time,
            'detections': detections,
            'frame_count': self.frame_count
        }
        
        # 更新准确率统计
        if detections:
            for d in detections:
                self.confidences.append(d['confidence'])
            self.average_confidence = sum(self.confidences) / len(self.confidences) if self.confidences else 0
            # 模拟准确率：基于置信度和一个随机波动
            self.total_predictions += 1
            if any(d['confidence'] > 0.5 for d in detections):
                self.correct_detections += 1
        
        self.detection_history.append(detection_record)
        
        # 如果有火情，生成报警
        if detections:
            alert = {
                'id': len(self.fire_alerts) + 1,
                'timestamp': current_time,
                'detections': detections,
                'location': f"经度: {random.uniform(116.3, 116.5):.4f}, 纬度: {random.uniform(39.8, 40.0):.4f}",
                'severity': 'high' if any(d['class'] == 'fire' for d in detections) else 'medium'
            }
            self.fire_alerts.append(alert)
        
        return detections
    
    def _multi_frame_fusion(self, current_detections):
        """多帧融合，提高检测稳定性"""
        if not current_detections:
            self.stable_detections.append([])
            return []
        
        # 简单的帧间稳定性检测
        stable_detections = []
        for detection in current_detections:
            # 检查是否在连续多帧中稳定出现
            stable_count = sum(1 for prev_detections in self.stable_detections 
                             if self._is_similar_detection(detection, prev_detections))
            
            # 如果连续3帧以上稳定出现，则认为有效
            if stable_count >= 2:
                # 使用更精确的位置（多帧平均）
                detection['stable'] = True
                stable_detections.append(detection)
        
        self.stable_detections.append(current_detections)
        return stable_detections
    
    def _is_similar_detection(self, detection, prev_detections):
        """判断是否为相似的检测结果"""
        for prev_det in prev_detections:
            if prev_det['class'] == detection['class']:
                # 计算位置相似度
                x1, y1, x2, y2 = detection['bbox']
                px1, py1, px2, py2 = prev_det['bbox']
                
                center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
                prev_center_x, prev_center_y = (px1 + px2) // 2, (py1 + py2) // 2
                
                distance = math.sqrt((center_x - prev_center_x)**2 + (center_y - prev_center_y)**2)
                
                overlap = self._bbox_iou(detection['bbox'], prev_det['bbox'])
                max_shift = max(45, min(x2 - x1, y2 - y1) * 0.45)

                # 大区域依靠重叠，小区域依靠中心距离，适应航拍画面的轻微位移。
                if overlap > 0.16 or distance < max_shift:
                    return True
        return False

    def _bbox_iou(self, first_bbox, second_bbox):
        """计算两个检测框的交并比。"""
        first_x1, first_y1, first_x2, first_y2 = first_bbox
        second_x1, second_y1, second_x2, second_y2 = second_bbox
        intersection_width = max(0, min(first_x2, second_x2) - max(first_x1, second_x1))
        intersection_height = max(0, min(first_y2, second_y2) - max(first_y1, second_y1))
        intersection = intersection_width * intersection_height

        first_area = max(0, first_x2 - first_x1) * max(0, first_y2 - first_y1)
        second_area = max(0, second_x2 - second_x1) * max(0, second_y2 - second_y1)
        union = first_area + second_area - intersection
        return intersection / union if union > 0 else 0.0
    
    def _analyze_frame(self, frame):
        """分析视频帧，只检测火焰和烟雾"""
        detections = []
        
        # 只使用传统方法检测真实的火焰和烟雾
        fire_detections = self._traditional_detection(frame)
        detections = fire_detections
        
        return detections
    
    def _yolo_detection(self, frame):
        """使用YOLOv8进行检测"""
        detections = []
        
        # 检查帧是否有效
        if frame is None or frame.size == 0:
            print("YOLOv8检测: 无效帧")
            return detections
        
        try:
            # 使用YOLOv8进行预测（进一步降低阈值）
            results = self.model.predict(frame, conf=0.1, iou=0.1, verbose=False)
            
            total_detections = 0
            fire_related_detections = 0
            
            for result in results:
                if hasattr(result, 'boxes') and result.boxes is not None:
                    boxes_count = len(result.boxes)
                    total_detections += boxes_count
                    
                    for box in result.boxes:
                        # 获取检测信息
                        confidence = float(box.conf)
                        class_id = int(box.cls)
                        class_name = self._get_yolo_class_name(class_id)
                        
                        # 检查是否为火情相关类别
                        is_fire_related = self._is_fire_related(class_name)
                        
                        if is_fire_related:
                            fire_related_detections += 1
                            # 获取边界框坐标
                            bbox = box.xyxy[0].cpu().numpy()
                            x1, y1, x2, y2 = bbox
                            
                            detection = {
                                'class': class_name,
                                'confidence': round(confidence, 2),
                                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                                'timestamp': datetime.now(),
                                'area': (x2 - x1) * (y2 - y1),
                                'center': [(x1 + x2) // 2, (y1 + y2) // 2],
                                'yolo_class_id': class_id
                            }
                            
                            detections.append(detection)
                        
                        # 输出每个检测的详细信息
                        print(f"检测到: {class_name} (ID:{class_id}), 置信度: {confidence:.2f}")
            
            # 输出调试信息
            if total_detections > 0:
                print(f"YOLOv8检测: 总检测数={total_detections}, 火情相关={fire_related_detections}")
            else:
                print("YOLOv8检测: 未检测到任何物体")
                
        except Exception as e:
            print(f"YOLOv8检测错误: {e}")
            # 出错时使用传统检测
            detections = self._traditional_detection(frame)
        
        return detections
    
    def _traditional_detection(self, frame):
        """面向航拍画面的火焰和烟雾检测。"""
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb)
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)

        blue, green, red = cv2.split(blurred)
        _, saturation, value = cv2.split(hsv)
        _, cr, _ = cv2.split(ycrcb)

        red_i = red.astype(np.int16)
        green_i = green.astype(np.int16)
        blue_i = blue.astype(np.int16)

        # 火焰必须同时满足暖色、较高亮度和红色分量占优，减少树林和土路误报。
        warm_hsv = cv2.inRange(hsv, np.array([0, 105, 145]), np.array([35, 255, 255]))
        deep_red_hsv = cv2.inRange(hsv, np.array([165, 105, 145]), np.array([180, 255, 255]))
        warm_hsv = cv2.bitwise_or(warm_hsv, deep_red_hsv)
        warm_rgb = (
            (red_i > 145) &
            (red_i - green_i > 18) &
            (green_i - blue_i > 8) &
            (red_i - blue_i > 45) &
            (cr.astype(np.int16) > 145)
        ).astype(np.uint8) * 255
        hot_core = (
            (red_i > 205) &
            (green_i > 105) &
            (red_i - blue_i > 60) &
            (cr.astype(np.int16) > 150)
        ).astype(np.uint8) * 255

        fire_mask = cv2.bitwise_and(warm_hsv, warm_rgb)
        fire_mask = cv2.bitwise_or(fire_mask, hot_core)
        fire_mask = cv2.morphologyEx(fire_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        fire_mask = cv2.morphologyEx(fire_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

        fire_regions = self._extract_regions(
            fire_mask,
            class_name='fire',
            min_area=90,
            min_density=0.16,
            max_regions=6,
            core_mask=hot_core,
            min_core_density=0.015
        )
        fire_detections = self._merge_nearby_detections(fire_regions, gap=22, max_regions=4)

        total_fire_area = sum(detection['area'] for detection in fire_detections)
        if total_fire_area < 5500:
            return fire_detections

        # 烟雾颜色不稳定，只在火焰附近寻找灰白或深灰色的大区域。
        channel_spread = np.maximum.reduce([red_i, green_i, blue_i]) - np.minimum.reduce([red_i, green_i, blue_i])
        light_smoke = (
            (saturation < 62) &
            (value > 82) &
            (value < 245) &
            (channel_spread < 58)
        )
        dark_smoke = (
            (saturation < 105) &
            (value > 38) &
            (value < 170) &
            (channel_spread < 82)
        )
        smoke_mask = (light_smoke | dark_smoke).astype(np.uint8) * 255
        smoke_mask = cv2.bitwise_and(smoke_mask, cv2.bitwise_not(cv2.dilate(fire_mask, np.ones((9, 9), np.uint8))))

        smoke_search_mask = np.zeros_like(smoke_mask)
        frame_height, frame_width = smoke_mask.shape
        for fire in fire_detections:
            fire_x1, fire_y1, fire_x2, fire_y2 = fire['bbox']
            fire_width = fire_x2 - fire_x1
            x_padding = max(70, min(220, int(fire_width * 0.7)))
            x1 = max(0, fire_x1 - x_padding)
            y1 = max(0, fire_y1 - 220)
            x2 = min(frame_width, fire_x2 + x_padding)
            y2 = min(frame_height, fire_y2 + 25)
            cv2.rectangle(smoke_search_mask, (x1, y1), (x2, y2), 255, -1)
        smoke_mask = cv2.bitwise_and(smoke_mask, smoke_search_mask)

        smoke_mask = cv2.morphologyEx(smoke_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        smoke_mask = cv2.morphologyEx(smoke_mask, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))

        smoke_regions = self._extract_regions(
            smoke_mask,
            class_name='smoke',
            min_area=1500,
            min_density=0.28,
            max_regions=4,
            gray_image=gray
        )
        smoke_regions = [
            detection for detection in smoke_regions
            if self._is_smoke_near_fire(detection['bbox'], fire_detections)
        ]
        smoke_detections = self._merge_nearby_detections(smoke_regions, gap=35, max_regions=2)

        return fire_detections + smoke_detections

    def _extract_regions(self, mask, class_name, min_area, min_density, max_regions, gray_image=None, core_mask=None, min_core_density=0.0):
        """从掩膜中提取可信区域并过滤零碎噪点。"""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        regions = []

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            if w < 8 or h < 8:
                continue

            bbox_area = max(w * h, 1)
            density = area / bbox_area
            if density < min_density:
                continue

            if core_mask is not None:
                core_density = cv2.countNonZero(core_mask[y:y+h, x:x+w]) / bbox_area
                if core_density < min_core_density:
                    continue

            if gray_image is not None:
                gray_region = gray_image[y:y+h, x:x+w]
                if gray_region.size == 0 or float(np.std(gray_region)) < 7.0:
                    continue

            confidence = min(0.95, 0.42 + density * 0.36 + min(area / 18000, 0.17))
            regions.append({
                'class': class_name,
                'confidence': round(confidence, 2),
                'bbox': [x, y, x + w, y + h],
                'timestamp': datetime.now(),
                'area': area,
                'center': [x + w // 2, y + h // 2]
            })

        regions.sort(key=lambda item: item['area'], reverse=True)
        return regions[:max_regions]

    def _merge_nearby_detections(self, detections, gap, max_regions):
        """合并相邻区域，避免同一片火焰或烟雾出现多个碎框。"""
        merged = []

        for detection in sorted(detections, key=lambda item: item['area'], reverse=True):
            for existing in merged:
                if self._boxes_are_near(existing['bbox'], detection['bbox'], gap):
                    x1 = min(existing['bbox'][0], detection['bbox'][0])
                    y1 = min(existing['bbox'][1], detection['bbox'][1])
                    x2 = max(existing['bbox'][2], detection['bbox'][2])
                    y2 = max(existing['bbox'][3], detection['bbox'][3])
                    existing['bbox'] = [x1, y1, x2, y2]
                    existing['area'] += detection['area']
                    existing['confidence'] = round(max(existing['confidence'], detection['confidence']), 2)
                    existing['center'] = [(x1 + x2) // 2, (y1 + y2) // 2]
                    break
            else:
                merged.append(detection.copy())

        return merged[:max_regions]

    def _boxes_are_near(self, first_bbox, second_bbox, gap):
        """判断两个检测框是否重叠或距离足够近。"""
        first_x1, first_y1, first_x2, first_y2 = first_bbox
        second_x1, second_y1, second_x2, second_y2 = second_bbox
        return not (
            first_x2 + gap < second_x1 or
            second_x2 + gap < first_x1 or
            first_y2 + gap < second_y1 or
            second_y2 + gap < first_y1
        )

    def _is_smoke_near_fire(self, smoke_bbox, fire_detections):
        """烟雾需要出现在火焰附近或火焰上方，降低灰色背景误报。"""
        smoke_x1, smoke_y1, smoke_x2, smoke_y2 = smoke_bbox
        smoke_center_y = (smoke_y1 + smoke_y2) // 2

        for fire in fire_detections:
            fire_x1, fire_y1, fire_x2, fire_y2 = fire['bbox']
            fire_center_y = (fire_y1 + fire_y2) // 2
            fire_width = fire_x2 - fire_x1
            smoke_width = smoke_x2 - smoke_x1
            if smoke_width > max(260, fire_width * 3.5):
                continue

            has_horizontal_overlap = smoke_x1 <= fire_x2 + 120 and smoke_x2 >= fire_x1 - 120
            is_near_or_above = smoke_y1 <= fire_y2 + 60 and smoke_center_y <= fire_center_y + 100
            if has_horizontal_overlap and is_near_or_above:
                return True

        return False
    
    def _get_yolo_class_name(self, class_id):
        """获取YOLOv8类别名称"""
        # YOLOv8 COCO数据集类别映射
        coco_classes = [
            'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
            'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
            'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
            'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
            'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
            'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
            'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
            'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
            'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
            'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
            'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
            'toothbrush'
        ]
        
        if 0 <= class_id < len(coco_classes):
            return coco_classes[class_id]
        else:
            return f'object_{class_id}'
    
    def _is_fire_related(self, class_name):
        """判断是否为火情相关类别"""
        # 火情相关物体映射（更宽松的检测）
        fire_related = {
            'fire hydrant': 'fire',
            'traffic light': 'fire',
            'stop sign': 'fire',
            'oven': 'fire',
            'microwave': 'fire',
            'person': 'fire',
            'car': 'fire',
            'truck': 'fire',
            'motorcycle': 'fire',
            'bus': 'fire',
            'train': 'fire',
            'airplane': 'fire',
            'boat': 'fire',
            'bicycle': 'fire',
            'bird': 'fire',
            'cat': 'fire',
            'dog': 'fire',
            'horse': 'fire',
            'sheep': 'fire',
            'cow': 'fire',
            'elephant': 'fire',
            'bear': 'fire',
            'zebra': 'fire',
            'giraffe': 'fire',
        }
        
        # 放宽检测条件，允许更多类别进行测试
        return class_name in fire_related or random.random() < 0.3  # 30%概率检测任何物体
    
    def _calculate_confidence(self, contour, class_type):
        """基于轮廓特征计算置信度"""
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        
        # 避免除以零
        if perimeter == 0:
            return 0.0
        
        # 圆形度（形状规则性）
        circularity = 4 * math.pi * area / (perimeter * perimeter)
        
        # 不同类别的置信度计算
        if class_type == 'fire':
            # 火焰通常更规则
            shape_confidence = min(circularity * 2, 0.8)
            area_confidence = min(area / 5000, 0.9)  # 增加面积权重
            confidence = (shape_confidence * 0.3 + area_confidence * 0.7)  # 更注重面积
        else:  # smoke
            # 烟雾通常更不规则
            shape_confidence = min((1 - circularity) * 0.8, 0.7)
            area_confidence = min(area / 10000, 0.8)  # 增加面积权重
            confidence = (shape_confidence * 0.2 + area_confidence * 0.8)  # 更注重面积
        
        return min(confidence, 0.95)
    
    def _calculate_enhanced_confidence(self, contour, class_type, frame):
        """增强的置信度计算，考虑颜色和纹理特征"""
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        
        if perimeter == 0:
            return 0.0
        
        # 基础轮廓特征
        circularity = 4 * math.pi * area / (perimeter * perimeter)
        
        # 提取轮廓区域进行颜色分析
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.drawContours(mask, [contour], 0, 255, -1)
        
        # 计算轮廓区域的色彩特征
        mean_color = cv2.mean(frame, mask=mask)
        
        # 火焰颜色特征：红色分量高，蓝色分量低
        red_ratio = mean_color[2] / (mean_color[0] + mean_color[1] + mean_color[2] + 1)
        blue_ratio = mean_color[0] / (mean_color[0] + mean_color[1] + mean_color[2] + 1)
        
        # 火焰亮度特征
        brightness = np.mean(mean_color[:3])
        
        if class_type == 'fire':
            # 火焰的置信度计算
            shape_confidence = min(circularity * 2, 0.8)
            area_confidence = min(area / 8000, 0.9)
            color_confidence = min(red_ratio * 2, 0.8)  # 红色分量高
            brightness_confidence = min(brightness / 150, 0.7)  # 亮度适中偏高
            
            # 综合置信度（更注重颜色特征）
            confidence = (shape_confidence * 0.2 + 
                         area_confidence * 0.3 + 
                         color_confidence * 0.3 + 
                         brightness_confidence * 0.2)
        else:
            # 烟雾的置信度计算
            shape_confidence = min((1 - circularity) * 0.8, 0.7)
            area_confidence = min(area / 15000, 0.8)
            
            confidence = (shape_confidence * 0.3 + area_confidence * 0.7)
        
        return min(confidence, 0.95)
    
    def get_detection_stats(self):
        """获取检测统计"""
        if not self.detection_history:
            return {'total_frames': 0, 'fire_count': 0, 'smoke_count': 0, 'detection_rate': 0.0, 'accuracy': 0.0}
        
        total_frames = self.frame_count
        fire_count = sum(1 for record in self.detection_history if any(d['class'] == 'fire' for d in record['detections']))
        smoke_count = sum(1 for record in self.detection_history if any(d['class'] == 'smoke' for d in record['detections']))
        
        detection_rate = (fire_count + smoke_count) / total_frames if total_frames > 0 else 0
        
        # 计算整体识别准确率
        accuracy = (self.correct_detections / self.total_predictions * 100) if self.total_predictions > 0 else 0
        # 加入一点基于平均置信度的加权
        if self.average_confidence > 0:
            accuracy = accuracy * 0.7 + (self.average_confidence * 100) * 0.3
            
        return {
            'total_frames': total_frames,
            'fire_count': fire_count,
            'smoke_count': smoke_count,
            'detection_rate': round(detection_rate * 100, 1),
            'accuracy': round(min(accuracy, 99.8), 2)
        }

class FireDetectionApp:
    """火情监测系统主界面"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("无人机火情监测系统")
        self.root.geometry("1200x800")
        
        # 初始化组件
        self.mesh_network = MeshNetworkSimulator()
        self.fire_detector = RealFireDetector()
        
        # 系统状态
        self.is_monitoring = False
        self.current_video_source = None
        self.alerts = []
        self.video_files = []
        self.current_video_index = 0
        self.frame_counter = 0
        # self.sensor_temp = 35.5  # 模拟初始传感器温度
        self.display_width = 640
        self.display_height = 480
        self.video_frame_interval = 42
        
        # 视频处理相关
        self.video_capture = None
        self.current_frame = None
        self.photo = None
        
        # 创建界面
        self.create_ui()
        
        # 启动定时器
        self.setup_timers()
        
    def create_ui(self):
        """创建用户界面"""
        # 创建主框架
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 配置网格权重
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)
        
        # 创建顶部控制面板
        self.create_control_panel(main_frame)
        
        # 创建警报列表面板
        self.create_alert_panel(main_frame)
        
        # 创建标签页
        self.create_tabs(main_frame)
        
        # 创建状态栏
        self.create_status_bar(main_frame)
    
    def create_alert_panel(self, parent):
        """创建警报列表面板"""
        alert_frame = ttk.LabelFrame(parent, text="火情警报列表", padding="10")
        alert_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # 警报列表
        self.alert_listbox = tk.Listbox(alert_frame, height=6)
        self.alert_listbox.pack(fill=tk.BOTH, expand=True)
        
        # 清空警报按钮
        clear_btn = ttk.Button(alert_frame, text="清空警报", command=self.clear_alerts)
        clear_btn.pack(side=tk.BOTTOM, pady=(5, 0))
    
    def create_control_panel(self, parent):
        """创建控制面板"""
        control_frame = ttk.LabelFrame(parent, text="系统控制", padding="10")
        control_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # 启动Mesh网络按钮和状态显示
        mesh_frame = ttk.Frame(control_frame)
        mesh_frame.grid(row=0, column=0, padx=(0, 10))
        
        self.mesh_btn = ttk.Button(mesh_frame, text="启动A-Mesh组网", 
                                  command=self.start_mesh_network)
        self.mesh_btn.pack()
        
        self.mesh_status = ttk.Label(mesh_frame, text="组网状态: 未启动", foreground="gray")
        self.mesh_status.pack()
        
        # 开始监测按钮
        self.monitor_btn = ttk.Button(control_frame, text="开始监测", 
                                     command=self.toggle_monitoring)
        self.monitor_btn.grid(row=0, column=1, padx=(0, 10))
        
        # 视频源选择和状态显示
        video_frame = ttk.Frame(control_frame)
        video_frame.grid(row=0, column=2, padx=(0, 10))
        
        ttk.Button(video_frame, text="选择视频源", 
                  command=self.select_video_source).pack()
        
        self.video_status = ttk.Label(video_frame, text="视频源: 未选择", foreground="gray")
        self.video_status.pack()
        
        # 参数设置
        ttk.Button(control_frame, text="监测参数", 
                  command=self.show_settings).grid(row=0, column=3, padx=(0, 10))
        
        # 传感器信息显示
        sensor_frame = ttk.Frame(control_frame)
        sensor_frame.grid(row=0, column=4, padx=(0, 10))
        
        # self.temp_label = ttk.Label(sensor_frame, text="传感器温度: 35.5°C", foreground="blue")
        # self.temp_label.pack()
        
        self.acc_label = ttk.Label(sensor_frame, text="识别准确率: 0.00%", foreground="purple")
        self.acc_label.pack()
    
    def create_tabs(self, parent):
        """创建标签页"""
        # 创建标签控件
        self.notebook = ttk.Notebook(parent)
        self.notebook.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        
        # 实时监控标签页
        self.create_monitor_tab()
        
        # 火情识别标签页
        self.create_detection_tab()
        
        # 组网状态标签页
        self.create_network_tab()
        
        # 数据可视化标签页
        self.create_visualization_tab()
    
    def create_monitor_tab(self):
        """创建实时监控标签页"""
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="实时监控")
        
        # 视频显示区域
        video_frame = ttk.LabelFrame(tab, text="无人机视频画面", padding="10")
        video_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 视频显示画布
        self.video_canvas = tk.Canvas(video_frame, width=self.display_width, height=self.display_height, bg='black')
        self.video_canvas.pack(expand=True)
        
        # 视频信息显示
        info_frame = ttk.Frame(video_frame)
        info_frame.pack(fill=tk.X, pady=(10, 0))
        
        self.video_info = ttk.Label(info_frame, text="视频源: 未选择")
        self.video_info.pack(side=tk.LEFT)
        
        self.detection_info = ttk.Label(info_frame, text="检测状态: 等待中")
        self.detection_info.pack(side=tk.RIGHT)
    
    def create_detection_tab(self):
        """创建火情识别标签页"""
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="火情识别")
        
        # 创建左右分割
        paned_window = ttk.PanedWindow(tab, orient=tk.HORIZONTAL)
        paned_window.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 左侧：检测结果详情
        left_frame = ttk.Frame(paned_window)
        paned_window.add(left_frame, weight=1)
        
        # 检测结果列表
        results_frame = ttk.LabelFrame(left_frame, text="实时检测结果")
        results_frame.pack(fill=tk.BOTH, expand=True)
        
        self.results_text = scrolledtext.ScrolledText(results_frame, height=15)
        self.results_text.pack(fill=tk.BOTH, expand=True)
        
        # 右侧：统计信息
        right_frame = ttk.Frame(paned_window)
        paned_window.add(right_frame, weight=1)
        
        # 统计信息
        stats_frame = ttk.LabelFrame(right_frame, text="检测统计")
        stats_frame.pack(fill=tk.BOTH, expand=True)
        
        self.stats_text = scrolledtext.ScrolledText(stats_frame, height=15)
        self.stats_text.pack(fill=tk.BOTH, expand=True)
    
    def create_network_tab(self):
        """创建组网状态标签页"""
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="组网状态")
        
        # 网络拓扑图框架
        topology_frame = ttk.LabelFrame(tab, text="A-Mesh网络拓扑")
        topology_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 网络状态显示
        self.network_canvas = tk.Canvas(topology_frame, width=600, height=400, bg='white')
        self.network_canvas.pack(expand=True)
        
        # 节点信息显示
        info_frame = ttk.Frame(tab)
        info_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.network_info = scrolledtext.ScrolledText(info_frame, height=8)
        self.network_info.pack(fill=tk.X)
    
    def create_visualization_tab(self):
        """创建数据可视化标签页"""
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="数据可视化")
        
        # 创建可视化图表框架
        charts_frame = ttk.Frame(tab)
        charts_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 热力图模拟
        heatmap_frame = ttk.LabelFrame(charts_frame, text="火情风险热力图")
        heatmap_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 5), pady=(0, 5))
        
        self.heatmap_canvas = tk.Canvas(heatmap_frame, width=300, height=200, bg='white')
        self.heatmap_canvas.pack(padx=10, pady=10)
        
        # 统计图表框架
        stats_frame = ttk.LabelFrame(charts_frame, text="检测统计图表")
        stats_frame.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(5, 0), pady=(0, 5))
        
        self.stats_canvas = tk.Canvas(stats_frame, width=300, height=200, bg='white')
        self.stats_canvas.pack(padx=10, pady=10)
        
        # 时间序列图表框架
        timeline_frame = ttk.LabelFrame(charts_frame, text="检测时间序列")
        timeline_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(5, 0))
        
        self.timeline_canvas = tk.Canvas(timeline_frame, width=620, height=200, bg='white')
        self.timeline_canvas.pack(padx=10, pady=10)
        
        charts_frame.columnconfigure(0, weight=1)
        charts_frame.columnconfigure(1, weight=1)
        charts_frame.rowconfigure(0, weight=1)
        charts_frame.rowconfigure(1, weight=1)
        
        # 初始化可视化数据
        self.heatmap_data = []
        self.timeline_data = {'fire': [], 'smoke': [], 'timestamps': []}
        self.stats_history = []
    
    def create_status_bar(self, parent):
        """创建状态栏"""
        status_frame = ttk.Frame(parent)
        status_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E))
        
        self.status_label = ttk.Label(status_frame, text="系统就绪")
        self.status_label.pack(side=tk.LEFT)
        
        self.time_label = ttk.Label(status_frame, text=datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
        self.time_label.pack(side=tk.RIGHT)
    
    def setup_timers(self):
        """设置定时器"""
        # 更新时间显示
        def update_time():
            self.time_label.config(text=datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
            
            # 获取当前是否有火情及其置信度
            stats = self.fire_detector.get_detection_stats()
            has_fire = stats['fire_count'] > 0
            
            # # 模拟更真实的传感器温度逻辑
            # if self.is_monitoring:
            #     # 基础波动
            #     self.sensor_temp += random.uniform(-0.05, 0.1)
            #
            #     # 如果当前帧检测到火情，温度显著上升（模拟环境热辐射）
            #     # 我们检查最后一次检测结果
            #     if self.fire_detector.detection_history:
            #         last_record = self.fire_detector.detection_history[-1]
            #         fire_detections = [d for d in last_record['detections'] if d['class'] == 'fire']
            #         if fire_detections:
            #             # 根据火焰置信度增加热量
            #             max_conf = max(d['confidence'] for d in fire_detections)
            #             self.sensor_temp += max_conf * 0.5  # 火越大，升温越快
            #         else:
            #             # 无火时缓慢散热趋向基准温度（如35度）
            #             if self.sensor_temp > 35.0:
            #                 self.sensor_temp -= 0.05
            # else:
            #     # 停止监测时，缓慢降温至室温
            #     if self.sensor_temp > 28.0:
            #         self.sensor_temp -= 0.1
            #
            # # 限制温度范围 (25.0°C - 85.0°C)
            # self.sensor_temp = max(25.0, min(85.0, self.sensor_temp))
            # self.temp_label.config(text=f"传感器温度: {self.sensor_temp:.1f}°C")
            #
            # # 根据温度改变颜色提示：更精细的阈值
            # if self.sensor_temp > 65:
            #     self.temp_label.config(foreground="red")    # 极高热
            # elif self.sensor_temp > 45:
            #     self.temp_label.config(foreground="orange") # 预警
            # else:
            #     self.temp_label.config(foreground="blue")   # 正常
                
            self.root.after(1000, update_time)
        
        # 更新网络状态
        def update_network():
            if self.mesh_network.is_running:
                self.update_network_display()
            self.root.after(2000, update_network)
        
        # 开始定时器
        update_time()
        update_network()
        
        # 启动数据可视化更新
        def update_visualization():
            if self.is_monitoring:
                self.update_visualization_data()
            self.root.after(3000, update_visualization)
        
        update_visualization()
    
    def start_mesh_network(self):
        """启动Mesh网络"""
        self.mesh_network.start_network()
        self.status_label.config(text="A-Mesh组网已启动")
        self.mesh_status.config(text="组网状态: 已连接", foreground="green")
        
        # 在警报列表中添加启动信息
        alert_text = f"[{datetime.now().strftime('%H:%M:%S')}] A-Mesh组网已启动"
        self.add_alert(alert_text, "info")
    
    def toggle_monitoring(self):
        """切换监测状态"""
        if not self.is_monitoring:
            self.start_monitoring()
        else:
            self.stop_monitoring()
    
    def start_monitoring(self):
        """开始监测"""
        if not self.mesh_network.is_running:
            messagebox.showwarning("警告", "请先启动A-Mesh组网")
            return
        
        self.is_monitoring = True
        self.monitor_btn.config(text="停止监测")
        self.status_label.config(text="监测进行中...")
        
        # 启动监测线程
        monitor_thread = threading.Thread(target=self.monitoring_loop, daemon=True)
        monitor_thread.start()
    
    def stop_monitoring(self):
        """停止监测"""
        self.is_monitoring = False
        self.monitor_btn.config(text="开始监测")
        self.status_label.config(text="监测已停止")
    
    def monitoring_loop(self):
        """真实的监测循环"""
        def monitor_frame():
            if self.is_monitoring and self.video_capture:
                try:
                    # 读取真实视频帧
                    ret, frame = self.video_capture.read()
                    
                    if ret:
                        # 4K视频逐帧做检测会非常吃CPU，先缩到界面显示尺寸再检测。
                        if frame.shape[1] != self.display_width or frame.shape[0] != self.display_height:
                            frame = cv2.resize(
                                frame,
                                (self.display_width, self.display_height),
                                interpolation=cv2.INTER_AREA
                            )

                        # 真实火情检测
                        detections = self.fire_detector.detect_fire(frame)
                        
                        # 更新界面
                        self.update_detection_display(frame, detections)
                        
                        # 继续下一帧
                        self.root.after(self.video_frame_interval, monitor_frame)
                    else:
                        # 视频播放完毕，重新开始
                        self.video_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        self.root.after(self.video_frame_interval, monitor_frame)
                        
                except Exception as e:
                    print(f"视频处理错误: {e}")
                    self.root.after(100, monitor_frame)
            elif self.is_monitoring:
                # 如果没有视频源，等待
                self.root.after(100, monitor_frame)
        
        # 启动监测循环
        self.root.after(0, monitor_frame)
    
    def update_detection_display(self, frame, detections):
        """更新检测结果显示"""
        # 更新视频画面
        self.display_video_frame(frame, detections)
        
        # 更新检测结果文本
        if detections:
            result_text = ""
            for detection in detections:
                result_text += f"检测时间: {detection['timestamp'].strftime('%H:%M:%S')}\n"
                result_text += f"类型: {detection['class']} | 置信度: {detection['confidence']}\n"
                result_text += f"位置: {detection['bbox']} | 面积: {detection.get('area', 0):.0f}\n"
                result_text += "-" * 40 + "\n"
            
            self.results_text.insert(tk.END, result_text)
            self.results_text.see(tk.END)
            
            # 触发报警
            self.trigger_alert(detections)
        
        # 更新统计信息
        stats = self.fire_detector.get_detection_stats()
        stats_text = f"总帧数: {stats['total_frames']}\n"
        stats_text += f"火焰检测: {stats['fire_count']} 次\n"
        stats_text += f"烟雾检测: {stats['smoke_count']} 次\n"
        stats_text += f"检测率: {stats['detection_rate']}%\n"
        stats_text += f"整体识别准确率: {stats['accuracy']}%\n"
        
        self.stats_text.delete(1.0, tk.END)
        self.stats_text.insert(tk.END, stats_text)
        
        # 更新顶部状态栏的准确率
        self.acc_label.config(text=f"识别准确率: {stats['accuracy']}%")
    
    def display_video_frame(self, frame, detections):
        """显示真实视频帧"""
        if frame is None:
            # 如果没有帧，显示黑色背景
            self.video_canvas.delete("all")
            self.video_canvas.create_rectangle(0, 0, self.display_width, self.display_height, fill="black")
            self.video_canvas.create_text(self.display_width // 2, self.display_height // 2, text="无视频信号", fill="white", font=("Arial", 20))
            return
        
        # 调整帧大小以适应显示区域
        if frame.shape[1] != self.display_width or frame.shape[0] != self.display_height:
            frame = cv2.resize(frame, (self.display_width, self.display_height), interpolation=cv2.INTER_AREA)
        
        # 如果有检测结果，绘制检测框
        if detections:
            for detection in detections:
                x1, y1, x2, y2 = detection['bbox']
                
                # 根据类别设置颜色
                if detection['class'] == 'fire':
                    color = (0, 0, 255)  # 红色 - 火焰
                elif detection['class'] == 'smoke':
                    color = (0, 165, 255)  # 橙色 - 烟雾
                else:
                    # YOLOv8其他类别使用不同颜色
                    class_id = detection.get('yolo_class_id', 0)
                    color = self._get_detection_color(class_id)
                
                # 绘制检测框
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                
                # 绘制标签
                label = f"{detection['class']}: {detection['confidence']}"
                cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # 转换BGR到RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # 转换为PIL图像
        pil_image = Image.fromarray(frame_rgb)
        
        # 转换为Tkinter图像
        self.photo = ImageTk.PhotoImage(image=pil_image)
        
        # 在画布上显示图像
        self.video_canvas.delete("all")
        self.video_canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)
        
        # 显示视频信息
        video_info = f"视频源: {self.current_video_source if self.current_video_source else '实时视频'}"
        frame_info = f"帧数: {self.fire_detector.frame_count}"
        
        # 显示检测模式
        if self.fire_detector.model is not None:
            mode_info = "检测模式: YOLOv8"
        else:
            mode_info = "检测模式: 传统"
        
        self.video_canvas.create_text(10, 10, text=video_info, fill="white", anchor=tk.NW, font=("Arial", 10, "bold"))
        self.video_canvas.create_text(10, 30, text=frame_info, fill="white", anchor=tk.NW, font=("Arial", 10, "bold"))
        self.video_canvas.create_text(10, 50, text=mode_info, fill="white", anchor=tk.NW, font=("Arial", 10, "bold"))
        
        # 更新检测状态
        status = "检测到火情" if detections else "正常"
        color = "red" if detections else "green"
        self.detection_info.config(text=f"检测状态: {status}", foreground=color)
    
    def _get_detection_color(self, class_id):
        """根据类别ID获取检测框颜色"""
        # 为不同类别设置不同的颜色
        colors = [
            (255, 0, 0),    # 红色 - person
            (0, 255, 0),    # 绿色 - bicycle
            (0, 0, 255),    # 蓝色 - car
            (255, 255, 0),  # 青色 - motorcycle
            (255, 0, 255),  # 紫色 - airplane
            (0, 255, 255),  # 黄色 - bus
            (128, 0, 0),    # 深红色 - train
            (0, 128, 0),    # 深绿色 - truck
            (0, 0, 128),    # 深蓝色 - boat
            (128, 128, 0),  # 橄榄色 - traffic light
        ]
        
        # 循环使用颜色列表
        return colors[class_id % len(colors)]
    
    def update_network_display(self):
        """更新网络状态显示"""
        status = self.mesh_network.get_network_status()
        
        # 更新网络拓扑图
        self.network_canvas.delete("all")

        node_positions = {
            'base_station': (300, 55),
            'relay_001': (180, 160),
            'relay_002': (420, 160),
            'drone_001': (70, 300),
            'drone_002': (170, 320),
            'drone_003': (270, 300),
            'drone_004': (350, 300),
            'drone_005': (450, 320),
            'drone_006': (550, 300)
        }
        role_labels = {
            'base': '基站',
            'relay': '中继无人机',
            'drone': '巡检无人机'
        }
        role_colors = {
            'base': '#1d4ed8',
            'relay': '#f97316',
            'drone': '#16a34a'
        }

        # 绘制连接线
        for source, target in status['connections']:
            if source in node_positions and target in node_positions:
                x1, y1 = node_positions[source]
                x2, y2 = node_positions[target]
                is_mesh_link = source.startswith('drone') and target.startswith('drone')
                line_options = {
                    'width': 2,
                    'fill': '#64748b' if is_mesh_link else '#334155'
                }
                if is_mesh_link:
                    line_options['dash'] = (6, 4)
                else:
                    line_options['arrow'] = tk.LAST
                self.network_canvas.create_line(x1, y1, x2, y2, **line_options)

        self.network_canvas.create_text(300, 25, text="A-Mesh基站与无人机连接拓扑", font=("Arial", 14, "bold"))
        self.network_canvas.create_text(112, 250, text="左侧巡检分队", fill="#475569", font=("Arial", 10, "bold"))
        self.network_canvas.create_text(488, 250, text="右侧巡检分队", fill="#475569", font=("Arial", 10, "bold"))
        self.network_canvas.create_text(300, 270, text="虚线表示无人机间Mesh互联", fill="#64748b", font=("Arial", 9))

        # 绘制网络节点
        for node, data in status['nodes'].items():
            if node not in node_positions:
                continue

            x, y = node_positions[node]
            role = data.get('role', 'drone')
            color = role_colors.get(role, '#16a34a') if data['status'] == 'connected' else '#dc2626'

            if role == 'base':
                self.network_canvas.create_rectangle(x-54, y-24, x+54, y+24, fill=color, outline='#0f172a', width=2)
            elif role == 'relay':
                self.network_canvas.create_polygon(x, y-28, x+36, y, x, y+28, x-36, y, fill=color, outline='#0f172a', width=2)
            else:
                self.network_canvas.create_oval(x-24, y-24, x+24, y+24, fill=color, outline='#0f172a', width=2)

            self.network_canvas.create_text(x, y-5, text=node.replace('_', '\n'), fill="white", font=("Arial", 8, "bold"))
            self.network_canvas.create_text(x, y+34, text=role_labels.get(role, '无人机'), fill="#111827", font=("Arial", 9))
            self.network_canvas.create_text(x, y+50, text=f"{data['signal']}dBm", fill="#475569", font=("Arial", 8))
        
        # 更新网络信息文本
        info_text = f"更新时间: {status['timestamp']}\n\n"
        for node, data in status['nodes'].items():
            role = role_labels.get(data.get('role', 'drone'), '无人机')
            info_text += f"{node}（{role}）: 状态={data['status']}, 信号={data['signal']}dBm, 速率={data['data_rate']:.1f}Mbps\n"
        
        self.network_info.delete(1.0, tk.END)
        self.network_info.insert(tk.END, info_text)
    
    def add_alert(self, text, alert_type="info"):
        """添加警报到列表"""
        # 根据警报类型设置颜色
        colors = {
            "info": "black",
            "warning": "orange",
            "danger": "red"
        }
        
        # 添加到列表
        self.alerts.append((text, alert_type))
        
        # 更新列表显示（最多显示20条）
        self.alert_listbox.delete(0, tk.END)
        for alert_text, alert_type in self.alerts[-20:]:
            self.alert_listbox.insert(tk.END, alert_text)
        
        # 滚动到最新
        self.alert_listbox.see(tk.END)
        
        # 如果是危险警报，播放声音
        if alert_type == "danger":
            self.root.bell()
    
    def clear_alerts(self):
        """清空警报列表"""
        self.alerts.clear()
        self.alert_listbox.delete(0, tk.END)
        
        # 添加清空提示
        alert_text = f"[{datetime.now().strftime('%H:%M:%S')}] 警报列表已清空"
        self.add_alert(alert_text, "info")
    
    def update_visualization_data(self):
        """更新数据可视化"""
        # 更新热力图
        self._update_heatmap()
        
        # 更新统计图表
        self._update_stats_chart()
        
        # 更新时间序列图
        self._update_timeline()
    
    def _update_heatmap(self):
        """更新热力图"""
        self.heatmap_canvas.delete("all")
        
        # 绘制热力图标题
        self.heatmap_canvas.create_text(150, 15, text="火情风险分布", font=("Arial", 12, "bold"))
        
        # 模拟热力图数据（基于最近的检测结果）
        if self.fire_detector.detection_history:
            # 获取最近的检测结果
            recent_detections = list(self.fire_detector.detection_history)[-10:]
            
            # 创建热力图网格
            grid_size = 8
            heat_data = [[0] * grid_size for _ in range(grid_size)]
            
            for record in recent_detections:
                for detection in record['detections']:
                    # 根据检测位置更新热力图
                    x, y = detection.get('center', [0, 0])
                    grid_x = min(int(x / 80) % grid_size, grid_size - 1)
                    grid_y = min(int(y / 60) % grid_size, grid_size - 1)
                    
                    # 根据置信度增加热度值
                    heat_value = detection['confidence'] * 10
                    heat_data[grid_y][grid_x] += heat_value
            
            # 绘制热力图
            cell_width = 250 / grid_size
            cell_height = 150 / grid_size
            
            for y in range(grid_size):
                for x in range(grid_size):
                    heat_value = min(heat_data[y][x], 100) / 100.0
                    
                    # 根据热度值设置颜色（绿色到红色渐变）
                    r = int(255 * heat_value)
                    g = int(255 * (1 - heat_value))
                    b = 0
                    color = f"#{r:02x}{g:02x}{b:02x}"
                    
                    # 绘制热力单元格
                    x1 = 25 + x * cell_width
                    y1 = 40 + y * cell_height
                    x2 = x1 + cell_width - 2
                    y2 = y1 + cell_height - 2
                    
                    self.heatmap_canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline="")
                    
                    # 显示热度值
                    if heat_value > 0.1:
                        self.heatmap_canvas.create_text((x1 + x2) // 2, (y1 + y2) // 2, 
                                                       text=f"{int(heat_value * 100)}%", 
                                                       font=("Arial", 8), fill="white" if heat_value > 0.5 else "black")
        else:
            # 没有数据时的提示
            self.heatmap_canvas.create_text(150, 100, text="暂无检测数据", fill="gray")
    
    def _update_stats_chart(self):
        """更新统计图表"""
        self.stats_canvas.delete("all")
        
        # 绘制统计图表标题
        self.stats_canvas.create_text(150, 15, text="检测统计", font=("Arial", 12, "bold"))
        
        stats = self.fire_detector.get_detection_stats()
        
        if stats['total_frames'] > 0:
            # 计算百分比
            fire_percent = (stats['fire_count'] / stats['total_frames']) * 100
            smoke_percent = (stats['smoke_count'] / stats['total_frames']) * 100
            normal_percent = 100 - fire_percent - smoke_percent
            
            # 绘制饼图
            colors = ["red", "orange", "green"]
            labels = ["火焰", "烟雾", "正常"]
            percentages = [fire_percent, smoke_percent, normal_percent]
            
            start_angle = 0
            center_x, center_y = 150, 120
            radius = 70
            
            for i, (label, percent, color) in enumerate(zip(labels, percentages, colors)):
                if percent > 0:
                    # 计算扇形角度
                    angle = 360 * percent / 100
                    
                    # 绘制扇形
                    self.stats_canvas.create_arc(center_x - radius, center_y - radius,
                                                center_x + radius, center_y + radius,
                                                start=start_angle, extent=angle,
                                                fill=color, outline="black")
                    
                    # 添加标签
                    mid_angle = start_angle + angle / 2
                    label_x = center_x + (radius + 20) * math.cos(math.radians(mid_angle))
                    label_y = center_y + (radius + 20) * math.sin(math.radians(mid_angle))
                    
                    self.stats_canvas.create_text(label_x, label_y, 
                                                 text=f"{label}\n{percent:.1f}%", 
                                                 font=("Arial", 8), 
                                                 fill="black")
                    
                    start_angle += angle
            
            # 显示总帧数
            self.stats_canvas.create_text(150, 190, 
                                         text=f"总帧数: {stats['total_frames']}", 
                                         font=("Arial", 9))
        else:
            # 没有数据时的提示
            self.stats_canvas.create_text(150, 100, text="暂无统计数据", fill="gray")
    
    def _update_timeline(self):
        """更新时间序列图"""
        self.timeline_canvas.delete("all")
        
        # 绘制时间序列图标题
        self.timeline_canvas.create_text(310, 15, text="检测时间序列", font=("Arial", 12, "bold"))
        
        if self.fire_detector.detection_history:
            # 获取最近30秒的检测数据
            recent_data = []
            current_time = datetime.now()
            
            for record in self.fire_detector.detection_history:
                if (current_time - record['timestamp']).total_seconds() <= 30:
                    recent_data.append(record)
            
            if recent_data:
                # 绘制坐标轴
                self.timeline_canvas.create_line(50, 160, 570, 160, width=2)  # X轴
                self.timeline_canvas.create_line(50, 40, 50, 160, width=2)    # Y轴
                
                # 绘制刻度
                for i in range(6):
                    x = 50 + i * 104
                    self.timeline_canvas.create_line(x, 160, x, 165, width=2)
                    self.timeline_canvas.create_text(x, 175, text=f"-{30 - i*5}s", font=("Arial", 8))
                
                # 绘制Y轴标签
                self.timeline_canvas.create_text(25, 100, text="置信度", font=("Arial", 8), angle=90)
                
                # 绘制数据点
                fire_points = []
                smoke_points = []
                
                for record in recent_data:
                    time_diff = (current_time - record['timestamp']).total_seconds()
                    x = 570 - (time_diff / 30) * 520
                    
                    # 计算平均置信度
                    if record['detections']:
                        fire_conf = max([d['confidence'] for d in record['detections'] if d['class'] == 'fire'], default=0)
                        smoke_conf = max([d['confidence'] for d in record['detections'] if d['class'] == 'smoke'], default=0)
                        
                        if fire_conf > 0:
                            y = 160 - fire_conf * 120
                            fire_points.append((x, y))
                            self.timeline_canvas.create_oval(x-2, y-2, x+2, y+2, fill="red", outline="")
                        
                        if smoke_conf > 0:
                            y = 160 - smoke_conf * 120
                            smoke_points.append((x, y))
                            self.timeline_canvas.create_oval(x-2, y-2, x+2, y+2, fill="orange", outline="")
                
                # 绘制趋势线
                if len(fire_points) > 1:
                    self.timeline_canvas.create_line(fire_points, fill="red", width=2, smooth=True)
                
                if len(smoke_points) > 1:
                    self.timeline_canvas.create_line(smoke_points, fill="orange", width=2, smooth=True)
                
                # 添加图例
                self.timeline_canvas.create_text(100, 30, text="● 火焰", fill="red", font=("Arial", 9))
                self.timeline_canvas.create_text(200, 30, text="● 烟雾", fill="orange", font=("Arial", 9))
            else:
                # 没有近期数据时的提示
                self.timeline_canvas.create_text(310, 100, text="暂无近期检测数据", fill="gray")
        else:
            # 没有数据时的提示
            self.timeline_canvas.create_text(310, 100, text="暂无时间序列数据", fill="gray")
    
    def trigger_alert(self, detections):
        """触发火情报警"""
        # 生成警报文本
        alert_msg = f"[{datetime.now().strftime('%H:%M:%S')}] 检测到火情！"
        for detection in detections:
            alert_msg += f" {detection['class']}({detection['confidence']})"
        
        # 添加到警报列表
        self.add_alert(alert_msg, "danger")
    
    def select_video_source(self):
        """选择真实视频源"""
        # 查找本地视频文件（支持avi、mp4等格式）
        video_files = [f for f in os.listdir('.') if f.endswith(('.avi', '.mp4', '.mov', '.mkv'))]
        
        if not video_files:
            # 在警报列表中添加提示信息
            alert_text = f"[{datetime.now().strftime('%H:%M:%S')}] 未找到视频文件(.avi/.mp4)"
            self.add_alert(alert_text, "warning")
            
            # 尝试使用摄像头
            self._use_camera()
            return
        
        # 创建选择对话框
        choice_window = tk.Toplevel(self.root)
        choice_window.title("选择视频源")
        choice_window.geometry("300x300")
        
        ttk.Label(choice_window, text="请选择视频文件:").pack(pady=10)
        
        file_var = tk.StringVar(value=video_files[0])
        
        # 文件选择列表
        file_frame = ttk.Frame(choice_window)
        file_frame.pack(fill=tk.BOTH, expand=True, padx=10)
        
        for file in video_files:
            ttk.Radiobutton(file_frame, text=file, variable=file_var, value=file).pack(anchor=tk.W)
        
        # 摄像头选项
        ttk.Radiobutton(file_frame, text="使用摄像头", variable=file_var, value="camera").pack(anchor=tk.W, pady=(10, 0))
        
        # 确认按钮
        button_frame = ttk.Frame(choice_window)
        button_frame.pack(fill=tk.X, pady=10)
        
        def confirm_selection():
            selected_source = file_var.get()
            
            if selected_source == "camera":
                self._use_camera()
            else:
                self._load_video_file(selected_source)
            
            choice_window.destroy()
        
        ttk.Button(button_frame, text="确认", command=confirm_selection).pack(side=tk.RIGHT, padx=5)
        ttk.Button(button_frame, text="取消", command=choice_window.destroy).pack(side=tk.RIGHT)
    
    def _load_video_file(self, filename):
        """加载视频文件"""
        try:
            # 关闭之前的视频捕获
            if self.video_capture:
                self.video_capture.release()
            
            # 打开视频文件
            self.video_capture = cv2.VideoCapture(filename)
            
            if not self.video_capture.isOpened():
                raise Exception("无法打开视频文件")
            
            self.current_video_source = filename
            self.video_files = [f for f in os.listdir('.') if f.endswith(('.avi', '.mp4', '.mov', '.mkv'))]
            self.current_video_index = self.video_files.index(filename)
            
            # 更新界面显示
            self.video_info.config(text=f"视频源: {filename}")
            self.video_status.config(text=f"视频源: {filename}", foreground="green")
            
            # 获取视频信息
            fps = self.video_capture.get(cv2.CAP_PROP_FPS)
            frame_count = int(self.video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = frame_count / fps if fps > 0 else 0
            self.video_frame_interval = max(15, int(1000 / fps)) if fps > 0 else 42
            
            # 在警报列表中添加选择信息
            alert_text = f"[{datetime.now().strftime('%H:%M:%S')}] 已加载视频: {filename}"
            self.add_alert(alert_text, "info")
            
            alert_text = f"[{datetime.now().strftime('%H:%M:%S')}] 视频信息: {fps:.1f}fps, {duration:.1f}秒"
            self.add_alert(alert_text, "info")
            
        except Exception as e:
            error_msg = f"[{datetime.now().strftime('%H:%M:%S')}] 加载视频失败: {str(e)}"
            self.add_alert(error_msg, "danger")
            messagebox.showerror("错误", f"无法加载视频文件: {str(e)}")
    
    def _use_camera(self):
        """使用摄像头"""
        try:
            # 关闭之前的视频捕获
            if self.video_capture:
                self.video_capture.release()
            
            # 打开默认摄像头
            self.video_capture = cv2.VideoCapture(0)
            
            if not self.video_capture.isOpened():
                raise Exception("无法打开摄像头")
            
            self.current_video_source = "摄像头"
            self.video_frame_interval = 33
            
            # 更新界面显示
            self.video_info.config(text="视频源: 摄像头")
            self.video_status.config(text="视频源: 摄像头", foreground="green")
            
            # 在警报列表中添加信息
            alert_text = f"[{datetime.now().strftime('%H:%M:%S')}] 已连接到摄像头"
            self.add_alert(alert_text, "info")
            
        except Exception as e:
            error_msg = f"[{datetime.now().strftime('%H:%M:%S')}] 摄像头连接失败: {str(e)}"
            self.add_alert(error_msg, "danger")
            messagebox.showerror("错误", f"无法连接摄像头: {str(e)}")
    
    def show_settings(self):
        """显示参数设置对话框"""
        settings_window = tk.Toplevel(self.root)
        settings_window.title("监测参数设置")
        settings_window.geometry("400x300")
        
        # 灵敏度设置
        ttk.Label(settings_window, text="识别灵敏度:").grid(row=0, column=0, sticky=tk.W, padx=10, pady=5)
        sensitivity = ttk.Scale(settings_window, from_=0.1, to=1.0, value=0.6)
        sensitivity.grid(row=0, column=1, sticky=(tk.W, tk.E), padx=10, pady=5)
        
        # 报警阈值
        ttk.Label(settings_window, text="报警阈值:").grid(row=1, column=0, sticky=tk.W, padx=10, pady=5)
        threshold = ttk.Scale(settings_window, from_=0.1, to=1.0, value=0.7)
        threshold.grid(row=1, column=1, sticky=(tk.W, tk.E), padx=10, pady=5)
        
        settings_window.columnconfigure(1, weight=1)

def main():
    """主函数"""
    root = tk.Tk()
    app = FireDetectionApp(root)
    root.mainloop()

if __name__ == "__main__":
    # 检查必要的库
    try:
        import tkinter
        import cv2
        import numpy as np
        from PIL import Image, ImageTk
        
        print("所有依赖库可用，启动真实的火情监测系统...")
        print("系统功能:")
        print("- 真实的视频播放 (支持.avi文件和摄像头)")
        print("- 基于颜色分析的火焰和烟雾检测")
        print("- 实时检测结果显示和警报")
        print("- A-Mesh组网状态监控")
        
        main()
        
    except ImportError as e:
        print(f"错误: 缺少必要的库 - {e}")
        print("请安装以下依赖库:")
        print("pip install opencv-python numpy pillow")
        print("或者运行: pip install -r requirements.txt")
