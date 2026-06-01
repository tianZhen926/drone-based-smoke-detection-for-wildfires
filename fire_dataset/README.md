# YOLO火焰检测模型训练指南

## 数据集说明

数据集位于 `fire_dataset` 文件夹中：

- **fire_images/**: 143 张火焰图片
- **non_fire_images/**: 143 张非火焰图片
- **data.yaml**: YOLO数据集配置文件

## 使用步骤

### 1. 准备环境

确保已安装所有依赖：

```bash
pip install -r requirements.txt
```

### 2. 训练模型

运行训练脚本：

```bash
python train_fire_yolo.py
```

这个脚本会：
1. 自动将图片转换为YOLO格式
2. 将数据集划分为训练集（80%）和验证集（20%）
3. 训练YOLOv8n模型（轻量级，适合实时检测）
4. 保存最佳模型到 `runs/train/fire_detector/weights/best.pt`

**训练参数：**
- 模型：YOLOv8n
- 类别：fire (0), non_fire (1)
- 训练轮数：100 epochs
- 图像大小：640x640
- 批次大小：16
- 早停耐心值：20 epochs

### 3. 验证模型

训练完成后，会自动在验证集上测试模型性能，输出：
- mAP50: 在IoU=0.5时的平均精度
- mAP50-95: 在IoU=0.5-0.95时的平均精度
- 精确率（Precision）
- 召回率（Recall）

### 4. 测试模型

使用测试脚本在视频上测试训练好的模型：

```bash
python test_fire_model.py
```

这个脚本会：
1. 加载训练好的模型（`runs/train/fire_detector/weights/best.pt`）
2. 在avi/mp4视频上进行实时检测
3. 显示检测结果和统计信息
4. 保存检测结果到 `runs/detect/fire_test_output/`

**检测可视化：**
- 🔴 红色框：检测到火焰
- 🟢 绿色框：检测到非火焰
- 每个框显示类别和置信度

## 模型文件

训练完成后，您会得到以下模型文件：

- **runs/train/fire_detector/weights/best.pt**: 最佳模型（在验证集上表现最好）
- **runs/train/fire_detector/weights/last.pt**: 最后一个epoch的模型
- **runs/train/fire_detector/weights/epoch*.pt**: 每个epoch的检查点

## 在视觉检测系统中使用

训练完成后，修改 `visual_fire_detection.py` 使用训练好的模型：

```python
# 在 RealFireDetector.__init__() 中修改
self.model = YOLO('runs/train/fire_detector/weights/best.pt')
```

或者更简单的方法，将训练好的模型复制为 `yolov8n.pt`：

```bash
cp runs/train/fire_detector/weights/best.pt yolov8n.pt
```

然后直接运行：

```bash
python visual_fire_detection.py
```

## 性能优化建议

### 如果检测准确率不够高：

1. **增加训练轮数**：在 `train_fire_yolo.py` 中修改 `epochs=100` 为更大的值（如 200）
2. **使用更大的模型**：将 `YOLO('yolov8n.pt')` 改为 `YOLO('yolov8s.pt')` 或 `YOLO('yolov8m.pt')`
   - yolov8n: 最小、最快，适合实时
   - yolov8s: 小型，平衡速度和精度
   - yolov8m: 中型，更高精度

### 如果检测速度不够快：

1. **减小图像大小**：将 `imgsz=640` 改为 `imgsz=416`
2. **使用更小的模型**：确保使用 `yolov8n.pt`

## 训练监控

训练过程中，YOLO会自动：
1. 在 `runs/train/fire_detector/` 生成训练日志
2. 绘制损失曲线、精度曲线等图表
3. 保存验证结果的混淆矩阵

可以通过以下方式查看训练进度：
- 查看终端输出的训练日志
- 查看 `runs/train/fire_detector/results.csv` 中的详细指标
- 使用 TensorBoard（如果配置）：

```bash
tensorboard --logdir runs/train/fire_detector
```

## 故障排除

### 问题1: CUDA内存不足

如果遇到 "CUDA out of memory" 错误：

**解决方案：**
- 减小批次大小：将 `batch=16` 改为 `batch=8` 或 `batch=4`
- 减小图像大小：将 `imgsz=640` 改为 `imgsz=416`
- 使用CPU训练：将 `device='0'` 改为 `device='cpu'`

### 问题2: 模型未收敛

如果损失不下降或准确率很低：

**解决方案：**
- 增加训练轮数（epochs）
- 检查数据集标注是否正确
- 尝试不同的学习率
- 增加数据增强

### 问题3: 检测效果不好

如果训练好的模型检测效果不理想：

**解决方案：**
- 收集更多训练数据
- 确保训练数据覆盖各种场景（不同光照、距离、火焰大小）
- 调整置信度阈值（在测试时使用 `conf=0.3` 或更低）
- 使用更大的模型（yolov8s 或 yolov8m）

## 预期训练时间

在GPU上的训练时间（参考）：
- YOLOv8n, 100 epochs, 286张图片: 约30-60分钟
- YOLOv8s, 100 epochs: 约60-120分钟
- YOLOv8m, 100 epochs: 约2-4小时

*实际时间取决于GPU性能和系统配置*

## 许可证

本训练脚本使用 Ultralytics YOLOv8，遵循 AGPL-3.0 许可证。

## 参考资料

- YOLOv8官方文档: https://docs.ultralytics.com/
- Ultralytics GitHub: https://github.com/ultralytics/ultralytics
- 数据集格式: https://docs.ultralytics.com/yolov5/tutorials/custom_dataset
