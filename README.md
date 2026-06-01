# Drone-Based Smoke Detection for Wildfires

基于无人机巡检场景的火焰/烟雾检测演示系统，包含视频监控界面、火情识别、报警列表、A-Mesh 组网拓扑仿真和数据可视化页面。

## 功能

- 支持本地 `.avi` / `.mp4` 视频源和摄像头输入
- 基于 OpenCV 的火焰与烟雾识别
- 对 4K 航拍视频自动降采样到显示尺寸后检测，降低卡顿
- A-Mesh 基站、中继无人机、巡检无人机拓扑仿真
- 火情告警、检测统计、风险热力图和时间序列展示

## 运行

```bash
pip install -r requirements.txt
python visual_fire_detection.py
```

启动后按顺序操作：

1. 点击「启动A-Mesh组网」
2. 点击「选择视频源」
3. 点击「开始监测」

## 数据集来源

训练数据来自 Kaggle FIRE Dataset：

https://www.kaggle.com/datasets/phylake1337/fire-dataset

该数据集包含 `fire_images` 和 `non_fire_images` 两类图片。由于原始数据集体积较大，仓库中仅保留 `fire_dataset/data.yaml` 和说明文件；完整图片数据请从 Kaggle 下载后放入 `fire_dataset/`。

## 视频素材

仓库保留了小体积示例视频，例如 `controlled1.avi`、`forest1.avi`、`forest5.avi`。4K 航拍火灾视频体积较大，未纳入 Git，可自行下载后放在项目根目录，程序会在「选择视频源」中自动识别。

## 说明

A-Mesh 组网模块是软件仿真，用于展示基站、中继无人机和巡检无人机之间的拓扑关系。当前项目未接入真实无人机硬件或无线自组网设备。
