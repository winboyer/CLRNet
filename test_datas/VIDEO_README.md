# RTSP摄像头视频获取和保存工具

## 功能说明

本程序可在本地机器（IP: 192.168.1.157）上实现以下功能：
- 从局域网RTSP摄像头设备（IP: 192.168.1.158, 端口554）获取实时视频流
- 支持用户认证（用户名/密码）
- 自动RTSP协议检测和多流路径尝试
- **两种保存模式**：
  - `frames` 模式：将视频帧保存为独立的PNG图像文件
  - `video` 模式：将视频流保存为MP4/AVI/MOV视频文件
- 可配置的保存间隔时间（默认3秒）
- 完整的错误处理和日志输出
- 日志输出中自动隐藏密码信息

## 环境要求

- Python 3.6+
- OpenCV (opencv-python)
- 摄像头与主机在同一局域网内
- 摄像头需支持RTSP协议

## 使用方法

### 基础用法（使用默认参数）

使用默认的摄像头IP、用户名和密码（192.168.1.158:554, admin/a1234567），3秒间隔保存视频帧：

```bash
python video_data_parse.py
```

### 自定义参数

#### 1. 保存模式为图像文件（默认）

```bash
python video_data_parse.py \
    --camera-ip 192.168.1.158 \
    --camera-port 554 \
    --username admin \
    --password a1234567 \
    --stream-path stream \
    --local-ip 192.168.1.157 \
    --save-interval 3.0 \
    --save-mode frames
```

#### 2. 保存模式为视频文件

```bash
python video_data_parse.py \
    --save-mode video \
    --output-format mp4 \
    --save-interval 3.0
```

#### 3. 修改摄像头认证信息

```bash
python video_data_parse.py \
    --username your_username \
    --password your_password
```

#### 4. 启用调试模式

```bash
python video_data_parse.py --debug
```

#### 5. 调整视频分辨率（缩放）

```bash
python video_data_parse.py \
    --save-mode frames \
    --resize-width 640
```

## 命令行参数详解

### 摄像头连接参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--camera-ip` | 192.168.1.158 | 摄像头设备IP地址 |
| `--camera-port` | 554 | 摄像头RTSP端口（标准RTSP端口） |
| `--username` | admin | RTSP认证用户名 |
| `--password` | a1234567 | RTSP认证密码 |
| `--stream-path` | stream | 摄像头视频流路径 |

### 本地配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--local-ip` | 192.168.1.157 | 本地机器IP地址（用于日志） |

### 保存配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--save-interval` | 3.0 | 保存数据的时间间隔（秒） |
| `--save-mode` | frames | 保存模式：frames 或 video |
| `--output-format` | mp4 | 视频格式：mp4、avi、mov |
| `--resize-width` | None | 可选的帧宽度缩放（像素） |

### 其他选项

| 参数 | 说明 |
|------|------|
| `--debug` | 启用详细的调试输出 |

## 输出文件结构

程序运行时会在脚本同目录下创建 `video_data` 文件夹：

```
test_datas/
├── video_data_parse.py
└── video_data/
    ├── video_20260507_143022_frame000001.png  (frames 模式)
    ├── video_20260507_143025_frame000010.png
    ├── ...
    └── video_20260507_143000.mp4              (video 模式)
```

## RTSP流URL格式

程序会自动尝试以下常见的RTSP URL格式：

1. `rtsp://[username]:[password]@[ip]:[port]/[stream_path]`
2. `rtsp://[username]:[password]@[ip]:[port]/stream`
3. `rtsp://[username]:[password]@[ip]:[port]/streaming/channels/1`
4. `rtsp://[username]:[password]@[ip]/stream`
5. `rtsp://[ip]:[port]/[stream_path]` (无认证)
6. `rtsp://[ip]:[port]/stream` (无认证)
7. `rtsp://[ip]:[port]/streaming/channels/1` (无认证)

## 摄像头连接故障排除

### 常见问题

**问题：无法连接到摄像头**

解决方案：
- 检查摄像头IP地址是否正确
- 确认用户名和密码是否正确
- 确认主机和摄像头在同一局域网
- 尝试 `ping 192.168.1.158` 测试连接
- 修改 `--stream-path` 参数（如 `stream=h264`, `streaming/channels/1` 等）
- 查看摄像头的文档获取正确的RTSP流路径

**问题：连接超时或卡在"尝试连接"阶段**

解决方案：
- 检查防火墙设置，确保允许554端口（RTSP）
- 确认摄像头RTSP服务已启动
- 尝试使用 `telnet 192.168.1.158 554` 测试连接
- 如果摄像头使用非标准端口，修改 `--camera-port` 参数

**问题：认证失败**

解决方案：
- 确认用户名和密码是否正确
- 某些摄像头可能需要特殊格式的认证，尝试不带认证重新连接
- 查看摄像头的管理界面确认RTSP启用状态

**问题：获取了连接但无法读取帧**

解决方案：
- 尝试修改 `--stream-path` 参数
- 检查摄像头是否被其他程序占用
- 增加网络超时时间

## 日志输出示例

```
[配置] 本地IP: 192.168.1.157
[配置] 摄像头IP: 192.168.1.158:554
[配置] 摄像头用户名: admin
[配置] 保存目录: /path/to/test_datas/video_data
[配置] 保存模式: frames
[配置] 保存间隔: 3.0秒
[尝试连接] rtsp://admin:****@192.168.1.158:554/stream
[尝试连接] rtsp://admin:****@192.168.1.158:554/streaming/channels/1
[成功连接] rtsp://admin:****@192.168.1.158:554/stream
[连接信息] 获取帧成功，FPS: 30.0
[视频信息] 分辨率: 1920x1080, FPS: 30.0
[已保存] 帧1: video_20260507_143022_frame000001.png
[统计] 已读取帧: 30, 已保存: 10
```

注意：日志中密码显示为 `****` 以保护安全信息。

## 性能优化建议

1. **减少分辨率**：使用 `--resize-width` 参数降低分辨率，提高保存速度
2. **增加保存间隔**：使用 `--save-interval 5.0` 或更大的值，减少IO操作
3. **视频模式**：对于长时间录制，使用 `--save-mode video` 比 frames 模式更高效

## 停止程序

按 `Ctrl+C` 优雅地停止程序，所有资源将被正确释放。

## 安全建议

- 避免在脚本中硬编码密码（使用命令行参数或环境变量）
- 程序已在日志输出中隐藏密码信息
- 定期更改摄像头认证密码

## 扩展功能建议

- 添加帧处理器（目标检测、人脸识别等）
- 支持多摄像头同时录制
- 实时视频流显示
- 云存储集成
- 视频压缩和码率控制
- HTTPS/SRTP加密连接支持
