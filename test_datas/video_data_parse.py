import cv2
import argparse
import numpy as np
import time
from pathlib import Path
from datetime import datetime
import threading


def create_video_capture(camera_ip, camera_port=554, username='admin', password='a1234567', 
                        stream_path='stream', timeout=10):
    """
    创建并连接到IP摄像头（RTSP协议，支持认证）。
    参数：
        camera_ip: 摄像头设备IP (如 '192.168.1.158')
        camera_port: 摄像头RTSP端口 (默认554)
        username: RTSP认证用户名 (默认'admin')
        password: RTSP认证密码 (默认'a1234567')
        stream_path: 流路径 (如 'stream', 'stream=h264', 等)
        timeout: 连接超时时间（秒）
    返回：(cv2.VideoCapture 对象, 使用的URL字符串)
    """
    # 构造RTSP URLs（支持带认证）
    urls = [
        f'rtsp://{username}:{password}@{camera_ip}:{camera_port}/{stream_path}',
        f'rtsp://{username}:{password}@{camera_ip}:{camera_port}/stream',
        f'rtsp://{username}:{password}@{camera_ip}:{camera_port}/streaming/channels/1',
        f'rtsp://{username}:{password}@{camera_ip}/stream',
        f'rtsp://{camera_ip}:{camera_port}/{stream_path}',
        f'rtsp://{camera_ip}:{camera_port}/stream',
        f'rtsp://{camera_ip}:{camera_port}/streaming/channels/1',
    ]
    
    cap = None
    for url in urls:
        try:
            # 隐藏日志中的密码
            display_url = url.replace(password, '****')
            print(f"[尝试连接] {display_url}")
            
            cap = cv2.VideoCapture(url)
            # 设置缓冲区大小和基本参数
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            # 尝试读取一帧来验证连接
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                print(f"[成功连接] {display_url}")
                print(f"[连接信息] 获取帧成功，FPS: {fps}")
                return cap, url
            else:
                cap.release()
                print(f"[连接失败] 无法读取帧")
        except Exception as e:
            display_url = url.replace(password, '****')
            print(f"[连接失败] {display_url}: {e}")
            if cap:
                cap.release()
    
    # 如果RTSP都失败，尝试本地摄像头
    print("[尝试连接] 本地摄像头 (index=0)")
    try:
        cap = cv2.VideoCapture(0)
        ret, frame = cap.read()
        if ret:
            print("[成功连接] 本地摄像头")
            return cap, "local:0"
    except Exception as e:
        print(f"[本地摄像头失败] {e}")
    
    raise RuntimeError(f"无法连接到摄像头 {camera_ip}:{camera_port}，请检查IP地址、端口、用户名和密码")


def save_video_frame(frame, save_dir, prefix='video', frame_count=0):
    """
    保存单个视频帧为图像文件。
    返回保存的文件路径。
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f'{prefix}_{timestamp}_frame{frame_count:06d}.png'
    filepath = save_dir / filename
    
    try:
        cv2.imwrite(str(filepath), frame)
        return filepath
    except Exception as e:
        print(f"[错误] 保存图像失败 {filepath}: {e}")
        return None


def save_video_writer(cap, save_dir, output_filename='output.mp4', fps=30.0, codec='mp4v'):
    """
    创建VideoWriter对象用于保存视频文件。
    """
    ret, frame = cap.read()
    if not ret or frame is None:
        raise RuntimeError("无法从摄像头获取帧")
    
    height, width = frame.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*codec)
    
    filepath = save_dir / output_filename
    writer = cv2.VideoWriter(
        str(filepath),
        fourcc,
        fps,
        (width, height)
    )
    
    if not writer.isOpened():
        raise RuntimeError(f"无法创建视频写入器: {filepath}")
    
    return writer, filepath


def process_frame(frame, resize_width=None):
    """
    处理视频帧（可选的resize等操作）。
    """
    if resize_width and frame.shape[1] != resize_width:
        ratio = resize_width / frame.shape[1]
        new_height = int(frame.shape[0] * ratio)
        frame = cv2.resize(frame, (resize_width, new_height))
    return frame


def main_loop(
    camera_ip='192.168.1.158',
    camera_port=554,
    username='admin',
    password='a1234567',
    stream_path='stream',
    local_bind_ip='192.168.1.157',
    save_interval=3.0,
    save_mode='frames',  # 'frames' 或 'video'
    output_format='mp4',
    resize_width=None,
    debug=False,
):
    """
    主循环：连接摄像头，读取视频流，保存数据。
    
    参数：
        camera_ip: 摄像头设备IP
        camera_port: 摄像头RTSP端口
        username: RTSP认证用户名
        password: RTSP认证密码
        stream_path: 摄像头流路径
        local_bind_ip: 本地绑定IP (仅用于日志)
        save_interval: 保存间隔时间（秒）
        save_mode: 保存模式 ('frames' 保存为图像, 'video' 保存为视频文件)
        output_format: 输出格式 ('mp4', 'avi', 等)
        resize_width: 可选的resize宽度
        debug: 调试模式
    """
    
    # 创建保存目录
    save_dir = Path(__file__).resolve().parent / 'video_data'
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"[配置] 本地IP: {local_bind_ip}")
    print(f"[配置] 摄像头IP: {camera_ip}:{camera_port}")
    print(f"[配置] 摄像头用户名: {username}")
    print(f"[配置] 保存目录: {save_dir}")
    print(f"[配置] 保存模式: {save_mode}")
    print(f"[配置] 保存间隔: {save_interval}秒")
    
    # 连接摄像头
    try:
        cap, stream_url = create_video_capture(camera_ip, camera_port, username, password, stream_path)
    except RuntimeError as e:
        print(f"[错误] {e}")
        return
    
    # 获取视频属性
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[视频信息] 分辨率: {width}x{height}, FPS: {fps}")
    
    # 初始化写入器（如果为video模式）
    writer = None
    current_video_file = None
    if save_mode == 'video':
        try:
            video_name = f"video_{datetime.now().strftime('%Y%m%d_%H%M%S')}.{output_format}"
            writer, current_video_file = save_video_writer(cap, save_dir, video_name, fps)
            print(f"[视频文件] 创建: {current_video_file}")
        except RuntimeError as e:
            print(f"[错误] {e}")
            cap.release()
            return
    
    frame_count = 0
    saved_count = 0
    last_save_time = time.time()
    last_stat_time = time.time()
    total_frames_read = 0
    
    try:
        while True:
            ret, frame = cap.read()
            
            if not ret or frame is None:
                print("[错误] 无法读取帧，摄像头可能已断开连接")
                break
            
            total_frames_read += 1
            frame_count += 1
            
            # 处理帧
            frame = process_frame(frame, resize_width)
            
            # 检查是否需要保存
            current_time = time.time()
            if current_time - last_save_time >= save_interval:
                if save_mode == 'frames':
                    # 保存为图像文件
                    filepath = save_frame(frame, save_dir, 'video', frame_count)
                    if filepath:
                        saved_count += 1
                        print(f"[已保存] 帧{frame_count}: {filepath.name}")
                elif save_mode == 'video':
                    # 保存到视频文件
                    if writer:
                        writer.write(frame)
                        saved_count += 1
                        print(f"[已保存] 帧{frame_count} 到视频文件")
                
                last_save_time = current_time
            
            # 定期输出统计信息
            if current_time - last_stat_time >= 10.0:
                print(f"[统计] 已读取帧: {total_frames_read}, 已保存: {saved_count}")
                last_stat_time = current_time
            
            if debug and frame_count % 30 == 0:
                print(f"[调试] 处理帧 {frame_count}")
    
    except KeyboardInterrupt:
        print("\n[中断] 用户中断操作")
    except Exception as e:
        print(f"[错误] 处理过程中出错: {e}")
    finally:
        # 清理资源
        cap.release()
        if writer:
            writer.release()
            print(f"[完成] 视频文件已关闭: {current_video_file}")
        print(f"[统计] 总共读取帧: {total_frames_read}, 总共保存: {saved_count}")
        print("[关闭] 程序退出")


def save_frame(frame, save_dir, prefix='video', frame_count=0):
    """
    保存单个视频帧为图像文件。
    返回保存的文件路径。
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f'{prefix}_{timestamp}_frame{frame_count:06d}.png'
    filepath = save_dir / filename
    
    try:
        cv2.imwrite(str(filepath), frame)
        return filepath
    except Exception as e:
        print(f"[错误] 保存图像失败 {filepath}: {e}")
        return None



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='RTSP摄像头视频获取和保存工具')
    
    # 摄像头连接参数
    parser.add_argument(
        '--camera-ip',
        default='192.168.1.158',
        help='摄像头设备IP地址 (默认: 192.168.1.158)'
    )
    parser.add_argument(
        '--camera-port',
        type=int,
        default=554,
        help='摄像头RTSP端口 (默认: 554)'
    )
    parser.add_argument(
        '--username',
        default='admin',
        help='RTSP认证用户名 (默认: admin)'
    )
    parser.add_argument(
        '--password',
        default='a1234567',
        help='RTSP认证密码 (默认: a1234567)'
    )
    parser.add_argument(
        '--stream-path',
        default='stream',
        help='摄像头视频流路径 (默认: stream)'
    )
    
    # 本地配置
    parser.add_argument(
        '--local-ip',
        default='192.168.1.157',
        help='本地机器IP地址 (默认: 192.168.1.157)'
    )
    
    # 保存配置
    parser.add_argument(
        '--save-interval',
        type=float,
        default=3.0,
        help='保存数据的时间间隔（秒） (默认: 3.0)'
    )
    parser.add_argument(
        '--save-mode',
        choices=['frames', 'video'],
        default='frames',
        help='保存模式: frames=保存为图像, video=保存为视频文件 (默认: frames)'
    )
    parser.add_argument(
        '--output-format',
        choices=['mp4', 'avi', 'mov'],
        default='mp4',
        help='视频输出格式 (默认: mp4)'
    )
    parser.add_argument(
        '--resize-width',
        type=int,
        default=None,
        help='可选的帧宽度缩放（像素）'
    )
    
    # 调试选项
    parser.add_argument(
        '--debug',
        action='store_true',
        help='启用调试模式'
    )
    
    args = parser.parse_args()
    
    main_loop(
        camera_ip=args.camera_ip,
        camera_port=args.camera_port,
        username=args.username,
        password=args.password,
        stream_path=args.stream_path,
        local_bind_ip=args.local_ip,
        save_interval=args.save_interval,
        save_mode=args.save_mode,
        output_format=args.output_format,
        resize_width=args.resize_width,
        debug=args.debug,
    )