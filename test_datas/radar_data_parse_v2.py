import socket
import struct
import argparse
import numpy as np
import matplotlib.pyplot as plt
import threading
import time
from pathlib import Path

theta = 34.0 / 180 * np.pi

def create_udp_listener(bind_ip='0.0.0.0', port=1234, timeout=2):
    """
    创建并绑定UDP监听socket。若绑定失败且非0.0.0.0，则回退到0.0.0.0。
    返回 (socket, 实际绑定IP)
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind((bind_ip, port))
        active_bind_ip = bind_ip
    except OSError as e:
        if bind_ip != '0.0.0.0' and getattr(e, 'errno', None) == 99:
            print(f"Bind {bind_ip}:{port} failed ({e}), fallback to 0.0.0.0:{port}")
            sock.bind(('0.0.0.0', port))
            active_bind_ip = '0.0.0.0'
        else:
            sock.close()
            raise
    sock.settimeout(timeout)
    return sock, active_bind_ip


def receive_can_data(
    sock,
    buffer_size=4096,
    timeout=2,
    allowed_source_ip='192.168.1.7',
    allowed_source_port=None,
    debug=False,
):
    """
    持续监听UDP端口，接收CAN转发的ARS408数据。
    返回收到的原始数据字节流。
    """
    sock.settimeout(timeout)
    try:
        deadline = time.time() + timeout
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                print("Socket timeout, no allowed-source data received.")
                return b''
            sock.settimeout(remaining)
            data, addr = sock.recvfrom(buffer_size)
            src_ip, src_port = addr[0], addr[1]
            if allowed_source_ip and src_ip != allowed_source_ip:
                if debug:
                    print(f"Ignored {len(data)} bytes from {addr}, allowed source IP is {allowed_source_ip}")
                continue
            if allowed_source_port is not None and src_port != allowed_source_port:
                if debug:
                    print(f"Ignored {len(data)} bytes from {addr}, allowed source port is {allowed_source_port}")
                continue
            if debug:
                print(f"Accepted {len(data)} bytes from {addr}")
            return data, addr
    except socket.timeout:
        return b'', None

def parse_ars408_multi_can_frames(raw_data, rcs_threshold=-20):
    """
    解析ARS408多路CAN帧，区分左右中三路雷达，提取目标属性并做坐标变换。
    返回dict: {0: [左], 1: [中], 2: [右]}，每项为目标列表[id, x, y]
    """
    frame_size = 16
    num_frames = len(raw_data) // frame_size
    caches = {0: [], 1: [], 2: []}  # 0:左, 1:中, 2:右
    for i in range(num_frames):
        offset = i * frame_size
        can_id = struct.unpack('>I', raw_data[offset:offset+4])[0]
        # data = raw_data[offset+4:offset+12]
        data = raw_data[offset+4:offset+16]   # 取 12 字节数据
        
        # 帧头区分
        if data[0] == 0x1B and data[-1] == 0x06:  # 右侧雷达
            idx = 2
        elif data[0] == 0x2B and data[-1] == 0x06:  # 中间雷达
            idx = 1
        elif data[0] == 0x3B and data[-1] == 0x06:  # 左侧雷达
            idx = 0
        else:
            continue
        objectID = data[1]
        # 解析属性
        objectDistance_x = ((data[2] * 32) + (data[3] >> 3)) * 0.2 - 500
        objectDistance_y = (((data[3] & 0x07) * 256) + data[4]) * 0.2 - 204.6
        objectV_x = ((data[5] * 4) + (data[6] >> 6)) * 0.25 - 128
        objectV_y = (((data[6] & 0x3f) * 8) + (data[7] >> 5)) * 0.25 - 64
        object_rcs = data[8] * 0.5 - 64 if len(data) > 8 else 0
        # 坐标变换
        if idx == 0:  # 左
            tran_x = objectDistance_x * np.cos(theta) + objectDistance_y * np.sin(theta)
            tran_y = -objectDistance_x * np.sin(theta) + objectDistance_y * np.cos(theta)
            tran_y -= 0.615
        elif idx == 1:  # 中
            tran_x = objectDistance_x + 1.92
            tran_y = objectDistance_y
        else:  # 右
            tran_x = objectDistance_x * np.cos(theta) - objectDistance_y * np.sin(theta)
            tran_y = objectDistance_x * np.sin(theta) + objectDistance_y * np.cos(theta)
            tran_x += 0.07
            tran_y += 0.615
        # 预处理筛选
        objectDistance = np.sqrt(objectDistance_x ** 2 + objectDistance_y ** 2)
        if objectDistance > 0 and objectDistance < 10 and object_rcs > rcs_threshold:
            caches[idx].append([objectID, tran_x, tran_y])
    return caches

def show_multi_data(caches):
    """
    可视化三路雷达目标点（scatter）
    """
    plt.clf()
    colors = ['r', 'g', 'b']
    labels = ['Left', 'Center', 'Right']
    for idx in range(3):
        arr = np.array(caches[idx])
        if len(arr) > 0:
            plt.scatter(arr[:, 1], arr[:, 2], c=colors[idx], label=labels[idx], s=40, edgecolors='k')
    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.title('ARS408 Radar Multi-Channel Targets')
    plt.xlim(-10, 10)
    plt.ylim(-10, 10)
    plt.legend()
    plt.grid(True)
    plt.pause(0.1)


def render_depth_map(caches, img_width=200, img_height=200, range_x=(-10, 10), range_y=(-10, 10)):
    """
    渲染深度图：以纵向距离(Y)作为深度，用热力图表示。
    返回 (图像数组[HxWx3], 标题字符串)
    """
    img = np.zeros((img_height, img_width, 3), dtype=np.uint8)
    x_min, x_max = range_x
    y_min, y_max = range_y
    depth_map = np.full((img_height, img_width), np.nan)
    
    for idx in range(3):
        arr = np.array(caches[idx])
        if len(arr) > 0:
            for target in arr:
                tx, ty = target[1], target[2]
                if x_min <= tx <= x_max and y_min <= ty <= y_max:
                    px = int((tx - x_min) / (x_max - x_min) * (img_width - 1))
                    py = int((ty - y_min) / (y_max - y_min) * (img_height - 1))
                    py = img_height - 1 - py
                    if 0 <= px < img_width and 0 <= py < img_height:
                        depth = ty
                        if np.isnan(depth_map[py, px]) or ty > depth_map[py, px]:
                            depth_map[py, px] = ty
    
    valid = ~np.isnan(depth_map)
    if valid.any():
        depth_min = np.nanmin(depth_map)
        depth_max = np.nanmax(depth_map)
        if depth_max > depth_min:
            normalized = (depth_map - depth_min) / (depth_max - depth_min)
        else:
            normalized = np.ones_like(depth_map) * 0.5
        normalized[~valid] = 0
        heatmap = plt.cm.viridis(normalized)
        img = (heatmap[:, :, :3] * 255).astype(np.uint8)
    
    return img, 'Depth Map (Viridis)'


def render_rgb_map(caches, img_width=200, img_height=200, range_x=(-10, 10), range_y=(-10, 10)):
    """
    渲染RGB图：左路→红通道, 中路→绿通道, 右路→蓝通道。
    返回 (图像数组[HxWx3], 标题字符串)
    """
    img_r = np.zeros((img_height, img_width), dtype=np.uint8)
    img_g = np.zeros((img_height, img_width), dtype=np.uint8)
    img_b = np.zeros((img_height, img_width), dtype=np.uint8)
    
    x_min, x_max = range_x
    y_min, y_max = range_y
    channels = [img_r, img_g, img_b]
    
    for idx in range(3):
        arr = np.array(caches[idx])
        if len(arr) > 0:
            for target in arr:
                tx, ty = target[1], target[2]
                if x_min <= tx <= x_max and y_min <= ty <= y_max:
                    px = int((tx - x_min) / (x_max - x_min) * (img_width - 1))
                    py = int((ty - y_min) / (y_max - y_min) * (img_height - 1))
                    py = img_height - 1 - py
                    if 0 <= px < img_width and 0 <= py < img_height:
                        channels[idx][py, px] = 255
    
    img = np.stack([img_r, img_g, img_b], axis=2)
    return img, 'RGB Map (R=Left, G=Center, B=Right)'


def render_intensity_map(caches, img_width=200, img_height=200, range_x=(-10, 10), range_y=(-10, 10)):
    """
    渲染灰度图：以RCS反射强度作为灰度值。
    返回 (图像数组[HxWx3], 标题字符串)
    """
    img = np.zeros((img_height, img_width), dtype=np.uint8)
    x_min, x_max = range_x
    y_min, y_max = range_y
    
    for idx in range(3):
        arr = np.array(caches[idx])
        if len(arr) > 0:
            for target in arr:
                tx, ty = target[1], target[2]
                if x_min <= tx <= x_max and y_min <= ty <= y_max:
                    px = int((tx - x_min) / (x_max - x_min) * (img_width - 1))
                    py = int((ty - y_min) / (y_max - y_min) * (img_height - 1))
                    py = img_height - 1 - py
                    if 0 <= px < img_width and 0 <= py < img_height:
                        img[py, px] = min(255, img[py, px] + 85)
    
    img = np.stack([img, img, img], axis=2)
    return img, 'Intensity Map (RCS)'


def render_scatter_image(caches, img_width=200, img_height=200, range_x=(-10, 10), range_y=(-10, 10)):
    """
    渲染点状图为图像数组（从matplotlib figure）。
    返回 (图像数组[HxWx3], 标题字符串)
    """
    fig, ax = plt.subplots(figsize=(6, 6), dpi=32)
    colors = ['r', 'g', 'b']
    labels = ['Left', 'Center', 'Right']
    for idx in range(3):
        arr = np.array(caches[idx])
        if len(arr) > 0:
            ax.scatter(arr[:, 1], arr[:, 2], c=colors[idx], label=labels[idx], s=40, edgecolors='k')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title('Scatter Points')
    ax.set_xlim(range_x)
    ax.set_ylim(range_y)
    ax.legend()
    ax.grid(True)
    
    fig.canvas.draw()
    img_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    img = img_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    plt.close(fig)
    return img, 'Scatter Plot'


def save_all_visualization_formats(caches, save_dir):
    """
    保存多种可视化格式到目录。
    """
    from PIL import Image
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    
    formats = [
        ('depth', render_depth_map),
        ('rgb', render_rgb_map),
        ('intensity', render_intensity_map),
        ('scatter', render_scatter_image),
    ]
    
    saved_files = []
    for fmt_name, render_func in formats:
        try:
            img_array, title = render_func(caches)
            filename = f'radar_{timestamp}_{fmt_name}.png'
            filepath = save_dir / filename
            Image.fromarray(img_array).save(filepath)
            saved_files.append(filepath)
            print(f'  Saved {fmt_name}: {filepath}')
        except Exception as e:
            print(f'  Failed to save {fmt_name}: {e}')
    
    return saved_files

def main_loop(
    bind_ip='0.0.0.0',
    port=1235,
    allowed_source_ip='192.168.1.7',
    allowed_source_port=1234,
    timeout=2,
    debug=False,
):
    plt.ion()
    fig = plt.figure(figsize=(8, 6))
    save_dir = Path(__file__).resolve().parent / 'radar_images'
    save_dir.mkdir(parents=True, exist_ok=True)
    last_save_time = 0.0
    listener, active_bind_ip = create_udp_listener(bind_ip=bind_ip, port=port, timeout=timeout)
    print(
        f"Listening on {active_bind_ip}:{port}, "
        f"allowed source IP: {allowed_source_ip or 'ANY'}, "
        f"allowed source port: {allowed_source_port if allowed_source_port is not None else 'ANY'}"
    )
    packet_total = 0
    packet_timeout = 0
    last_stat_ts = time.time()

    try:
        while True:
            raw, addr = receive_can_data(
                listener,
                timeout=timeout,
                allowed_source_ip=allowed_source_ip,
                allowed_source_port=allowed_source_port,
                debug=debug,
            )
            if not raw:
                packet_timeout += 1
                now = time.time()
                if now - last_stat_ts >= 5:
                    print(f"[Stats] accepted={packet_total}, timeout={packet_timeout}")
                    last_stat_ts = now
                continue
            packet_total += 1
            if debug and addr is not None:
                print(f"[Packet] src={addr[0]}:{addr[1]}, bytes={len(raw)}")
            caches = parse_ars408_multi_can_frames(raw)
            show_multi_data(caches)

            current_time = time.time()
            if current_time - last_save_time >= 3.0:
                print(f'[{time.strftime("%H:%M:%S")}] Saving visualizations...')
                save_all_visualization_formats(caches, save_dir)
                last_save_time = current_time
    finally:
        listener.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='ARS408 UDP data receive/parse/visualize')
    parser.add_argument('--bind-ip', default='0.0.0.0', help='Local bind IP, e.g. 192.168.1.158 or 0.0.0.0')
    parser.add_argument('--source-ip', default='192.168.1.7', help='Allowed radar source IP, empty means allow any source')
    parser.add_argument('--source-port', type=int, default=1234, help='Allowed radar source UDP port')
    parser.add_argument('--port', type=int, default=1235, help='Local UDP listen port')
    parser.add_argument('--timeout', type=float, default=2.0, help='Socket receive timeout (seconds)')
    parser.add_argument('--debug', action='store_true', help='Enable verbose packet filter logs')
    args = parser.parse_args()
    source_ip = args.source_ip.strip() if args.source_ip else ''
    main_loop(
        bind_ip=args.bind_ip,
        port=args.port,
        allowed_source_ip=source_ip if source_ip else None,
        allowed_source_port=args.source_port,
        timeout=args.timeout,
        debug=args.debug,
    )