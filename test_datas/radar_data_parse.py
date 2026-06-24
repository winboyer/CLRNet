import socket
import struct
import argparse
import numpy as np
import matplotlib.pyplot as plt
import threading
import time
from pathlib import Path
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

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

def parse_ars408_single_radar(raw_data, rcs_threshold=-40, frame_bytes=13):
    if len(raw_data) < frame_bytes:
        return []
    num_frames = len(raw_data) // frame_bytes
    targets = []
    for i in range(num_frames):
        offset = i * frame_bytes
        data = raw_data[offset + 4 : offset + frame_bytes]   # 跳过 CAN ID
        if len(data) < 9:
            continue
        # 只检查雷达标志，不再要求尾部是 0x06
        if data[0] not in (0x1B, 0x2B, 0x3B):
            continue

        object_id = data[1]
        object_distance_x = ((data[2] * 32) + (data[3] >> 3)) * 0.2 - 500
        object_distance_y = (((data[3] & 0x07) * 256) + data[4]) * 0.2 - 204.6
        object_v_x = ((data[5] * 4) + (data[6] >> 6)) * 0.25 - 128
        object_v_y = (((data[6] & 0x3F) * 8) + (data[7] >> 5)) * 0.25 - 64
        object_rcs = data[8] * 0.5 - 64          # data[8] 是最后一字节，有效

        tran_x = object_distance_x
        tran_y = object_distance_y

        object_distance = np.sqrt(object_distance_x ** 2 + object_distance_y ** 2)
        if object_distance <= 0 or object_distance >= 50 or object_rcs <= rcs_threshold:
            continue

        targets.append([object_id, tran_x, tran_y, object_rcs, object_v_x, object_v_y])
    return targets

def targets_to_array(targets):
    if not targets:
        return np.empty((0, 6), dtype=float)
    return np.asarray(targets, dtype=float)


def show_single_radar_data(targets):
    """
    可视化单个雷达目标点（scatter）。
    """
    plt.clf()
    arr = targets_to_array(targets)
    ax = plt.gca()
    ax.set_facecolor('#0f172a')
    if len(arr) > 0:
        point_size = np.clip((arr[:, 3] + 64.0) * 1.8, 30, 180)
        scatter = plt.scatter(
            arr[:, 1],
            arr[:, 2],
            c=arr[:, 3],
            cmap='turbo',
            s=point_size,
            alpha=0.88,
            edgecolors='white',
            linewidths=0.6,
        )
        colorbar = plt.colorbar(scatter, ax=ax, pad=0.02)
        colorbar.set_label('RCS (dBsm)')
    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.title(f'ARS408 Single Radar Targets: {len(arr)}')
    plt.xlim(-10, 10)
    plt.ylim(-10, 10)
    plt.axhline(0, color='white', linewidth=0.8, linestyle='--', alpha=0.5)
    plt.axvline(0, color='white', linewidth=0.8, linestyle='--', alpha=0.5)
    plt.grid(True, color='#334155', linestyle='--', linewidth=0.6, alpha=0.7)
    if len(arr) > 0:
        nearest_idx = np.argmin(np.sqrt(arr[:, 1] ** 2 + arr[:, 2] ** 2))
        nearest = arr[nearest_idx]
        plt.annotate(
            f"ID {int(nearest[0])}\n({nearest[1]:.2f}, {nearest[2]:.2f})",
            (nearest[1], nearest[2]),
            xytext=(8, 8),
            textcoords='offset points',
            color='white',
            fontsize=8,
            bbox=dict(boxstyle='round,pad=0.2', fc='#1e293b', ec='white', alpha=0.85),
        )
    plt.pause(0.1)


def render_depth_map(targets, img_width=200, img_height=200, range_x=(-10, 10), range_y=(-10, 10)):
    """
    渲染深度图：以纵向距离(Y)作为深度，用热力图表示。
    返回 (图像数组[HxWx3], 标题字符串)
    """
    img = np.zeros((img_height, img_width, 3), dtype=np.uint8)
    x_min, x_max = range_x
    y_min, y_max = range_y
    depth_map = np.full((img_height, img_width), np.nan)
    
    arr = targets_to_array(targets)
    for target in arr:
        tx, ty = target[1], target[2]
        if x_min <= tx <= x_max and y_min <= ty <= y_max:
            px = int((tx - x_min) / (x_max - x_min) * (img_width - 1))
            py = int((ty - y_min) / (y_max - y_min) * (img_height - 1))
            py = img_height - 1 - py
            if 0 <= px < img_width and 0 <= py < img_height:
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


def render_rgb_map(targets, img_width=200, img_height=200, range_x=(-10, 10), range_y=(-10, 10)):
    """
    渲染RGB图：R 通道表示距离, G 通道表示横向位置, B 通道表示 RCS。
    返回 (图像数组[HxWx3], 标题字符串)
    """
    img_r = np.zeros((img_height, img_width), dtype=np.uint8)
    img_g = np.zeros((img_height, img_width), dtype=np.uint8)
    img_b = np.zeros((img_height, img_width), dtype=np.uint8)
    x_min, x_max = range_x
    y_min, y_max = range_y
    arr = targets_to_array(targets)
    for target in arr:
        tx, ty, rcs = target[1], target[2], target[3]
        if x_min <= tx <= x_max and y_min <= ty <= y_max:
            px = int((tx - x_min) / (x_max - x_min) * (img_width - 1))
            py = int((ty - y_min) / (y_max - y_min) * (img_height - 1))
            py = img_height - 1 - py
            if 0 <= px < img_width and 0 <= py < img_height:
                dist = np.sqrt(tx ** 2 + ty ** 2)
                img_r[py, px] = int(np.clip(dist / 10.0 * 255, 0, 255))
                img_g[py, px] = int(np.clip((tx - x_min) / (x_max - x_min) * 255, 0, 255))
                img_b[py, px] = int(np.clip((rcs + 64.0) / 64.0 * 255, 0, 255))
    
    img = np.stack([img_r, img_g, img_b], axis=2)
    return img, 'RGB Map (Distance/X/RCS)'


def render_intensity_map(targets, img_width=200, img_height=200, range_x=(-10, 10), range_y=(-10, 10)):
    """
    渲染灰度图：以RCS反射强度作为灰度值。
    返回 (图像数组[HxWx3], 标题字符串)
    """
    img = np.zeros((img_height, img_width), dtype=np.uint8)
    x_min, x_max = range_x
    y_min, y_max = range_y
    arr = targets_to_array(targets)
    for target in arr:
        tx, ty, rcs = target[1], target[2], target[3]
        if x_min <= tx <= x_max and y_min <= ty <= y_max:
            px = int((tx - x_min) / (x_max - x_min) * (img_width - 1))
            py = int((ty - y_min) / (y_max - y_min) * (img_height - 1))
            py = img_height - 1 - py
            if 0 <= px < img_width and 0 <= py < img_height:
                img[py, px] = max(img[py, px], int(np.clip((rcs + 64.0) / 64.0 * 255, 0, 255)))
    
    img = np.stack([img, img, img], axis=2)
    return img, 'Intensity Map (RCS)'


def render_scatter_image(targets, img_width=200, img_height=200, range_x=(-10, 10), range_y=(-10, 10)):
    """
    渲染点状图为图像数组（从matplotlib figure）。
    返回 (图像数组[HxWx3], 标题字符串)
    """
    fig, ax = plt.subplots(figsize=(8, 8), dpi=150)
    ax.set_facecolor('#0f172a')
    arr = targets_to_array(targets)
    if len(arr) > 0:
        point_size = np.clip((arr[:, 3] + 64.0) * 1.8, 30, 180)
        scatter = ax.scatter(
            arr[:, 1],
            arr[:, 2],
            c=arr[:, 3],
            cmap='turbo',
            s=point_size,
            alpha=0.88,
            edgecolors='white',
            linewidths=0.6,
        )
        colorbar = fig.colorbar(scatter, ax=ax, pad=0.02)
        colorbar.set_label('RCS (dBsm)')
        nearest_idx = np.argmin(np.sqrt(arr[:, 1] ** 2 + arr[:, 2] ** 2))
        nearest = arr[nearest_idx]
        ax.annotate(
            f"ID {int(nearest[0])}\n({nearest[1]:.2f}, {nearest[2]:.2f})",
            (nearest[1], nearest[2]),
            xytext=(8, 8),
            textcoords='offset points',
            color='white',
            fontsize=8,
            bbox=dict(boxstyle='round,pad=0.2', fc='#1e293b', ec='white', alpha=0.85),
        )
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title(f'Single Radar Scatter Points: {len(arr)}')
    ax.set_xlim(range_x)
    ax.set_ylim(range_y)
    ax.axhline(0, color='white', linewidth=0.8, linestyle='--', alpha=0.5)
    ax.axvline(0, color='white', linewidth=0.8, linestyle='--', alpha=0.5)
    ax.grid(True, color='#334155', linestyle='--', linewidth=0.6, alpha=0.7)
    fig.tight_layout()
    
    fig.canvas.draw()
    rgba_buffer = np.asarray(fig.canvas.buffer_rgba())
    img = np.ascontiguousarray(rgba_buffer[:, :, :3])
    plt.close(fig)
    return img, 'Scatter Plot'


def render_xyz_scatter_image(targets, range_x=(-10, 10), range_y=(-10, 10), range_z=(-1, 1)):
    """
    渲染XYZ散点图为图像数组。
    当前ARS408单雷达解析链路没有真实高度信息，因此Z固定为0平面。
    返回 (图像数组[HxWx3], 标题字符串)
    """
    fig = plt.figure(figsize=(8, 8), dpi=150)
    ax = fig.add_subplot(111, projection='3d')
    ax.set_facecolor('#0f172a')
    arr = targets_to_array(targets)
    if len(arr) > 0:
        point_size = np.clip((arr[:, 3] + 64.0) * 1.8, 30, 180)
        z_values = np.zeros(len(arr), dtype=float)
        scatter = ax.scatter(
            arr[:, 1],
            arr[:, 2],
            z_values,
            c=arr[:, 3],
            cmap='turbo',
            s=point_size,
            alpha=0.88,
            edgecolors='white',
            linewidths=0.4,
            depthshade=True,
        )
        colorbar = fig.colorbar(scatter, ax=ax, pad=0.08, shrink=0.8)
        colorbar.set_label('RCS (dBsm)')
        nearest_idx = np.argmin(np.sqrt(arr[:, 1] ** 2 + arr[:, 2] ** 2))
        nearest = arr[nearest_idx]
        ax.text(
            nearest[1],
            nearest[2],
            0.05,
            f"ID {int(nearest[0])}\n({nearest[1]:.2f}, {nearest[2]:.2f}, 0.00)",
            color='white',
            fontsize=8,
            bbox=dict(boxstyle='round,pad=0.2', fc='#1e293b', ec='white', alpha=0.85),
        )
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title(f'Single Radar XYZ Point Cloud: {len(arr)} (Z=0 plane)')
    ax.set_xlim(range_x)
    ax.set_ylim(range_y)
    ax.set_zlim(range_z)
    ax.view_init(elev=22, azim=-58)
    fig.tight_layout()

    fig.canvas.draw()
    rgba_buffer = np.asarray(fig.canvas.buffer_rgba())
    img = np.ascontiguousarray(rgba_buffer[:, :, :3])
    plt.close(fig)
    return img, 'XYZ Scatter Plot'


def save_scatter_visualizations(targets, save_dir):
    """
    同时保存单雷达XY散点图和XYZ散点图到目录。
    """
    from PIL import Image
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    saved_files = []

    xy_img, _title = render_scatter_image(targets)
    xy_path = save_dir / f'radar_{timestamp}_xy_scatter.png'
    Image.fromarray(xy_img).save(xy_path)
    saved_files.append(xy_path)
    print(f'  Saved XY scatter: {xy_path}')

    xyz_img, _title = render_xyz_scatter_image(targets)
    xyz_path = save_dir / f'radar_{timestamp}_xyz_scatter.png'
    Image.fromarray(xyz_img).save(xyz_path)
    saved_files.append(xyz_path)
    print(f'  Saved XYZ scatter: {xyz_path}')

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
            # print('RAW HEX:', raw[:48].hex())
            if not raw:
                # 超时了，可以选择继续尝试，而不是直接空白
                # 这里再试一次，避免偶尔丢包造成空图
                raw, addr = receive_can_data(
                    listener,
                    timeout=timeout,
                    allowed_source_ip=allowed_source_ip,
                    allowed_source_port=allowed_source_port,
                    debug=debug,
                )
                if not raw:
                    packet_timeout += 2
                    now = time.time()
                    if now - last_stat_ts >= 5:
                        print(f"[Stats] accepted={packet_total}, timeout={packet_timeout}")
                        last_stat_ts = now
                    continue
            packet_total += 1
            if debug and addr is not None:
                print(f"[Packet] src={addr[0]}:{addr[1]}, bytes={len(raw)}")
            targets = parse_ars408_single_radar(raw)
            print(f"[INFO] Parsed {len(targets)} targets")
            show_single_radar_data(targets)

            current_time = time.time()
            if current_time - last_save_time >= 3.0:
                if targets:
                    print(f'[{time.strftime("%H:%M:%S")}] Saving XY/XYZ scatter plots...')
                    save_scatter_visualizations(targets, save_dir)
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