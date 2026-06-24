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
        data = raw_data[offset+4:offset+12]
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
    可视化三路雷达目标点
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
                filename = time.strftime('radar_%Y%m%d_%H%M%S.png', time.localtime(current_time))
                plt.savefig(save_dir / filename, dpi=150, bbox_inches='tight')
                print(f'Saved image: {save_dir / filename}')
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