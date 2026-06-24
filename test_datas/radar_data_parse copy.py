import socket
import struct
import numpy as np
import matplotlib.pyplot as plt
import threading
import time
from pathlib import Path

theta = 34.0 / 180 * np.pi

def receive_can_data(ip='0.0.0.0', port=1234, buffer_size=4096, timeout=2):
    """
    持续监听UDP端口，接收CAN转发的ARS408数据。
    返回收到的原始数据字节流。
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind((ip, port))
        bind_ip = ip
    except OSError as e:
        # 指定IP不存在于本机网卡时，回退到监听所有网卡
        if ip != '0.0.0.0' and getattr(e, 'errno', None) == 99:
            print(f"Bind {ip}:{port} failed ({e}), fallback to 0.0.0.0:{port}")
            sock.bind(('0.0.0.0', port))
            bind_ip = '0.0.0.0'
        else:
            sock.close()
            raise
    sock.settimeout(timeout)
    print(f"Listening on {bind_ip}:{port} ...")
    try:
        data, addr = sock.recvfrom(buffer_size)
        print(f"Received {len(data)} bytes from {addr}")
        return data
    except socket.timeout:
        print("Socket timeout, no data received.")
        return b''
    finally:
        sock.close()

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

def main_loop(ip='0.0.0.0', port=1234):
    plt.ion()
    fig = plt.figure(figsize=(8, 6))
    save_dir = Path(__file__).resolve().parent / 'radar_images'
    save_dir.mkdir(parents=True, exist_ok=True)
    last_save_time = 0.0

    while True:
        raw = receive_can_data(ip, port)
        if not raw:
            continue
        caches = parse_ars408_multi_can_frames(raw)
        show_multi_data(caches)

        current_time = time.time()
        if current_time - last_save_time >= 3.0:
            filename = time.strftime('radar_%Y%m%d_%H%M%S.png', time.localtime(current_time))
            plt.savefig(save_dir / filename, dpi=150, bbox_inches='tight')
            print(f'Saved image: {save_dir / filename}')
            last_save_time = current_time

if __name__ == "__main__":
    main_loop(ip='192.168.1.7', port=1234)