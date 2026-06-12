"""
DH-DAS 仪器通信协议
TCP 连接，解析二进制数据包，提取指定通道的应变数据
"""

import struct
import numpy as np

try:
    from config import CHANNEL_INDICES
except ImportError:
    CHANNEL_INDICES = list(range(10))  # fallback: first 10 channels

SIGNATURE = 0x55AAAA55
CMD_SERIAL_DATA = 124


def recv_all(sock, size):
    """接收指定字节数"""
    data = b''
    while len(data) < size:
        packet = sock.recv(size - len(data))
        if not packet:
            return None
        data += packet
    return data


def read_packet(sock):
    """读取一个完整数据包，返回 (command, data)"""
    header = recv_all(sock, 12)
    if not header:
        return None
    signature, command, length = struct.unpack("<III", header)
    if signature != SIGNATURE:
        return None
    data = recv_all(sock, length)
    return command, data


def parse_serial_data(data):
    """
    解析串行数据包
    返回 shape = (data_count, channel_count) 的 numpy 数组
    """
    offset = 0

    position = struct.unpack("<Q", data[offset:offset + 8])[0]
    offset += 8

    data_count = struct.unpack("<I", data[offset:offset + 4])[0]
    offset += 4

    channel_count = struct.unpack("<I", data[offset:offset + 4])[0]
    offset += 4

    total = data_count * channel_count
    values = struct.unpack("<" + "f" * total, data[offset:offset + 4 * total])
    values = np.array(values).reshape(data_count, channel_count)

    return values


def read_dhdas_data(sock):
    """
    循环读取，直到收到 CMD_SERIAL_DATA 包
    返回按 CHANNEL_INDICES 选取的10通道应变数据（取负号匹配符号约定）
    """
    while True:
        packet = read_packet(sock)
        if packet is None:
            return None

        command, data = packet
        if command != CMD_SERIAL_DATA:
            continue

        values = parse_serial_data(data)
        # 按配置的物理通道索引提取
        return -values[-1][CHANNEL_INDICES]
