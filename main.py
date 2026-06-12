"""
形状重建主程序
实时采集仪器数据 → 应变处理 → 形状重建 → 3D可视化

运行方式：
  python main.py                     # 默认IP连接
  python main.py --host IP           # 指定仪器IP
  python main.py --port PORT         # 指定端口
"""

import socket
import threading
import queue
import time
import argparse
import sys
import os

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    BEAM_LENGTH, BEAM_WIDTH, SENSOR_POSITIONS,
    WIDTH_DISPLAY_SCALE, WINDOW_SIZE, STRAIN_UNIT_THRESHOLD,
    BEND_DISPLAY_GAIN, TWIST_DISPLAY_GAIN,
    MAX_KAPPA, MAX_TAU, INTEGRATION_POINTS,
    DH_DAS_HOST, DH_DAS_PORT,
    AXIS_XLIM, AXIS_YLIM, AXIS_ZLIM,
    AXIS_XTICKS, AXIS_YTICKS, AXIS_ZTICKS,
    DISPLAY_POSITIONS, COLLECT_POINTS, DEFAULT_REFRESH_HZ,
)
from strain_processing import StrainProcessor
from reconstruction import reconstruct_ribbon
from visualization import RibbonVisualizer

try:
    from dhdas import read_dhdas_data
except ImportError:
    read_dhdas_data = None

# ----------------------------- 数据队列 -----------------------------
queue_data = queue.Queue(maxsize=20)
queue_display = queue.Queue(maxsize=2)


# ----------------------------- 数据线程 -----------------------------
def instrument_thread(sock):
    while True:
        try:
            strain = read_dhdas_data(sock)
            if strain is not None:
                if queue_data.full():
                    queue_data.get_nowait()
                queue_data.put(strain)
            time.sleep(0.005)
        except Exception as e:
            print(f"Instrument error: {e}")
            time.sleep(0.02)


# ----------------------------- 计算线程 -----------------------------
def compute_thread():
    processor = StrainProcessor(
        window_size=WINDOW_SIZE,
        unit_threshold=STRAIN_UNIT_THRESHOLD,
    )
    s_full = np.linspace(0.0, BEAM_LENGTH, INTEGRATION_POINTS)

    while True:
        try:
            if queue_data.empty():
                time.sleep(0.002)
                continue

            raw = np.array(queue_data.get(), dtype=float)
            strain = processor.update(raw)

            center, edge_l, edge_r, frame = reconstruct_ribbon(
                strain10=strain,
                sensor_positions=SENSOR_POSITIONS,
                s_full=s_full,
                width=BEAM_WIDTH * WIDTH_DISPLAY_SCALE,
                display_gain_bend=BEND_DISPLAY_GAIN,
                display_gain_twist=TWIST_DISPLAY_GAIN,
                max_kappa=MAX_KAPPA,
                max_tau=MAX_TAU,
            )
            frame['strain10'] = strain

            while not queue_display.empty():
                queue_display.get_nowait()
            queue_display.put((center, edge_l, edge_r, frame, s_full))

        except Exception as e:
            print(f"Compute error: {e}")
            time.sleep(0.01)


# ----------------------------- 主程序 -----------------------------
def main():
    parser = argparse.ArgumentParser(description="NiTi Ribbon 3D Shape Reconstruction")
    parser.add_argument("--host", type=str, default=DH_DAS_HOST, help="Instrument IP")
    parser.add_argument("--port", type=int, default=DH_DAS_PORT, help="Instrument port")
    args = parser.parse_args()

    # 仪器连接
    sock = None
    if read_dhdas_data is not None:
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(2.0)
            sock.connect((args.host, args.port))
            sock.settimeout(None)
            print(f"Instrument connected: {args.host}:{args.port}")
        except Exception as e:
            print(f"Instrument failed ({e})")
            print("Exiting — no simulation fallback.")
            return
    else:
        print("dhdas module not available. Exiting.")
        return

    # 可视化
    viz = RibbonVisualizer(
        beam_length=BEAM_LENGTH,
        beam_width=BEAM_WIDTH,
        width_scale=WIDTH_DISPLAY_SCALE,
        axis_xlim=AXIS_XLIM,
        axis_ylim=AXIS_YLIM,
        axis_zlim=AXIS_ZLIM,
        xticks=AXIS_XTICKS,
        yticks=AXIS_YTICKS,
        zticks=AXIS_ZTICKS,
        display_positions=DISPLAY_POSITIONS,
        collect_points=COLLECT_POINTS,
        default_hz=DEFAULT_REFRESH_HZ,
    )

    # 线程
    t_data = threading.Thread(target=instrument_thread, args=(sock,), daemon=True)
    t_compute = threading.Thread(target=compute_thread, daemon=True)

    t_data.start()
    t_compute.start()

    print(f"System started (INSTRUMENT mode, refresh={DEFAULT_REFRESH_HZ}Hz)")
    print("Controls: [Hz textbox + Apply] refresh rate  |  [Collect] save 500pts")

    # 事件循环
    while plt.fignum_exists(viz.fig.number):
        latest = None
        while not queue_display.empty():
            latest = queue_display.get_nowait()

        if latest is not None:
            center, edge_l, edge_r, frame, s_full = latest
            viz.render_frame(
                center, edge_l, edge_r,
                s_full=s_full,
                theta_full=frame.get('theta'),
                kappa_raw=frame.get('kappa_sensors'),
                tau_raw=frame.get('tau_sensors'),
                frame=frame,
            )

        plt.pause(viz.pause_interval)

    if sock:
        sock.close()


if __name__ == "__main__":
    main()
