"""
应变信号处理模块
- 单位自动识别（微应变 → 应变）
- 基线去除
- 滑动平均滤波
"""

import numpy as np
from collections import deque


class StrainProcessor:
    """10通道应变信号实时处理器"""

    def __init__(self, window_size=5, unit_threshold=1.0):
        self.window_size = window_size
        self.unit_threshold = unit_threshold
        self.buffer = deque(maxlen=window_size)
        self.baseline = None

    def auto_scale(self, raw):
        """自动单位判断：|值|>threshold 视为微应变，×1e-6 转为应变"""
        raw = np.asarray(raw, dtype=float)
        if np.max(np.abs(raw)) > self.unit_threshold:
            return raw * 1e-6
        return raw

    def set_baseline(self, strain):
        """记录初始基线（安装预应变消除）"""
        self.baseline = np.asarray(strain, dtype=float).copy()

    def update(self, raw):
        """
        输入原始10通道读数，返回平滑后的应变增量（相对基线）
        """
        strain = self.auto_scale(raw)

        if self.baseline is None:
            self.baseline = strain.copy()

        # 去基线
        delta = strain - self.baseline

        # 滑动平均
        self.buffer.append(delta)
        smoothed = np.mean(self.buffer, axis=0)

        return smoothed

    def reset_baseline(self):
        """重新标定基线（如更换安装姿态）"""
        if len(self.buffer) > 0:
            self.baseline = self.buffer[-1].copy()
        self.buffer.clear()
