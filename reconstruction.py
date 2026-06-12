"""
三维形状重建核心算法

输入：10通道应变 → 5截面弯曲曲率κ、扭转率τ
输出：空间中线坐标 + 左右边界（条带可视化）+ 扭转角

算法链路：
  1. 应变分组 → 5对 (上+45°, 下-45°)
  2. pair_diff → κ, pair_sum → τ
  3. 逐段递推 Cosserat 材料帧积分 → 中线 R(s) + 扭转角 θ(s)
  4. 条带展开 → R ± (width/2)·d2
"""

import numpy as np
from config import (
    SENSOR_Y, BEND_FROM_DIFF, BEND_SIGN, TWIST_SIGN,
    CURVATURE_GAINS, TWIST_GAIN,
    TWIST_TO_BEND_COUPLING, TWIST_DOMINANCE_RATIO, TWIST_MODE_BEND_SCALE,
    BEAM_LENGTH,
)


def strains_to_curvature_torsion(strain10, sensor_positions):
    """
    10通道应变 → 5个截面处的 (κ, τ)

    ±45° 交叉贴片物理（上表面+45°，下表面-45°）：
      ε(+45°) = ε_x·½ + γ_xy·½
      ε(-45°) = ε_x·½ - γ_xy·½

    上表面: ε_x = κ·h/2,  γ_xy = τ·h/2
    下表面: ε_x = -κ·h/2, γ_xy = -τ·h/2

    → pair_diff = ε_top - ε_bot ∝ κ (弯曲曲率)
    → pair_sum  = ε_top + ε_bot ∝ τ (扭转率)
    """
    strain = np.asarray(strain10, dtype=float)
    n_sensors = len(sensor_positions)

    pairs = strain.reshape(n_sensors, 2)        # (5, 2): [top, bot]
    pair_sum = pairs.sum(axis=1)                 # ε_top + ε_bot
    pair_diff = pairs[:, 0] - pairs[:, 1]        # ε_top - ε_bot

    gains = np.array(CURVATURE_GAINS)
    if BEND_FROM_DIFF:
        kappa_raw = BEND_SIGN * gains * pair_diff / (2.0 * SENSOR_Y)
        tau_sensors = TWIST_SIGN * TWIST_GAIN * pair_sum / (2.0 * SENSOR_Y)
    else:
        kappa_raw = BEND_SIGN * gains * pair_sum / (2.0 * SENSOR_Y)
        tau_sensors = TWIST_SIGN * TWIST_GAIN * pair_diff / (2.0 * SENSOR_Y)

    # 扭转-弯曲解耦
    kappa_sensors = kappa_raw - TWIST_TO_BEND_COUPLING * tau_sensors
    dominate = np.abs(tau_sensors) > (TWIST_DOMINANCE_RATIO * np.abs(kappa_sensors) + 1e-12)
    kappa_sensors = np.where(dominate, kappa_sensors * TWIST_MODE_BEND_SCALE, kappa_sensors)

    return kappa_sensors, tau_sensors


def _solve_tridiag(a, b, c, d):
    """Thomas 算法求解三对角线性系统"""
    n = len(b)
    cp = np.array(c, dtype=float, copy=True)
    dp = np.array(d, dtype=float, copy=True)
    bp = np.array(b, dtype=float, copy=True)
    for i in range(1, n):
        w = a[i - 1] / bp[i - 1]
        bp[i] -= w * cp[i - 1]
        dp[i] -= w * dp[i - 1]
    x = np.zeros(n)
    x[-1] = dp[-1] / bp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (dp[i] - cp[i] * x[i + 1]) / bp[i]
    return x


def interpolate_field(sensor_positions, values, s_full, method='cubic'):
    """
    从离散传感器位置到场量插值到密集弧长网格。

    Parameters
    ----------
    sensor_positions : (n,)  传感器弧长坐标 (mm)
    values : (n,)  各传感器处的 κ 或 τ 值
    s_full : (m,)  目标弧长网格
    method : str
        'linear' — 分段线性 (np.interp)
        'cubic'  — 自然三次样条 (C² 连续)
        'pchip'  — 单调分段三次 Hermite (C¹ 连续，无超调)
    """
    x = np.asarray(sensor_positions, dtype=float)
    y = np.asarray(values, dtype=float)
    n = len(x)

    if method == 'linear':
        return np.interp(s_full, x, y, left=y[0], right=y[-1])

    if n < 3:
        return np.interp(s_full, x, y, left=y[0], right=y[-1])

    if method == 'pchip':
        return _pchip_interp(x, y, s_full)

    # ---- 自然三次样条 ----
    h = np.diff(x)

    n_interior = n - 2
    A_diag = np.zeros(n_interior)
    A_off = np.zeros(n_interior - 1)
    rhs = np.zeros(n_interior)

    for i in range(1, n - 1):
        idx = i - 1
        A_diag[idx] = 2.0 * (h[i - 1] + h[i])
        if idx < n_interior - 1:
            A_off[idx] = h[i]
        rhs[idx] = 6.0 * (
            (y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1]
        )

    m = np.zeros(n)
    m[1:-1] = _solve_tridiag(A_off.copy(), A_diag, A_off.copy(), rhs)

    y_full = np.zeros(len(s_full))
    for j, s in enumerate(s_full):
        if s <= x[0]:
            y_full[j] = y[0]
        elif s >= x[-1]:
            y_full[j] = y[-1]
        else:
            i = np.searchsorted(x, s) - 1
            dx = s - x[i]
            hi = h[i]
            a = y[i]
            b = (y[i + 1] - y[i]) / hi - hi * (2.0 * m[i] + m[i + 1]) / 6.0
            c = m[i] / 2.0
            d = (m[i + 1] - m[i]) / (6.0 * hi)
            y_full[j] = a + b * dx + c * dx * dx + d * dx * dx * dx

    return y_full


def _pchip_interp(x, y, s_full):
    """Monotonic piecewise cubic Hermite (Fritsch-Carlson) — no overshoot."""
    n = len(x)
    h = np.diff(x)
    delta = np.diff(y) / np.where(np.abs(h) > 1e-15, h, 1.0)

    # ---- step 1: initial derivatives at interior knots ----
    d = np.zeros(n)
    for i in range(1, n - 1):
        if delta[i - 1] * delta[i] <= 0.0:
            d[i] = 0.0
        else:
            w_left = 2.0 * h[i] + h[i - 1]
            w_right = h[i] + 2.0 * h[i - 1]
            d[i] = (w_left + w_right) / (w_left / delta[i - 1] + w_right / delta[i])

    # endpoint derivatives — one-sided
    d[0] = _endpoint_deriv(h[0], h[1], delta[0], delta[1])
    d[-1] = _endpoint_deriv(h[-1], h[-2], delta[-1], delta[-2])

    # ---- step 2: Fritsch-Carlson monotonicity enforcement ----
    for i in range(n - 1):
        if np.abs(delta[i]) < 1e-15:
            d[i] = 0.0
            d[i + 1] = 0.0
        else:
            alpha = d[i] / delta[i]
            beta = d[i + 1] / delta[i]
            r2 = alpha * alpha + beta * beta
            if r2 > 9.0:
                tau = 3.0 / np.sqrt(r2)
                d[i] = tau * alpha * delta[i]
                d[i + 1] = tau * beta * delta[i]

    # ---- step 3: evaluate Hermite cubics ----
    y_full = np.zeros(len(s_full))
    for j, s in enumerate(s_full):
        if s <= x[0]:
            y_full[j] = y[0]
        elif s >= x[-1]:
            y_full[j] = y[-1]
        else:
            i = np.searchsorted(x, s) - 1
            dx = s - x[i]
            hi = h[i]
            # Hermite basis: p(t) = y_i * h00 + y_{i+1} * h10 + d_i * h01 * hi + d_{i+1} * h11 * hi
            t = dx / hi
            h00 = (1.0 + 2.0 * t) * (1.0 - t) ** 2
            h10 = t * (1.0 - t) ** 2
            h01 = t * t * (3.0 - 2.0 * t)
            h11 = t * t * (t - 1.0)
            y_full[j] = y[i] * h00 + d[i] * hi * h10 + y[i + 1] * h01 + d[i + 1] * hi * h11

    return y_full


def _endpoint_deriv(h1, h2, delta1, delta2):
    """One-sided endpoint derivative estimate (non-centered cubic fit)."""
    if delta1 * delta2 <= 0.0:
        return 0.0
    c = (h1 + h2) * (delta2 - delta1) / (3.0 * (h1 + h2))
    d0 = delta1 - c * h1
    if d0 * delta1 <= 0.0:
        return 0.0
    return d0


def _rotation_matrix(axis, angle):
    """Rodrigues 旋转公式：绕 axis 旋转 angle 弧度"""
    axis = axis / max(1e-12, np.linalg.norm(axis))
    c = np.cos(angle)
    s = np.sin(angle)
    C = 1.0 - c
    x, y, z = axis
    return np.array([
        [c + x * x * C,  x * y * C - z * s,  x * z * C + y * s],
        [y * x * C + z * s,  c + y * y * C,  y * z * C - x * s],
        [z * x * C - y * s,  z * y * C + x * s,  c + z * z * C],
    ])


def _make_segments(kappa_sensors, tau_sensors, sensor_positions):
    """
    构建递推段：每个传感器控制从上一个传感器到当前传感器的梁段。

    段分配（每段 ∼200mm，均等影响）：
      段0: [0,      200] ← sensor0
      段1: [200,    400] ← sensor1
      段2: [400,    600] ← sensor2
      段3: [600,    800] ← sensor3
      段4: [800,    980] ← sensor4  (160mm)
      段5: [980,   1000] ← sensor4  (40mm tail, 合计200mm)
    """
    segs, kap, tau = [], [], []
    prev_s = 0.0
    for i, s in enumerate(sensor_positions):
        segs.append((prev_s, s))
        kap.append(kappa_sensors[i])
        tau.append(tau_sensors[i])
        prev_s = s
    if prev_s < BEAM_LENGTH:
        segs.append((prev_s, BEAM_LENGTH))
        kap.append(kappa_sensors[-1])
        tau.append(tau_sensors[-1])
    return segs, np.array(kap), np.array(tau)


def integrate_cosserat_recurrence(s_full, segs, seg_kappa, seg_tau,
                                   kappa_full=None, tau_full=None):
    """
    逐段递推 Cosserat 积分。

    已知传感器点 κ, τ → 逐段递推位置和材料帧。
    每段内取弧段中点 κ, τ 做 Rodrigues 旋转。
    θ 累积递推扭转角。

    若提供 kappa_full / tau_full（与 s_full 等长），则使用逐点曲率插值
    替代分段常数模型，产生更平滑的重建形状。
    """
    n = len(s_full)
    R = np.zeros((n, 3))
    d1 = np.zeros((n, 3))
    d2 = np.zeros((n, 3))
    d3 = np.zeros((n, 3))
    theta_arr = np.zeros(n)

    d3[0] = np.array([1.0, 0.0, 0.0])
    d1[0] = np.array([0.0, 0.0, 1.0])
    d2[0] = np.cross(d3[0], d1[0])  # = [0, -1, 0]，确保右手系与后续 cross 一致

    theta = np.pi / 2.0
    theta_arr[0] = theta
    seg_idx = 0

    use_pointwise = kappa_full is not None and tau_full is not None

    for i in range(1, n):
        s = s_full[i]
        ds = s - s_full[i - 1]

        if use_pointwise:
            kappa = kappa_full[i]
            tau = tau_full[i]
        else:
            # 定位当前段（递推：只在跨段边界时切换）
            while seg_idx < len(segs) and s > segs[seg_idx][1] + 1e-9:
                seg_idx += 1
            if seg_idx >= len(segs):
                seg_idx = len(segs) - 1
            kappa = seg_kappa[seg_idx]
            tau = seg_tau[seg_idx]

        # 扭转角递推
        theta += tau * ds
        theta_arr[i] = theta

        kx = kappa * np.cos(theta)
        ky = kappa * np.sin(theta)

        omega_local = np.array([kx, ky, tau])
        omega_world = (
            omega_local[0] * d1[i - 1]
            + omega_local[1] * d2[i - 1]
            + omega_local[2] * d3[i - 1]
        )
        omega_norm = np.linalg.norm(omega_world)

        if omega_norm > 1e-12:
            axis = omega_world / omega_norm
            angle = omega_norm * ds
            rot = _rotation_matrix(axis, angle)
            d1[i] = rot @ d1[i - 1]
            d2[i] = rot @ d2[i - 1]
            d3[i] = rot @ d3[i - 1]
        else:
            d1[i] = d1[i - 1].copy()
            d2[i] = d2[i - 1].copy()
            d3[i] = d3[i - 1].copy()

        R[i] = R[i - 1] + d3[i] * ds

        d3[i] /= np.linalg.norm(d3[i])
        d1[i] = d1[i] - np.dot(d1[i], d3[i]) * d3[i]
        d1[i] /= np.linalg.norm(d1[i])
        # 保持 d1 方向连续：若与上一步夹角 > 90° 则翻转
        if np.dot(d1[i], d1[i - 1]) < 0:
            d1[i] = -d1[i]
        d2[i] = np.cross(d3[i], d1[i])
        d2[i] /= np.linalg.norm(d2[i])

    return R, d1, d2, d3, theta_arr


def reconstruct_ribbon(strain10, sensor_positions, s_full=None, width=9.0,
                       display_gain_bend=1.0, display_gain_twist=1.0,
                       max_kappa=0.05, max_tau=0.005):
    """
    主重建函数：10通道应变 → 3D条带形状

    算法：应变 → κ,τ → 逐段递推积分（无插值，每传感器等权）
    """
    if s_full is None:
        s_full = np.linspace(0.0, BEAM_LENGTH, 800)

    kappa_raw, tau_raw = strains_to_curvature_torsion(strain10, sensor_positions)

    kappa_draw = np.clip(kappa_raw * display_gain_bend, -max_kappa, max_kappa)
    tau_draw = np.clip(tau_raw * display_gain_twist, -max_tau, max_tau)

    segs, seg_kappa, seg_tau = _make_segments(kappa_draw, tau_draw, sensor_positions)

    # PCHIP 插值：用单调分段三次 Hermite 在 5 个传感器之间平滑过渡
    kappa_full = interpolate_field(sensor_positions, kappa_draw, s_full, method='pchip')
    tau_full = interpolate_field(sensor_positions, tau_draw, s_full, method='pchip')

    center, d1, d2, d3, theta_arr = integrate_cosserat_recurrence(
        s_full, segs, seg_kappa, seg_tau,
        kappa_full=kappa_full, tau_full=tau_full)

    half_w = width * 0.5
    edge_l = center - half_w * d2
    edge_r = center + half_w * d2

    frame = {"d1": d1, "d2": d2, "d3": d3,
             "kappa_sensors": kappa_raw, "tau_sensors": tau_raw,
             "theta": theta_arr}
    return center, edge_l, edge_r, frame
