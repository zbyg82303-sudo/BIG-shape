"""
三维实时可视化模块
- Poly3DCollection 高效面片更新
- 固定坐标轴与刻度
- 固定点坐标 + 扭转角显示
- 点击选点显示
- 刷新率调节
- 采集按钮（等距500点 → CSV）
"""

import queue
import os
import re
import csv
import datetime
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.widgets import Button, TextBox
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from config import SENSOR_Y, BEND_SIGN, CURVATURE_GAINS


# ---- 全局中文字体配置（必须在创建 Figure 之前设置 rcParams）----
def _setup_cjk_font():
    """检测可用中文字体并写入 rcParams，返回 True/False"""
    candidates = ['Microsoft YaHei', 'SimHei', 'KaiTi', 'FangSong',
                  'DengXian', 'Noto Sans SC']
    available_names = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        matches = [n for n in available_names if name.lower() in n.lower()]
        if matches:
            plt.rcParams['font.sans-serif'] = [matches[0], 'DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False
            return True
    # 无中文字体：英文降级
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    return False


_setup_cjk_font()



class RibbonVisualizer:
    """实时3D条带形状显示器 —— 固定坐标轴版"""

    def __init__(self, beam_length=1000.0, beam_width=9.0, width_scale=20.0,
                 axis_xlim=(-100, 1100), axis_ylim=(-500, 500), axis_zlim=(-500, 500),
                 xticks=None, yticks=None, zticks=None,
                 display_positions=None,
                 collect_points=500, default_hz=40):
        self.beam_length = beam_length
        self.beam_width = beam_width
        self.width_scale = width_scale
        self.collect_points = collect_points
        self.pause_interval = 1.0 / default_hz

        self.fig = plt.figure(figsize=(13, 8))
        self.ax = self.fig.add_subplot(111, projection='3d')

        self.ax.set_xlabel("X (mm)")
        self.ax.set_ylabel("Y (mm)")
        self.ax.set_zlabel("Z (mm)")
        self.ax.set_title("1m x 9mm NiTi Ribbon 3D Reconstruction", fontsize=12)

        self.ax.view_init(elev=25, azim=-55)
        self.ax.set_box_aspect((beam_length, 300, 300))

        # ---- 固定坐标轴 ----
        self.ax.set_xlim(*axis_xlim)
        self.ax.set_ylim(*axis_ylim)
        self.ax.set_zlim(*axis_zlim)
        if xticks:
            self.ax.set_xticks(xticks)
        if yticks:
            self.ax.set_yticks(yticks)
        if zticks:
            self.ax.set_zticks(zticks)

        self.display_positions = (display_positions if display_positions is not None
                                  else [200.0, 400.0, 600.0, 800.0, 980.0])

        self.n_display = 400
        self._init_empty_ribbon()
        self._init_centerline()

        self.support = None
        self.twist_indicator = None

        # ---- 固定点位显示（左上） ----
        self.fixed_display = self.ax.text2D(
            0.02, 0.96, "", transform=self.ax.transAxes,
            fontsize=7, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightcyan', alpha=0.85),
        )

        # ---- 选中点显示（固定显示下方） ----
        self.click_display = self.ax.text2D(
            0.02, 0.68, "Selected: none",
            transform=self.ax.transAxes,
            fontsize=7, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.85),
        )

        # ---- 键盘命令队列 ----
        self.key_commands = queue.Queue()
        self.fig.canvas.mpl_connect('key_press_event', self._on_key_press)

        # ---- 刷新率控件 ----
        ax_hz_box = self.fig.add_axes([0.13, 0.01, 0.06, 0.035])
        self.hz_textbox = TextBox(ax_hz_box, 'Hz:', initial=str(default_hz),
                                  textalignment='center')
        self.hz_textbox.on_submit(self._on_hz_change)
        # 应用按钮
        ax_hz_btn = self.fig.add_axes([0.20, 0.01, 0.05, 0.035])
        self.btn_apply_hz = Button(ax_hz_btn, 'Apply')
        self.btn_apply_hz.on_clicked(self._on_apply_hz)
        self._pending_hz = default_hz

        # ---- 采集按钮 ----
        ax_collect = self.fig.add_axes([0.31, 0.01, 0.07, 0.035])
        self.btn_collect = Button(ax_collect, "Collect")
        self.btn_collect.on_clicked(self._on_collect)

        # ---- X / Y / Z 视图按钮 ----
        ax_view_x = self.fig.add_axes([0.45, 0.01, 0.04, 0.035])
        self.btn_view_x = Button(ax_view_x, 'X')
        self.btn_view_x.on_clicked(self._on_view_x)

        ax_view_y = self.fig.add_axes([0.50, 0.01, 0.04, 0.035])
        self.btn_view_y = Button(ax_view_y, 'Y')
        self.btn_view_y.on_clicked(self._on_view_y)

        ax_view_z = self.fig.add_axes([0.55, 0.01, 0.04, 0.035])
        self.btn_view_z = Button(ax_view_z, 'Z')
        self.btn_view_z.on_clicked(self._on_view_z)

        # ---- 采集状态 ----
        self.collect_folder = None
        self.collect_counter = 0
        self._last_collect_status = ""

        # 采集状态提示文字
        self.collect_status_text = self.ax.text2D(
            0.40, 0.01, "", transform=self.ax.transAxes,
            fontsize=7, verticalalignment='center', color='green',
        )

        # ---- 点击选点标记（深色圆点） ----
        self.pick_marker, = self.ax.plot(
            [], [], [], 'o', color='black', markersize=8,
            markeredgecolor='red', markeredgewidth=1.5, zorder=10)

        # ---- 点击选点（pick_event） ----
        self.fig.canvas.mpl_connect('pick_event', self._on_pick)
        self._pick_step = 1  # 中线降采样步长，在 render_frame 中更新

        # ---- 位置输入模块（在 Hz 行上方） ----
        ax_pos_box = self.fig.add_axes([0.13, 0.055, 0.08, 0.03])
        self.pos_textbox = TextBox(ax_pos_box, 's(mm):', initial='',
                                   textalignment='center')
        self.pos_textbox.on_submit(self._on_position_input)

        # ---- 曲率标定 UI（右侧面板，紧凑布局） ----
        # 标题
        self.cal_title = self.fig.text(
            0.78, 0.94, "=== 曲率标定 ===",
            fontsize=9, fontweight='bold', verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.85),
        )

        # 模块1：曲率半径输入 → 自动计算真实曲率
        ax_radius = self.fig.add_axes([0.72, 0.88, 0.18, 0.03])
        self.radius_box = TextBox(ax_radius, '曲率半径 R(mm, inf=∞):', initial='',
                                   textalignment='center')
        self.radius_box.on_submit(self._on_radius_change)

        self.real_kappa = None
        self.real_kappa_display = self.fig.text(
            0.73, 0.85, "真实 κ = 1/R: (输入R或inf)",
            fontsize=7, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='honeydew', alpha=0.85),
        )

        # 模块2：5个位置理论曲率（从实时应变数据自动计算，每个位置独立）
        self._live_theo_kappa = None  # shape (5,) or None
        self.theo_display = self.fig.text(
            0.73, 0.81, "理论 κ (mm⁻¹): (等待数据...)",
            fontsize=6.5, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightcyan', alpha=0.85),
        )

        # 添加组 / 清除按钮
        ax_add = self.fig.add_axes([0.72, 0.74, 0.08, 0.03])
        self.btn_add_group = Button(ax_add, '添加组')
        self.btn_add_group.on_clicked(self._on_add_group)

        ax_clear = self.fig.add_axes([0.82, 0.74, 0.08, 0.03])
        self.btn_clear_groups = Button(ax_clear, '清除')
        self.btn_clear_groups.on_clicked(self._on_clear_groups)

        # 标定组列表显示
        self.groups_display = self.fig.text(
            0.73, 0.70, "标定组: (空)",
            fontsize=5.5, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.85),
        )

        # 模块3：拟合按钮 + 5个标定系数显示 + 写入配置
        ax_fit = self.fig.add_axes([0.72, 0.52, 0.10, 0.03])
        self.btn_fit = Button(ax_fit, '拟合标定')
        self.btn_fit.on_clicked(self._on_fit_cal)

        kinit = ', '.join(f'{k:.3f}' for k in CURVATURE_GAINS)
        self.coeff_display = self.fig.text(
            0.73, 0.47, f"标定系数 k: [{kinit}]",
            fontsize=6.5, verticalalignment='top', fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.85),
        )

        ax_apply = self.fig.add_axes([0.72, 0.41, 0.12, 0.03])
        self.btn_apply_cal = Button(ax_apply, '写入配置')
        self.btn_apply_cal.on_clicked(self._on_apply_cal)

        # 标定状态提示
        self.cal_status_text = self.fig.text(
            0.73, 0.37, "", fontsize=6, verticalalignment='top', color='blue',
        )

        # ---- 存储数据用于选点和固定点位显示 ----
        self._s_full = None
        self._center_full = None
        self._theta_full = None
        self._kappa_sensors = None
        self._tau_sensors = None

        # ---- 曲率标定数据 ----
        self.cal_groups = []  # [(real_kappa, theo_kappa_5), ...]
        self.cal_coefficients = list(CURVATURE_GAINS)

    # ======================== UI 初始化 ========================

    def _init_centerline(self):
        self.centerline, = self.ax.plot(
            [], [], [],
            color='darkblue', linewidth=1.5, alpha=0.85,
            label='centerline', picker=5,
        )

    def _init_empty_ribbon(self):
        n_quads = self.n_display - 1
        empty_verts = [np.zeros((4, 3)) for _ in range(n_quads)]
        self.ribbon = Poly3DCollection(
            empty_verts,
            facecolors='lightgray',
            edgecolors='black',
            linewidths=0.15,
            alpha=0.95,
            antialiased=True,
        )
        self.ax.add_collection3d(self.ribbon)

    # ======================== 静态工具方法 ========================

    @staticmethod
    def _build_quads(edge_l, edge_r, step=1):
        el = edge_l[::step]
        er = edge_r[::step]
        n = len(el)
        verts = []
        for i in range(n - 1):
            quad = np.array([el[i], er[i], er[i + 1], el[i + 1]])
            verts.append(quad)
        return verts

    @staticmethod
    def _build_support_box(origin, size_x=25.0, size_yz=15.0):
        hx, hy, hz = size_x, size_yz, size_yz
        corners = np.array([
            origin + [-hx, -hy, -hz],
            origin + [-hx,  hy, -hz],
            origin + [-hx,  hy,  hz],
            origin + [-hx, -hy,  hz],
            origin + [ hx, -hy, -hz],
            origin + [ hx,  hy, -hz],
            origin + [ hx,  hy,  hz],
            origin + [ hx, -hy,  hz],
        ])
        faces = [
            [corners[0], corners[1], corners[2], corners[3]],
            [corners[4], corners[7], corners[6], corners[5]],
            [corners[0], corners[4], corners[5], corners[1]],
            [corners[3], corners[2], corners[6], corners[7]],
            [corners[0], corners[3], corners[7], corners[4]],
            [corners[1], corners[5], corners[6], corners[2]],
        ]
        return faces

    # ======================== 事件处理 ========================

    def _on_key_press(self, event):
        if event.key in ('r', 'R'):
            self.key_commands.put('reset')

    def get_commands(self):
        cmds = []
        while True:
            try:
                cmds.append(self.key_commands.get_nowait())
            except queue.Empty:
                break
        return cmds

    def _on_hz_change(self, text):
        try:
            hz = float(text)
            if hz > 0:
                self._pending_hz = hz
        except ValueError:
            pass

    def _on_apply_hz(self, event):
        try:
            self.pause_interval = 1.0 / self._pending_hz
            self.hz_textbox.set_val(str(self._pending_hz))
        except (ValueError, ZeroDivisionError):
            pass

    def _on_view_x(self, event):
        """X 视图：沿 X 轴看向 YZ 平面"""
        self.ax.view_init(elev=0, azim=0)

    def _on_view_y(self, event):
        """Y 视图：沿 Y 轴看向 XZ 平面"""
        self.ax.view_init(elev=0, azim=90)

    def _on_view_z(self, event):
        """Z 视图：沿 Z 轴看向 XY 平面（俯视）"""
        self.ax.view_init(elev=90, azim=-90)

    def _on_collect(self, event):
        """采集当前形状的等距500点数据"""
        if self._center_full is None or self._theta_full is None:
            self._set_collect_status("无数据可采集")
            return

        # 首次采集时创建文件夹
        if self.collect_folder is None:
            now = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            self.collect_folder = f"shape_collection_{now}"
            os.makedirs(self.collect_folder, exist_ok=True)
            self.collect_counter = 0

        self.collect_counter += 1
        filename = os.path.join(
            self.collect_folder,
            f"sample_{self.collect_counter:03d}.csv"
        )

        # 等距采样
        s_sample = np.linspace(0.0, self.beam_length, self.collect_points)
        center_sample = np.zeros((self.collect_points, 3))
        theta_sample = np.zeros(self.collect_points)

        for i, s in enumerate(s_sample):
            idx = np.searchsorted(self._s_full, s)
            idx = np.clip(idx, 1, len(self._s_full) - 1)
            # 线性插值
            s0, s1 = self._s_full[idx - 1], self._s_full[idx]
            if s1 > s0:
                t = (s - s0) / (s1 - s0)
            else:
                t = 0.0
            center_sample[i] = (1 - t) * self._center_full[idx - 1] + t * self._center_full[idx]
            theta_sample[i] = (1 - t) * self._theta_full[idx - 1] + t * self._theta_full[idx]

        twist_deg = np.degrees(theta_sample - np.pi / 2.0)

        with open(filename, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['s_mm', 'x_mm', 'y_mm', 'z_mm', 'twist_deg'])
            for i in range(self.collect_points):
                w.writerow([
                    f"{s_sample[i]:.3f}",
                    f"{center_sample[i, 0]:.6f}",
                    f"{center_sample[i, 1]:.6f}",
                    f"{center_sample[i, 2]:.6f}",
                    f"{twist_deg[i]:.6f}",
                ])

        self._set_collect_status(f"Saved: {filename}")

    def _set_collect_status(self, msg):
        self._last_collect_status = msg
        self.collect_status_text.set_text(msg)
        # 3秒后自动清除提示
        self.fig.canvas.draw_idle()

    def _on_pick(self, event):
        """点击中线选点：通过 pick_event 获取最近点"""
        if event.artist != self.centerline:
            return
        if self._center_full is None or self._theta_full is None:
            return
        inds = event.ind
        if inds is None or len(inds) == 0:
            return

        ds_idx = inds[0]
        full_idx = min(ds_idx * self._pick_step, len(self._center_full) - 1)
        self._highlight_point(full_idx)

    def _on_position_input(self, text):
        """位置输入框：输入弧长 s(mm)，自动定位到最近点"""
        try:
            s_target = float(text)
        except ValueError:
            return
        if self._s_full is None or self._center_full is None:
            return
        idx = np.argmin(np.abs(self._s_full - s_target))
        self._highlight_point(idx)
        s_actual = self._s_full[idx]
        self.pos_textbox.set_val(f"{s_actual:.1f}")

    def _highlight_point(self, full_idx):
        """高亮显示指定索引的点：标记 + 信息文本"""
        cx, cy, cz = self._center_full[full_idx]
        s_val = self._s_full[full_idx] if self._s_full is not None else 0
        twist_deg = np.degrees(self._theta_full[full_idx] - np.pi / 2.0)

        # 深色标记点
        self.pick_marker.set_data([cx], [cy])
        self.pick_marker.set_3d_properties([cz])

        msg = (f"s={s_val:.1f}mm  |  "
               f"X={cx:.2f}  Y={cy:.2f}  Z={cz:.2f}  |  "
               f"theta={twist_deg:.2f} deg")

        self.click_display.set_text(msg)
        self.fig.canvas.draw_idle()

    # ======================== 曲率标定方法 ========================

    def _compute_theo_kappa(self, strains):
        """从10个应变值计算5个位置各自的理论曲率"""
        pairs = strains.reshape(5, 2)
        pair_diff = pairs[:, 0] - pairs[:, 1]
        return BEND_SIGN * pair_diff / (2.0 * SENSOR_Y)  # shape (5,)

    def _update_groups_display(self):
        """更新标定组列表显示（每行一组，5个位置各自的理论κ）"""
        if not self.cal_groups:
            self.groups_display.set_text("标定组: (空)")
            return
        lines = [f"标定组 ({len(self.cal_groups)}组):"]
        hdr = f"{'#':>3} {'真实κ':>10}  {'200mm':>10} {'400mm':>10} {'600mm':>10} {'800mm':>10} {'980mm':>10}"
        lines.append(hdr)
        for i, (rk, tk5) in enumerate(self.cal_groups):
            lines.append(
                f"{i + 1:>3} {rk:10.6e}  {tk5[0]:10.6e} {tk5[1]:10.6e} "
                f"{tk5[2]:10.6e} {tk5[3]:10.6e} {tk5[4]:10.6e}"
            )
        self.groups_display.set_text('\n'.join(lines))

    def _set_cal_status(self, msg):
        """显示标定操作状态提示"""
        self.cal_status_text.set_text(msg)
        self.fig.canvas.draw_idle()

    def _on_radius_change(self, text):
        """曲率半径输入 → 自动计算真实曲率 κ = 1/R（支持 inf 表示无弯曲 κ=0）"""
        t = text.strip().lower()
        if t in ('inf', 'infinity', '∞'):
            self.real_kappa = 0.0
            self.real_kappa_display.set_text("真实 κ = 1/R: 0.0  (R=∞, 无弯曲)")
            return
        try:
            R = float(text)
            if R <= 0:
                self._set_cal_status("曲率半径必须为正数（无弯曲请输入 inf）")
                return
            self.real_kappa = 1.0 / R
            self.real_kappa_display.set_text(f"真实 κ = 1/R: {self.real_kappa:.8f}  (R={R:.1f}mm)")
        except ValueError:
            self.real_kappa = None
            self.real_kappa_display.set_text("真实 κ = 1/R: (无效输入)")

    def _on_add_group(self, event):
        """添加一组标定数据：真实曲率 + 5个位置各自的理论曲率"""
        if self.real_kappa is None:
            self._set_cal_status("请先输入有效的曲率半径 R(mm)")
            return

        if self._live_theo_kappa is None:
            self._set_cal_status("暂无实时应变数据，无法获取理论曲率")
            return

        real_k = self.real_kappa
        theo_k5 = np.array(self._live_theo_kappa, dtype=float).copy()
        self.cal_groups.append((real_k, theo_k5))

        self._update_groups_display()
        self.radius_box.set_val('')
        self.real_kappa = None
        self.real_kappa_display.set_text("真实 κ = 1/R: (输入R或inf)")
        self._set_cal_status(f"已添加第{len(self.cal_groups)}组  "
                             f"真实κ={real_k:.6f}")

    def _on_clear_groups(self, event):
        """清除所有标定组"""
        self.cal_groups.clear()
        self._update_groups_display()
        self._set_cal_status("已清除所有标定组")

    def _on_fit_cal(self, event):
        """每个位置独立最小二乘拟合: k_i = Σ(κ_real × κ_theo_i) / Σ(κ_theo_i²)"""
        if len(self.cal_groups) < 2:
            self._set_cal_status("至少需要2组数据才能拟合")
            return

        real = np.array([g[0] for g in self.cal_groups])
        pos_names = ['200', '400', '600', '800', '980']

        r2_vals = []
        for i in range(5):
            theo_i = np.array([g[1][i] for g in self.cal_groups])
            k_i = np.sum(real * theo_i) / np.sum(theo_i * theo_i)
            self.cal_coefficients[i] = k_i

            fitted = k_i * theo_i
            ss_res = np.sum((real - fitted) ** 2)
            ss_tot = np.sum((real - np.mean(real)) ** 2)
            r2_i = 1.0 - ss_res / ss_tot if ss_tot > 1e-15 else 1.0
            r2_vals.append(r2_i)

        lines = ["标定系数 k:"]
        for i, name in enumerate(pos_names):
            lines.append(f"  k₂₀₀={self.cal_coefficients[i]:.6f}  R²={r2_vals[i]:.4f}" if i == 0 else
                         f"  k{name}={self.cal_coefficients[i]:.6f}  R²={r2_vals[i]:.4f}")
        self.coeff_display.set_text('\n'.join(lines))
        kstr = ', '.join(f'{k:.4f}' for k in self.cal_coefficients)
        self._set_cal_status(f"拟合完成: k=[{kstr}]  ({len(self.cal_groups)}组)")

    def _on_apply_cal(self, event):
        """将5个标定系数写入 config.py 并立即生效"""
        import config
        import reconstruction

        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.py')

        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except Exception as e:
            self._set_cal_status(f"读取config.py失败: {e}")
            return

        val_str = ', '.join(f'{k:.6f}' for k in self.cal_coefficients)
        # 多行兼容：匹配跨越换行的列表，兼容 [...] 或 list/array 包装
        new_content, count = re.subn(
            r'CURVATURE_GAINS\s*=\s*\[[^\]]*\]',
            f'CURVATURE_GAINS = [{val_str}]',
            content,
            flags=re.DOTALL,
        )

        if count == 0:
            self._set_cal_status("写入失败: 未在config.py中找到 CURVATURE_GAINS = [...] 语句，请检查文件格式")
            return

        try:
            with open(config_path, 'w', encoding='utf-8') as f:
                f.write(new_content)
        except Exception as e:
            self._set_cal_status(f"写入config.py失败: {e}")
            return

        config.CURVATURE_GAINS = list(self.cal_coefficients)
        reconstruction.CURVATURE_GAINS = list(self.cal_coefficients)

        kstr = ', '.join(f'{k:.4f}' for k in self.cal_coefficients)
        self.coeff_display.set_text(
            f"标定系数 k: [{kstr}]\n(已生效)"
        )
        self._set_cal_status(f"已写入config.py并生效: CURVATURE_GAINS = [{val_str}]")

    # ======================== 渲染 ========================

    def update_fixed_display(self):
        """更新5个固定点位的坐标、曲率、曲率半径和扭转角"""
        if self._center_full is None or self._theta_full is None:
            return

        lines = ["Fixed (s, X, Y, Z, k, R, theta):"]
        for i, target_s in enumerate(self.display_positions):
            idx = np.argmin(np.abs(self._s_full - target_s))
            s_actual = self._s_full[idx]
            cx, cy, cz = self._center_full[idx]
            theta_deg = np.degrees(self._theta_full[idx] - np.pi / 2.0)
            k_val = (self._kappa_sensors[i]
                     if self._kappa_sensors is not None and i < len(self._kappa_sensors)
                     else 0.0)
            if abs(k_val) > 1e-9:
                r_val = 1.0 / abs(k_val)
                r_str = f"{r_val:7.1f}"
            else:
                r_str = "    inf"
            lines.append(
                f"  {s_actual:.0f}mm: ({cx:7.1f}, {cy:7.1f}, {cz:7.1f})  "
                f"k={k_val:.6f}  R={r_str}mm  theta={theta_deg:7.2f} deg"
            )

        self.fixed_display.set_text('\n'.join(lines))

    def update_twist_indicator(self, center, B):
        """在条带上叠加扭转指示线"""
        if self.twist_indicator is not None:
            self.twist_indicator.remove()
            self.twist_indicator = None

        n = len(center)
        step = max(1, n // 10)
        lines = []
        indicator_len = self.width_scale * self.beam_width * 0.4
        for i in range(0, n, step):
            p = center[i]
            b = B[i]
            lines.append([p - indicator_len * b, p + indicator_len * b])

        if lines:
            from mpl_toolkits.mplot3d.art3d import Line3DCollection
            self.twist_indicator = Line3DCollection(
                lines, colors='red', linewidths=0.8, alpha=0.6)
            self.ax.add_collection3d(self.twist_indicator)

    def render_frame(self, center, edge_l, edge_r,
                     s_full=None, theta_full=None,
                     kappa_raw=None, tau_raw=None, frame=None):
        step = max(1, len(edge_l) // self.n_display)
        self._pick_step = step  # 供 _on_pick 降采样→全分辨率索引映射

        verts = self._build_quads(edge_l, edge_r, step=step)
        self.ribbon.set_verts(verts)

        # 更新中线（picker=5 用于点击选点）
        cl = center[::step]
        self.centerline.set_data(cl[:, 0], cl[:, 1])
        self.centerline.set_3d_properties(cl[:, 2])

        # 固定端支座
        if self.support is not None:
            self.support.remove()
        origin = center[0].copy()
        origin[0] -= 5.0
        support_faces = self._build_support_box(origin)
        self.support = Poly3DCollection(
            support_faces,
            facecolors='darkgray',
            edgecolors='black',
            linewidths=0.5,
            alpha=0.9,
        )
        self.ax.add_collection3d(self.support)

        # 扭转指示线
        if frame is not None and 'd2' in frame:
            self.update_twist_indicator(center, frame['d2'])

        # 存储数据供选点和固定点位显示
        if s_full is not None:
            self._s_full = np.asarray(s_full)
        self._center_full = np.asarray(center)
        if theta_full is not None:
            self._theta_full = np.asarray(theta_full)
        self._kappa_sensors = (np.asarray(kappa_raw).copy()
                               if kappa_raw is not None else None)
        self._tau_sensors = (np.asarray(tau_raw).copy()
                             if tau_raw is not None else None)

        # 更新实时理论曲率显示（从实时应变数据自动计算）
        if frame is not None and 'strain10' in frame:
            strain10 = np.asarray(frame['strain10'], dtype=float)
            self._live_theo_kappa = self._compute_theo_kappa(strain10)
            k_vals = self._live_theo_kappa
            self.theo_display.set_text(
                f"理论 κ (mm⁻¹):\n"
                f"  200:{k_vals[0]:.6e}  400:{k_vals[1]:.6e}  600:{k_vals[2]:.6e}"
                f"  800:{k_vals[3]:.6e}  980:{k_vals[4]:.6e}"
            )

        # 更新固定点位显示
        self.update_fixed_display()

        # 采集状态提示（3秒后清除）
        if self._last_collect_status:
            # 显示状态
            pass

        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
