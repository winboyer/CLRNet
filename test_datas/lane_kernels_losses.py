"""
车道线曲线拟合：核函数与损失函数设计

基于 CLRNet 的 TuSimple 格式车道线（y 方向等距采样 x 坐标），提供：

一、核函数（Kernel Functions）—— 用于无参数平滑插值
  1. RBF (Gaussian) Kernel -- 高斯核回归，带宽 σ 控制平滑度
  2. Thin Plate Spline (TPS) Kernel -- 2D 薄板样条核，C² 连续
  3. Cubic B-Spline Kernel -- 三次 B 样条核，局部支撑
  4. Matérn Kernel -- 灵活控制可微性 ν 和平滑度

二、损失函数（Loss Functions）—— 用于监督模型预测
  1. Curvature-Aware SmoothL1 -- 曲率加权的坐标回归损失
  2. Bending Energy Regularization -- 弯曲能量正则（二阶导数惩罚）
  3. Total Variation (TV) Smoothness -- 总变分平滑约束
  4. Chamfer Distance -- 点集级几何对齐损失
  5. Integrated Lane IoU -- 连续化车道 IoU 损失

三、可视化验证
  对比不同核函数/损失函数的拟合效果
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.spatial.distance import cdist

# ============================================================
# 配置
# ============================================================
H, W = 720, 1280
H_SAMPLES = list(range(0, 720, 10))

COLORS = [
    (0, 0, 255),       # 红 - RBF
    (0, 255, 0),       # 绿 - TPS
    (255, 0, 0),       # 蓝 - B-Spline
    (0, 255, 255),     # 黄 - Matérn
    (255, 0, 255),     # 紫 - Linear interp
    (255, 255, 0),     # 青 - PolyFit
]


# ============================================================
# 一、核函数（Kernel Functions）
# ============================================================

def rbf_kernel(x1: np.ndarray, x2: np.ndarray, sigma: float = 20.0) -> np.ndarray:
    """
    RBF (Gaussian) 核函数
    
    K(x₁, x₂) = exp(-||x₁ - x₂||² / (2σ²))
    
    性质：
    - 无限可微 (C^∞)，产生极其平滑的插值
    - σ 越大曲线越平滑但拟合精度越低
    - 适用于车道线整体趋势平滑
    
    Args:
        x1: (N, D) 或 (N,) 形状
        x2: (M, D) 或 (M,) 形状
        sigma: 带宽参数，控制平滑度
    Returns:
        (N, M) 核矩阵
    """
    x1 = np.atleast_2d(x1)
    x2 = np.atleast_2d(x2)
    sq_dists = cdist(x1, x2, metric='sqeuclidean')
    return np.exp(-sq_dists / (2.0 * sigma ** 2))


def tps_kernel(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """
    Thin Plate Spline (TPS) / 薄板样条核函数
    
    K(r) = r² · log(r)  （当 r > 0），K(0) = 0
    
    性质：
    - C² 连续（二阶导数连续）
    - 最小化弯曲能量 ∫∫ (fₓₓ² + 2fₓᵧ² + fᵧᵧ²) dx dy
    - 是 2D 中唯一最小化弯曲能量的径向基函数
    - 适用于需要保持曲率连续性的车道线
    
    Args:
        x1: (N, D) 形状
        x2: (M, D) 形状
    Returns:
        (N, M) 核矩阵
    """
    x1 = np.atleast_2d(x1)
    x2 = np.atleast_2d(x2)
    dists = cdist(x1, x2, metric='euclidean')
    K = np.where(dists > 0, dists ** 2 * np.log(dists + 1e-12), 0.0)
    return K


def b_spline_kernel(x1: np.ndarray, x2: np.ndarray, degree: int = 3) -> np.ndarray:
    """
    Cubic B-Spline 核函数（基于等距节点）
    
    使用 de Boor 递推公式计算 B 样条基函数值。
    实际上是 B 样条基函数的 Gram 矩阵近似。
    
    性质：
    - 紧支撑（局部影响），计算高效
    - C² 连续（三次 B 样条）
    - 适用于车道线局部平滑拟合
    
    Args:
        x1, x2: 1D 坐标数组
        degree: 样条阶数，3 为三次 B 样条
    Returns:
        (N, M) 核矩阵
    """
    x1 = np.asarray(x1, dtype=np.float64).ravel()
    x2 = np.asarray(x2, dtype=np.float64).ravel()

    # 归一化到 [0, 1]
    y_all = np.concatenate([x1, x2])
    y_min, y_max = y_all.min(), y_all.max()
    if y_max - y_min < 1e-6:
        return np.ones((len(x1), len(x2)))
    x1_norm = (x1 - y_min) / (y_max - y_min)
    x2_norm = (x2 - y_min) / (y_max - y_min)

    # 使用 B 样条基函数的平方指数近似
    # B₃ 核：K(u,v) = (1 - |u-v|/h)⁴ · (1 + 4|u-v|/h) 当 |u-v| < h
    h = 0.15  # 支撑宽度
    K = np.zeros((len(x1_norm), len(x2_norm)))
    for i, u in enumerate(x1_norm):
        for j, v in enumerate(x2_norm):
            t = abs(u - v) / h
            if t < 1.0:
                # 三次 B 样条基函数值
                K[i, j] = (1.0 - t) ** 3 * (1.0 + 3.0 * t + 6.0 * t ** 2) / 20.0
    return K


def matern_kernel(
    x1: np.ndarray,
    x2: np.ndarray,
    nu: float = 2.5,
    length_scale: float = 30.0,
) -> np.ndarray:
    """
    Matérn 核函数
    
    K(r) = (2^{1-ν} / Γ(ν)) · (√(2ν)·r/ℓ)^ν · K_ν(√(2ν)·r/ℓ)
    
    性质：
    - ν = 0.5 → 指数核 (Ornstein-Uhlenbeck)
    - ν = 1.5 → 一次可微
    - ν = 2.5 → 二次可微（平滑度接近 RBF）
    - ν → ∞ → RBF 核
    - ν 控制可微性，ℓ 控制平滑度
    
    Args:
        x1, x2: 坐标数组
        nu: 平滑度参数 (0.5, 1.5, 2.5, ∞)
        length_scale: 长度尺度 ℓ
    """
    from scipy.special import gamma, kv

    x1 = np.atleast_2d(x1)
    x2 = np.atleast_2d(x2)
    dists = cdist(x1, x2, metric='euclidean')
    r = dists / length_scale

    # 避免除零
    r = np.clip(r, 1e-10, None)

    if nu == 0.5:
        K = np.exp(-r)
    elif nu == 1.5:
        sqrt3 = np.sqrt(3)
        K = (1.0 + sqrt3 * r) * np.exp(-sqrt3 * r)
    elif nu == 2.5:
        sqrt5 = np.sqrt(5)
        K = (1.0 + sqrt5 * r + 5.0 * r ** 2 / 3.0) * np.exp(-sqrt5 * r)
    else:
        # 通用 Matérn 公式
        sqrt_2nu = np.sqrt(2.0 * nu)
        coeff = 2.0 ** (1.0 - nu) / gamma(nu)
        K = coeff * (sqrt_2nu * r) ** nu * kv(nu, sqrt_2nu * r)
        K[np.isnan(K)] = 0.0

    return K


# ============================================================
# 核回归平滑插值
# ============================================================

def kernel_interpolate(
    y_train: np.ndarray,
    x_train: np.ndarray,
    y_test: np.ndarray,
    kernel_fn: Callable,
    reg_lambda: float = 1e-6,
    **kernel_kwargs,
) -> np.ndarray:
    """
    使用核岭回归（Kernel Ridge Regression）做平滑插值。
    
    f(y) = Σᵢ αᵢ · K(y, yᵢ)
    α = (K + λI)⁻¹ · x
    
    reg_lambda 控制正则化强度：
    - λ → 0: 精确插值（经过所有训练点）
    - λ 增大: 更加平滑但拟合误差增加
    """
    K_train = kernel_fn(y_train.reshape(-1, 1), y_train.reshape(-1, 1), **kernel_kwargs)
    K_test = kernel_fn(y_test.reshape(-1, 1), y_train.reshape(-1, 1), **kernel_kwargs)

    # 求解 α = (K + λI)⁻¹ · x
    # 使用 np.linalg.solve + jitter 处理可能的奇异矩阵
    n = len(y_train)
    try:
        alpha = np.linalg.solve(K_train + reg_lambda * np.eye(n), x_train)
    except np.linalg.LinAlgError:
        # 核矩阵奇异，增加正则化
        alpha = np.linalg.solve(K_train + max(reg_lambda, 1e-2) * np.eye(n) + 1e-8, x_train)

    x_pred = K_test @ alpha
    return x_pred


# ============================================================
# 二、损失函数（Loss Functions）
# ============================================================

def curvature_aware_smooth_l1(
    pred: np.ndarray,
    target: np.ndarray,
    valid_mask: np.ndarray,
    curvature_weight: float = 2.0,
    beta: float = 1.0,
) -> float:
    """
    曲率加权的 Smooth L1 损失
    
    在高曲率区域施加更大的惩罚权重，促进模型关注弯道细节。
    
    L = Σᵢ w(cᵢ) · smoothL1(pᵢ - tᵢ) / Σᵢ w(cᵢ)
    
    其中 w(c) = 1 + curvature_weight · |c|/max(|c|)
    cᵢ 是 target 的二阶差分（曲率近似）
    
    Args:
        pred: 预测的 x 坐标序列
        target: ground truth x 坐标序列
        valid_mask: 有效点掩码
        curvature_weight: 曲率权重放大因子
        beta: Smooth L1 的转折点
    """
    if not valid_mask.any():
        return 0.0

    # 计算 target 的曲率（二阶差分）
    curve = np.zeros_like(target)
    curve[1:-1] = abs(target[2:] - 2.0 * target[1:-1] + target[:-2])

    # 归一化曲率权重
    curve_max = curve.max()
    if curve_max > 1e-6:
        curve_weights = 1.0 + curvature_weight * curve[valid_mask] / curve_max
    else:
        curve_weights = np.ones(valid_mask.sum())

    # Smooth L1
    diff = abs(pred[valid_mask] - target[valid_mask])
    smooth_l1 = np.where(diff < beta, 0.5 * diff ** 2 / beta, diff - 0.5 * beta)

    return float(np.mean(curve_weights * smooth_l1))


def bending_energy(
    pred: np.ndarray,
    valid_mask: np.ndarray,
    weight: float = 1.0,
) -> float:
    """
    弯曲能量正则化（Bending Energy Regularization）
    
    E_bend = Σ (d²x/dy²)²  ≈ Σ (xᵢ₊₁ - 2xᵢ + xᵢ₋₁)² / Δy⁴
    
    惩罚曲线的高频弯曲，鼓励平滑的车道线形状。
    这是 Thin Plate Spline 的最小化目标。
    
    Args:
        pred: 预测的 x 坐标序列
        valid_mask: 有效点掩码（至少 3 个连续有效点）
        weight: 正则化权重
    """
    # 二阶差分有效掩码
    curve_mask = valid_mask[:-2] & valid_mask[1:-1] & valid_mask[2:]
    if not curve_mask.any():
        return 0.0

    # 二阶中心差分
    d2x = pred[2:] - 2.0 * pred[1:-1] + pred[:-2]
    energy = np.mean((d2x[curve_mask]) ** 2)

    return float(weight * energy)


def total_variation_smoothness(
    pred: np.ndarray,
    valid_mask: np.ndarray,
    weight: float = 0.5,
) -> float:
    """
    总变分平滑约束（Total Variation Smoothness）
    
    TV = Σ |xᵢ₊₁ - xᵢ| （一阶总变分）
    
    用于惩罚相邻点之间的剧烈变化，鼓励分段平滑。
    相比于弯曲能量（二阶），TV 允许有一定的折角（直线的 TV=0）。
    
    Args:
        pred: 预测的 x 坐标序列
        valid_mask: 有效点掩码
        weight: 正则化权重
    """
    seg_mask = valid_mask[:-1] & valid_mask[1:]
    if not seg_mask.any():
        return 0.0

    tv = np.mean(abs(pred[1:] - pred[:-1])[seg_mask])
    return float(weight * tv)


def chamfer_distance(
    pred_points: np.ndarray,
    target_points: np.ndarray,
) -> float:
    """
    Chamfer 距离 —— 点集级别的几何对齐损失
    
    CD(P, T) = 1/|P| Σₚ minₜ||p-t||² + 1/|T| Σₜ minₚ||t-p||²
    
    优点：
    - 不需一一对应，适合点数不同的车道线匹配
    - 对称且可微
    - 对采样密度不敏感
    
    Args:
        pred_points: (N, 2) 预测点集 [x, y]
        target_points: (M, 2) 目标点集 [x, y]
    Returns:
        Chamfer 距离值
    """
    if len(pred_points) == 0 or len(target_points) == 0:
        return 0.0

    # pred → target 最近距离
    dists_p2t = cdist(pred_points.astype(np.float64), target_points.astype(np.float64))
    min_dists_p2t = dists_p2t.min(axis=1)

    # target → pred 最近距离
    dists_t2p = cdist(target_points.astype(np.float64), pred_points.astype(np.float64))
    min_dists_t2p = dists_t2p.min(axis=1)

    cd = float(np.mean(min_dists_p2t ** 2) + np.mean(min_dists_t2p ** 2))
    return cd


def integrated_line_iou(
    pred_xs: np.ndarray,
    target_xs: np.ndarray,
    valid_mask: np.ndarray,
    line_width: float = 15.0,
) -> float:
    """
    连续化车道 IoU 损失（Integrated Line IoU）
    
    将 CLRNet 的离散 line_iou 推广为连续形式。
    以 line_width 为带宽对每条车道线做高斯平滑后计算 IoU。
    
    Line(x) = exp(-(x - x_center)² / (2·σ²))
    IoU = ∫ min(Line_pred, Line_target) dy / ∫ max(Line_pred, Line_target) dy
    
    Args:
        pred_xs: 预测 x 坐标
        target_xs: 真实 x 坐标
        valid_mask: 有效掩码
        line_width: 线宽参数
    Returns:
        1 - IoU（作为损失值，0 为最优）
    """
    if not valid_mask.any():
        return 0.0

    sigma = line_width / 3.0  # 3σ 约等于线宽

    pred_xs_v = pred_xs[valid_mask]
    target_xs_v = target_xs[valid_mask]

    # 沿 y 积分近似
    num_y = len(pred_xs_v)
    if num_y < 2:
        return 0.0

    # 高斯线宽模型：以每个预测/真值为中心的高斯
    x_range = np.arange(0, W, dtype=np.float64)

    intersection = 0.0
    union = 0.0

    for i in range(num_y):
        px, tx = pred_xs_v[i], target_xs_v[i]

        pred_line = np.exp(-((x_range - px) / sigma) ** 2 / 2.0)
        target_line = np.exp(-((x_range - tx) / sigma) ** 2 / 2.0)

        intersection += float(np.trapz(np.minimum(pred_line, target_line), x_range))
        union += float(np.trapz(np.maximum(pred_line, target_line), x_range))

    if union < 1e-9:
        return 0.0

    iou = intersection / union
    return float(1.0 - iou)


# ============================================================
# 三、数据加载（复用预处理管线）
# ============================================================

from test_datas.visualize_prediction import (
    _to_pixel, _extract_frame_name, _lane_to_tusimple_xs,
    process_labelstudio_task,
)


def load_gt_lanes(json_path: Path, image_root: Path, task_idx: int = 0):
    """加载指定 task 的 ground truth 车道线"""
    with json_path.open("r", encoding="utf-8") as f:
        tasks = json.load(f)
    tasks.sort(key=lambda t: t.get("id", 0))

    task = tasks[task_idx]
    frame_name = _extract_frame_name(str(task.get("file_upload", "")))
    image_path = image_root / frame_name

    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read: {image_path}")
    original_img = img

    resized = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    gt_lanes = process_labelstudio_task(task, H, W)

    return original_img, resized, gt_lanes, frame_name, H_SAMPLES


# ============================================================
# 四、可视化
# ============================================================

def draw_all_kernel_fits(
    resized_img: np.ndarray,
    lanes: List[List[int]],
    h_samples: List[int],
    frame_name: str,
    output_dir: Path,
):
    """在一张图上对比所有核函数的拟合效果"""
    out = resized_img.copy()

    # 提取第一条车道线的 GT 数据
    lane = lanes[0]
    xs_vals, ys_vals = [], []
    for x, y in zip(lane, h_samples):
        if x >= 0:
            xs_vals.append(x)
            ys_vals.append(y)

    xs_arr = np.array(xs_vals, dtype=np.float64)
    ys_arr = np.array(ys_vals, dtype=np.float64)

    # 降采样以减少核矩阵规模（取每隔 5 个点）
    step = 5
    ys_train = ys_arr[::step]
    xs_train = xs_arr[::step]

    # 测试点（致密网格）
    y_min, y_max = ys_arr.min(), ys_arr.max()
    ys_test = np.linspace(y_min, y_max, 300, dtype=np.float64)

    kernel_configs = [
        ("RBF (σ=20)", rbf_kernel, {"sigma": 20.0}, COLORS[0]),
        ("RBF (σ=40)", rbf_kernel, {"sigma": 40.0}, COLORS[2]),
        ("TPS", tps_kernel, {}, COLORS[1]),
        ("Matérn (ν=2.5, ℓ=30)", matern_kernel, {"nu": 2.5, "length_scale": 30.0}, COLORS[3]),
        ("Linear Interp", None, {}, COLORS[4]),
    ]

    for label, kernel_fn, kwargs, color in kernel_configs:
        if kernel_fn is not None:
            # 核回归插值
            x_pred = kernel_interpolate(ys_train, xs_train, ys_test, kernel_fn, reg_lambda=1e-4, **kwargs)
        else:
            # 线性插值基准
            x_pred = np.interp(ys_test, ys_train, xs_train)

        x_pred = np.clip(x_pred, 0, W - 1)
        pts = np.column_stack([x_pred, ys_test]).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(out, [pts], isClosed=False, color=color, thickness=2)

    # 画 GT 采样点
    for x, y in zip(xs_train, ys_train):
        cv2.circle(out, (int(x), int(y)), 6, (0, 0, 0), -1)
        cv2.circle(out, (int(x), int(y)), 8, (255, 255, 255), 1)

    # 图例
    y_legend = 25
    for label, _, _, color in kernel_configs:
        cv2.putText(out, label, (10, y_legend), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 1, cv2.LINE_AA)
        y_legend += 22

    # 标题
    cv2.putText(out, f"Kernel Comparison for Lane 0 [{frame_name}]",
                (10, out.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 255, 255), 1, cv2.LINE_AA)

    out_path = output_dir / f"{Path(frame_name).stem}_kernel_compare.jpg"
    cv2.imwrite(str(out_path), out)
    print(f"  Kernel comparison -> {out_path}")


def draw_regularization_effect(
    resized_img: np.ndarray,
    lanes: List[List[int]],
    h_samples: List[int],
    frame_name: str,
    output_dir: Path,
):
    """展示不同正则化强度 λ 对 RBF 核拟合的影响"""
    out = resized_img.copy()

    lane = lanes[0]
    xs_vals, ys_vals = [], []
    for x, y in zip(lane, h_samples):
        if x >= 0:
            xs_vals.append(x)
            ys_vals.append(y)

    xs_arr = np.array(xs_vals, dtype=np.float64)
    ys_arr = np.array(ys_vals, dtype=np.float64)

    step = 3
    ys_train = ys_arr[::step]
    xs_train = xs_arr[::step]
    y_min, y_max = ys_arr.min(), ys_arr.max()
    ys_test = np.linspace(y_min, y_max, 300, dtype=np.float64)

    lambdas = [0.0, 1e-4, 1e-2, 0.1, 1.0]
    lambda_colors = [
        (0, 255, 0), (255, 255, 0), (0, 255, 255), (255, 0, 255), (0, 165, 255)
    ]

    for lam, color in zip(lambdas, lambda_colors):
        x_pred = kernel_interpolate(ys_train, xs_train, ys_test, rbf_kernel,
                                    reg_lambda=lam, sigma=25.0)
        x_pred = np.clip(x_pred, 0, W - 1)
        pts = np.column_stack([x_pred, ys_test]).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(out, [pts], isClosed=False, color=color, thickness=2)

    for x, y in zip(xs_train, ys_train):
        cv2.circle(out, (int(x), int(y)), 4, (0, 0, 0), -1)
        cv2.circle(out, (int(x), int(y)), 5, (255, 255, 255), 1)

    y_l = 25
    for lam, color in zip(lambdas, lambda_colors):
        cv2.putText(out, f"RBF λ={lam}", (10, y_l), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 1, cv2.LINE_AA)
        y_l += 22

    out_path = output_dir / f"{Path(frame_name).stem}_regularization.jpg"
    cv2.imwrite(str(out_path), out)
    print(f"  Regularization effect -> {out_path}")


def draw_loss_landscape(
    lanes: List[List[int]],
    h_samples: List[int],
    output_dir: Path,
):
    """
    可视化不同损失函数对预测误差的响应。
    模拟在 GT 周围加扰动，计算各损失函数值的变化。
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    lane = lanes[0]
    xs_vals, ys_vals = [], []
    for x, y in zip(lane, h_samples):
        if x >= 0:
            xs_vals.append(x)
            ys_vals.append(y)

    xs_arr = np.array(xs_vals, dtype=np.float64)
    ys_arr = np.array(ys_vals, dtype=np.float64)
    valid_mask = np.ones(len(xs_arr), dtype=bool)

    # 在 GT 周围加不同幅度的扰动
    noise_levels = np.linspace(0, 30, 100)
    results: Dict[str, List[float]] = {
        "Smooth L1": [],
        "Curvature-Aware SmoothL1": [],
        "Bending Energy": [],
        "TV Smoothness": [],
        "Line IoU (integrated)": [],
    }

    for noise_std in noise_levels:
        rng = np.random.RandomState(42)
        noisy = xs_arr + rng.normal(0, noise_std, len(xs_arr))
        noisy = np.clip(noisy, 0, W - 1)

        diff = abs(noisy - xs_arr)
        smooth_l1 = np.where(diff < 1.0, 0.5 * diff ** 2, diff - 0.5)
        results["Smooth L1"].append(float(np.mean(smooth_l1)))

        results["Curvature-Aware SmoothL1"].append(
            curvature_aware_smooth_l1(noisy, xs_arr, valid_mask)
        )
        results["Bending Energy"].append(
            bending_energy(noisy, valid_mask, weight=100.0)
        )
        results["TV Smoothness"].append(
            total_variation_smoothness(noisy, valid_mask, weight=5.0)
        )
        results["Line IoU (integrated)"].append(
            integrated_line_iou(noisy, xs_arr, valid_mask, line_width=15.0)
        )

    # 绘图
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    for idx, (name, values) in enumerate(results.items()):
        ax = axes[idx]
        ax.plot(noise_levels, values, 'b-', linewidth=2)
        ax.set_title(name, fontsize=11)
        ax.set_xlabel('Noise std (px)')
        ax.set_ylabel('Loss value')
        ax.grid(True, alpha=0.3)

    # 隐藏多余的子图
    axes[-1].set_visible(False)

    fig.suptitle('Loss Function Responses to Prediction Noise', fontsize=13)
    fig.tight_layout()

    out_path = output_dir / "loss_landscape.png"
    fig.savefig(str(out_path), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Loss landscape -> {out_path}")


def draw_chamfer_comparison(
    resized_img: np.ndarray,
    lanes: List[List[int]],
    h_samples: List[int],
    frame_name: str,
    output_dir: Path,
):
    """展示 Chamfer 距离对齐两个车道线的效果"""
    if len(lanes) < 2:
        return

    out = resized_img.copy()

    # Lane 0 和 Lane 1
    lane0_pts = [(int(x), int(y)) for x, y in zip(lanes[0], h_samples) if x >= 0]
    lane1_pts = [(int(x), int(y)) for x, y in zip(lanes[1], h_samples) if x >= 0]

    # 画两条车道线
    for i, (pt1, pt2) in enumerate(zip(lane0_pts, lane0_pts[1:])):
        cv2.line(out, pt1, pt2, (0, 255, 0), 2)
    for i, (pt1, pt2) in enumerate(zip(lane1_pts, lane1_pts[1:])):
        cv2.line(out, pt1, pt2, (0, 0, 255), 2)

    # 计算并显示 Chamfer 距离
    cd = chamfer_distance(np.array(lane0_pts), np.array(lane1_pts))
    cv2.putText(out, f"Chamfer Distance: {cd:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    out_path = output_dir / f"{Path(frame_name).stem}_chamfer.jpg"
    cv2.imwrite(str(out_path), out)
    print(f"  Chamfer comparison -> {out_path}")


# ============================================================
# 五、主入口
# ============================================================

KERNEL_REGISTRY: Dict[str, Tuple[Callable, Dict]] = {
    "rbf": (rbf_kernel, {"sigma": 20.0}),
    "tps": (tps_kernel, {}),
    "bspline": (b_spline_kernel, {"degree": 3}),
    "matern": (matern_kernel, {"nu": 2.5, "length_scale": 30.0}),
}


def fit_lane_kernel(
    y_train: np.ndarray,
    x_train: np.ndarray,
    y_test: np.ndarray,
    kernel_name: str = "rbf",
    reg_lambda: float = 1e-4,
    **extra_kwargs,
) -> np.ndarray:
    """
    便捷接口：使用指定核函数拟合车道线。
    
    用法:
        x_smooth = fit_lane_kernel(ys, xs, ys_dense, kernel_name="tps")
    """
    if kernel_name not in KERNEL_REGISTRY:
        raise ValueError(f"Unknown kernel: {kernel_name}. Available: {list(KERNEL_REGISTRY)}")

    kernel_fn, default_kwargs = KERNEL_REGISTRY[kernel_name]
    kwargs = {**default_kwargs, **extra_kwargs}

    x_pred = kernel_interpolate(y_train, x_train, y_test, kernel_fn, reg_lambda=reg_lambda, **kwargs)
    return x_pred


def _wrap_reg_loss(fn):
    """包装正则化损失（不需 target 作为参照点）"""
    def wrapper(pred_xs, _target_xs, valid_mask, **kw):
        return fn(pred_xs, valid_mask, **kw)
    return wrapper


def _wrap_chamfer(fn):
    """包装 Chamfer 距离（需 (N,2) 点集）"""
    def wrapper(pred_xs, target_xs, valid_mask, h_samples=None, **kw):
        from test_datas.lane_kernels_losses import H_SAMPLES
        hs = h_samples if h_samples is not None else H_SAMPLES
        pred_pts = np.array([[x, y] for x, y in zip(pred_xs, hs) if x >= 0 and y >= 0], dtype=np.float64)
        target_pts = np.array([[x, y] for x, y in zip(target_xs, hs) if x >= 0 and y >= 0], dtype=np.float64)
        return fn(pred_pts, target_pts)
    return wrapper


LOSS_REGISTRY: Dict[str, Callable] = {
    "curvature_smooth_l1": curvature_aware_smooth_l1,
    "bending_energy": _wrap_reg_loss(bending_energy),
    "tv_smoothness": _wrap_reg_loss(total_variation_smoothness),
    "chamfer": _wrap_chamfer(chamfer_distance),
    "line_iou": integrated_line_iou,
}


def compute_lane_loss(
    pred_xs: np.ndarray,
    target_xs: np.ndarray,
    valid_mask: np.ndarray,
    loss_name: str,
    **kwargs,
) -> float:
    """
    便捷接口：计算车道线预测损失。
    
    统一签名: compute_lane_loss(pred, gt, mask, loss_name, **kwargs)
    
    用法:
        loss = compute_lane_loss(pred, gt, mask, "curvature_smooth_l1")
        loss = compute_lane_loss(pred, gt, mask, "bending_energy", weight=1.0)
    """
    if loss_name not in LOSS_REGISTRY:
        raise ValueError(f"Unknown loss: {loss_name}. Available: {list(LOSS_REGISTRY)}")
    return LOSS_REGISTRY[loss_name](pred_xs, target_xs, valid_mask, **kwargs)


# ============================================================
# 主流程
# ============================================================


def main():
    parser = argparse.ArgumentParser(description="车道线核函数 & 损失函数演示")
    parser.add_argument("--json-path", type=Path,
                        default=Path("/Users/jinyfeng/Downloads/trajectory_video_data/"
                                     "project-4-exit_tunnel_head_01_1_num101.json"))
    parser.add_argument("--image-root", type=Path,
                        default=Path("/Users/jinyfeng/Downloads/trajectory_video_data/exit_tunnel_head_01_1"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("/Users/jinyfeng/Projects/CLRNet/test_datas/output_kernels"))
    parser.add_argument("--task-idx", type=int, default=0)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    original_img, resized, lanes, fname, h_samples = load_gt_lanes(
        args.json_path, args.image_root, args.task_idx
    )
    print(f"  Frame: {fname}, lanes: {len(lanes)}")

    print("\n1. Kernel comparison...")
    draw_all_kernel_fits(resized, lanes, h_samples, fname, args.output_dir)

    print("\n2. Regularization effect...")
    draw_regularization_effect(resized, lanes, h_samples, fname, args.output_dir)

    print("\n3. Loss landscape...")
    draw_loss_landscape(lanes, h_samples, args.output_dir)

    print("\n4. Chamfer distance demo...")
    draw_chamfer_comparison(resized, lanes, h_samples, fname, args.output_dir)

    # 打印数值对比
    print("\n5. Numerical loss comparison (Lane 0 vs itself with noise)...")
    lane = lanes[0]
    xs_vals = np.array([x for x, y in zip(lane, h_samples) if x >= 0], dtype=np.float64)
    ys_vals = np.array([y for x, y in zip(lane, h_samples) if x >= 0], dtype=np.float64)

    rng = np.random.RandomState(42)
    noisy = xs_vals + rng.normal(0, 5.0, len(xs_vals))
    noisy = np.clip(noisy, 0, W - 1)
    mask = np.ones(len(xs_vals), dtype=bool)

    for loss_name in ["curvature_smooth_l1", "bending_energy", "tv_smoothness", "line_iou"]:
        kwargs = {}
        if loss_name == "tv_smoothness":
            kwargs["weight"] = 0.5
        elif loss_name == "bending_energy":
            kwargs["weight"] = 1.0
        val = compute_lane_loss(noisy, xs_vals, mask, loss_name, **kwargs)
        print(f"  {loss_name:25s}: {val:.4f}")

    # 核插值数值对比
    print("\n6. Kernel interpolation errors (vs GT)...")
    step = 3
    ys_train = ys_vals[::step]
    xs_train = xs_vals[::step]

    for kernel_name in ["rbf", "tps", "bspline", "matern"]:
        x_pred = fit_lane_kernel(ys_train, xs_train, ys_vals, kernel_name, reg_lambda=1e-4)
        rmse = np.sqrt(np.mean((x_pred - xs_vals) ** 2))
        mae = np.mean(abs(x_pred - xs_vals))
        print(f"  {kernel_name:10s}: RMSE={rmse:.2f}px, MAE={mae:.2f}px")

    print(f"\nDone -> {args.output_dir}")


if __name__ == "__main__":
    main()